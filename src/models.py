"""Consolidated system identification models: DMD, DMDc, Nonlinear Features, and Physics-Informed DMDc."""
from __future__ import annotations

import numpy as np


def wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to [-pi, pi)."""
    arr = np.asarray(theta, dtype=float)
    wrapped = np.where(np.isfinite(arr), (arr + np.pi) % (2.0 * np.pi) - np.pi, arr)
    return float(wrapped) if np.ndim(theta) == 0 else wrapped


def _angle_indices(env_name: str) -> tuple[int, ...]:
    if env_name == "pendulum":
        return (0,)
    if env_name == "cartpole":
        return (1,)
    if env_name == "double_pendulum":
        return (1, 2)
    raise ValueError(f"Unknown environment: {env_name}")


def _svd_solve(design: np.ndarray, target: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Truncated-SVD minimum-norm regression: target ~ W @ design."""
    U, s, Vt = np.linalg.svd(design, full_matrices=False)
    cutoff = rcond * (s[0] if s.size else 1.0)
    keep = s > cutoff
    if not np.any(keep):
        return np.zeros((target.shape[0], design.shape[0]), dtype=float)
    s_inv = np.zeros_like(s)
    s_inv[keep] = 1.0 / s[keep]
    return target @ (Vt[keep].T * s_inv[keep]) @ U[:, keep].T


def _ridge_solve(design: np.ndarray, target: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """Ridge-regularized least squares: target ~ W @ design."""
    gram = design @ design.T + ridge * np.eye(design.shape[0], dtype=float)
    return np.linalg.solve(gram, design @ target.T).T


class BaseModel:
    """Common interface for dynamics models with (state_dim, action_dim)."""

    name: str = "Base"
    has_control: bool = True

    def __init__(self, env_name: str, dt: float) -> None:
        self.env_name = env_name
        self.dt = float(dt)
        self.angle_idx = _angle_indices(env_name)
        self.state_dim = {"pendulum": 2, "cartpole": 4, "double_pendulum": 6}[env_name]
        self.action_dim = 1

    def _wrap_state(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=float).copy()
        for idx in self.angle_idx:
            out[idx] = wrap_angle(out[idx])
        return out

    def fit(self, X: np.ndarray, Y: np.ndarray, U: np.ndarray) -> "BaseModel":
        raise NotImplementedError

    def predict_step(self, x: np.ndarray, u: np.ndarray | float) -> np.ndarray:
        raise NotImplementedError

    def rollout(self, x0: np.ndarray, U_seq: np.ndarray) -> np.ndarray:
        """Open-loop rollout given initial state x0 and action sequence U_seq (T, action_dim)."""
        x = np.asarray(x0, dtype=float).copy()
        traj = [x.copy()]
        for u in U_seq:
            x = self.predict_step(x, u)
            if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e3:
                traj.extend([np.full_like(x, np.nan)] * (len(U_seq) - len(traj) + 1))
                break
            traj.append(x.copy())
        return np.asarray(traj, dtype=float)

    def linearize(
        self,
        x_ref: np.ndarray | None = None,
        u_ref: np.ndarray | None = None,
        eps: float = 1e-5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Central-difference Jacobian (A, B) around (x_ref, u_ref)."""
        x0 = np.zeros(self.state_dim, dtype=float) if x_ref is None else np.asarray(x_ref, dtype=float)
        u0 = np.zeros(self.action_dim, dtype=float) if u_ref is None else np.asarray(u_ref, dtype=float)
        A = np.empty((self.state_dim, self.state_dim), dtype=float)
        B = np.empty((self.state_dim, self.action_dim), dtype=float)
        for i in range(self.state_dim):
            dx = np.zeros(self.state_dim, dtype=float)
            dx[i] = eps
            xp = self.predict_step(x0 + dx, u0)
            xm = self.predict_step(x0 - dx, u0)
            diff = xp - xm
            for idx in self.angle_idx:
                diff[idx] = wrap_angle(diff[idx])
            A[:, i] = diff / (2.0 * eps)
        for j in range(self.action_dim):
            du = np.zeros(self.action_dim, dtype=float)
            du[j] = eps
            xp = self.predict_step(x0, u0 + du)
            xm = self.predict_step(x0, u0 - du)
            diff = xp - xm
            for idx in self.angle_idx:
                diff[idx] = wrap_angle(diff[idx])
            B[:, j] = diff / (2.0 * eps)
        return A, B


class DMDModel(BaseModel):
    """1. Normal DMD without control: x[k+1] = A x[k]."""

    name = "DMD (no control)"
    has_control = False

    def __init__(self, env_name: str, dt: float) -> None:
        super().__init__(env_name, dt)
        self.A: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, U: np.ndarray) -> "DMDModel":
        self.A = _svd_solve(X, Y)
        return self

    def predict_step(self, x: np.ndarray, u: np.ndarray | float = 0.0) -> np.ndarray:
        assert self.A is not None
        return self._wrap_state(self.A @ np.asarray(x, dtype=float))

    def linearize(self, x_ref=None, u_ref=None, eps=1e-5):
        assert self.A is not None
        return self.A.copy(), np.zeros((self.state_dim, self.action_dim), dtype=float)


class DMDcModel(BaseModel):
    """2. DMDc with control: x[k+1] = A x[k] + B u[k]."""

    name = "DMDc"
    has_control = True

    def __init__(self, env_name: str, dt: float) -> None:
        super().__init__(env_name, dt)
        self.A: np.ndarray | None = None
        self.B: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, U: np.ndarray) -> "DMDcModel":
        omega = np.vstack([X, U])
        AB = _svd_solve(omega, Y)
        self.A = AB[:, : self.state_dim]
        self.B = AB[:, self.state_dim :]
        return self

    def predict_step(self, x: np.ndarray, u: np.ndarray | float) -> np.ndarray:
        assert self.A is not None and self.B is not None
        u_vec = np.asarray(u, dtype=float).reshape(self.action_dim)
        return self._wrap_state(self.A @ np.asarray(x, dtype=float) + self.B @ u_vec)

    def linearize(self, x_ref=None, u_ref=None, eps=1e-5):
        assert self.A is not None and self.B is not None
        return self.A.copy(), self.B.copy()


class NonlinearFeatureModel(BaseModel):
    """3. Linear regression on nonlinear trigonometric features: x[k+1] = W phi(x[k], u[k])."""

    name = "Nonlinear Features"
    has_control = True

    def __init__(self, env_name: str, dt: float, ridge: float = 1e-8) -> None:
        super().__init__(env_name, dt)
        self.ridge = ridge
        self.W: np.ndarray | None = None

    def _features(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        ones = np.ones((1, X.shape[1]), dtype=float)
        if self.env_name == "pendulum":
            th, w = X[0:1], X[1:2]
            return np.vstack([ones, th, w, np.sin(th), np.cos(th), U])
        if self.env_name == "cartpole":
            p, th, v, w = X[0:1], X[1:2], X[2:3], X[3:4]
            return np.vstack([ones, p, th, v, w, np.sin(th), np.cos(th), U])
        p, t1, t2, v, w1, w2 = X[0:1], X[1:2], X[2:3], X[3:4], X[4:5], X[5:6]
        return np.vstack([
            ones, p, t1, t2, v, w1, w2,
            np.sin(t1), np.sin(t2), np.sin(t1 + t2),
            np.cos(t1), np.cos(t2), U,
        ])

    def fit(self, X: np.ndarray, Y: np.ndarray, U: np.ndarray) -> "NonlinearFeatureModel":
        phi = self._features(X, U)
        self.W = _ridge_solve(phi, Y, ridge=self.ridge)
        return self

    def predict_step(self, x: np.ndarray, u: np.ndarray | float) -> np.ndarray:
        assert self.W is not None
        x_col = np.asarray(x, dtype=float).reshape(self.state_dim, 1)
        u_col = np.asarray(u, dtype=float).reshape(self.action_dim, 1)
        phi = self._features(x_col, u_col)
        return self._wrap_state((self.W @ phi)[:, 0])


class PhysicsInformedDMDcModel(BaseModel):
    """4. DMDc with physics-informed constraints:
    - Regresses accelerations a = (v[k+1] - v[k]) / dt onto rigid-body Euler-Lagrange features.
    - Enforces exact kinematic integration on positions/angles (no unconstrained position regression).
    """

    name = "Physics-Informed DMDc"
    has_control = True

    def __init__(self, env_name: str, dt: float, ridge: float = 1e-8) -> None:
        super().__init__(env_name, dt)
        self.ridge = ridge
        self.W_acc: np.ndarray | None = None
        self.nq = self.state_dim // 2

    def _accel_features(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        if self.env_name == "pendulum":
            th, w = X[0:1], X[1:2]
            return np.vstack([np.sin(th), w, U])
        if self.env_name == "cartpole":
            th, v, w = X[1:2], X[2:3], X[3:4]
            return np.vstack([np.sin(th), v, w, (w ** 2) * np.sin(th), U])
        t1, t2, v, w1, w2 = X[1:2], X[2:3], X[3:4], X[4:5], X[5:6]
        return np.vstack([
            np.sin(t1), np.sin(t2), np.sin(t1 + t2),
            v, w1, w2,
            (w1 ** 2) * np.sin(t1), (w2 ** 2) * np.sin(t2),
            U,
        ])

    def fit(self, X: np.ndarray, Y: np.ndarray, U: np.ndarray) -> "PhysicsInformedDMDcModel":
        v_k = X[self.nq :, :]
        v_next = Y[self.nq :, :]
        acc = (v_next - v_k) / self.dt
        psi = self._accel_features(X, U)
        self.W_acc = _ridge_solve(psi, acc, ridge=self.ridge)
        return self

    def fit_episodes(self, episodes: list[dict[str, np.ndarray]], window: int = 4) -> "PhysicsInformedDMDcModel":
        """Fit acceleration model using multi-step integral (weak-form) differentiation over each episode."""
        psis, dvs = [], []
        for ep in episodes:
            S, U = ep["states"], ep["actions"]
            T = len(U)
            if T < window:
                continue
            X_ep = S[:-1].T
            U_ep = U.T
            psi_all = self._accel_features(X_ep, U_ep)
            v = S[:, self.nq :]
            for k in range(T - window + 1):
                dvs.append((v[k + window] - v[k]) / (window * self.dt))
                psis.append(np.mean(psi_all[:, k : k + window], axis=1))
        if not psis:
            raise ValueError("No episode windows available for integral fitting")
        self.W_acc = _ridge_solve(np.column_stack(psis), np.column_stack(dvs), ridge=self.ridge)
        return self

    def predict_step(self, x: np.ndarray, u: np.ndarray | float) -> np.ndarray:
        assert self.W_acc is not None
        x_arr = np.asarray(x, dtype=float)
        q_k = x_arr[: self.nq]
        v_k = x_arr[self.nq :]
        psi = self._accel_features(x_arr.reshape(self.state_dim, 1), np.asarray(u, dtype=float).reshape(self.action_dim, 1))
        acc = (self.W_acc @ psi)[:, 0]
        v_next = v_k + self.dt * acc
        if self.env_name == "pendulum":
            v_next = np.clip(v_next, -8.0, 8.0)
            q_next = q_k + self.dt * v_next
        else:
            q_next = q_k + 0.5 * self.dt * (v_k + v_next)
        return self._wrap_state(np.concatenate([q_next, v_next]))


def build_all_models(env_name: str, dt: float) -> list[BaseModel]:
    """Return instances of all four modeling approaches for the given environment."""
    return [
        DMDModel(env_name, dt),
        DMDcModel(env_name, dt),
        NonlinearFeatureModel(env_name, dt),
        PhysicsInformedDMDcModel(env_name, dt),
    ]
