"""Physics-structured, data-fitted models used as a separate DMDc comparator.

These models encode kinematic relationships and a fixed feature library. All
acceleration coefficients are identified from the supplied transition data.
They are an experimental extension, not the piDMD algorithm of Baddoo et al.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import least_squares


def wrap_angle(theta):
    """Map an angle to [-pi, pi), including values crossing the branch cut."""
    return (np.asarray(theta, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def wrapped_difference(theta_next, theta):
    return wrap_angle(np.asarray(theta_next, dtype=float) - np.asarray(theta, dtype=float))


@dataclass
class PhysicsInformedPendulum:
    dt: float = 0.05
    torque_limit: float = 2.0
    velocity_limit: float = 8.0
    coefficients: np.ndarray | None = None  # [a, b, c] for sin(theta), u, omega
    fit_seconds: float = 0.0
    condition_number: float = np.nan
    training_rmse: float = np.nan
    n_parameters: int = 3

    def fit(self, X, X_next, U, exclude_saturated=True):
        """Fit angular acceleration from [theta, omega] transitions.

        Saturated actions are clipped before regression. If requested,
        transitions touching the angular velocity limit are omitted because
        the smooth acceleration law does not describe the clipping map.
        """
        t0 = time.perf_counter()
        X, X_next, U = _check_snapshots(X, X_next, U, 2)
        u = np.clip(U[0], -self.torque_limit, self.torque_limit)
        omega_next = X_next[1]
        valid = np.ones(X.shape[1], dtype=bool)
        if exclude_saturated:
            eps = 1e-8
            valid &= (np.abs(X[1]) < self.velocity_limit - eps)
            valid &= (np.abs(omega_next) < self.velocity_limit - eps)
        if valid.sum() < 3:
            raise ValueError("fewer than three unsaturated transitions for pendulum fit")
        theta, omega, u = X[0, valid], X[1, valid], u[valid]
        alpha = (omega_next[valid] - omega) / self.dt
        F = np.column_stack((np.sin(theta), u, omega))
        coef, _, rank, s = np.linalg.lstsq(F, alpha, rcond=None)
        if rank < 3:
            raise ValueError("pendulum acceleration features are not independently excited")
        self.coefficients = coef
        self.condition_number = float(s[0] / s[-1])
        self.training_rmse = float(np.sqrt(np.mean((F @ coef - alpha) ** 2)))
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict_step(self, x, u):
        if self.coefficients is None:
            raise RuntimeError("model must be fit before prediction")
        theta, omega = np.asarray(x, dtype=float).reshape(2)
        torque = float(np.clip(np.asarray(u, dtype=float).reshape(-1)[0], -self.torque_limit, self.torque_limit))
        a, b, c = self.coefficients
        omega_next = np.clip(omega + self.dt * (a * np.sin(theta) + b * torque + c * omega),
                            -self.velocity_limit, self.velocity_limit)
        theta_next = float(wrap_angle(theta + self.dt * omega_next))
        return np.array([theta_next, omega_next])

    def linearize(self, x0=None, u0=0.0, epsilon=1e-6):
        """Central-difference the learned one-step map in [theta, omega] coordinates."""
        x0 = np.zeros(2) if x0 is None else np.asarray(x0, float).reshape(2)
        u0 = float(u0)
        A = np.empty((2, 2)); B = np.empty((2, 1))
        for j in range(2):
            d = np.zeros(2); d[j] = epsilon
            yp, ym = self.predict_step(x0 + d, [u0]), self.predict_step(x0 - d, [u0])
            A[:, j] = np.array([wrapped_difference(yp[0], ym[0]), yp[1] - ym[1]]) / (2 * epsilon)
        yp, ym = self.predict_step(x0, [u0 + epsilon]), self.predict_step(x0, [u0 - epsilon])
        B[:, 0] = np.array([wrapped_difference(yp[0], ym[0]), yp[1] - ym[1]]) / (2 * epsilon)
        return A, B


@dataclass
class PhysicsInformedCartPole:
    dt: float
    features: tuple[str, ...] = ("sin_theta", "v", "omega", "omega2_sin_theta", "u")
    coefficients: np.ndarray | None = None  # shape (2 accelerations, features)
    fit_seconds: float = 0.0
    condition_number: float = np.nan
    training_rmse: float = np.nan
    n_parameters: int = 0

    def _features(self, X, U):
        p, theta, v, omega = X
        table = {
            "sin_theta": np.sin(theta),
            "v": v,
            "omega": omega,
            "omega2_sin_theta": omega**2 * np.sin(theta),
            "u": U[0],
        }
        try:
            return np.column_stack([table[name] for name in self.features])
        except KeyError as exc:
            raise ValueError(f"unsupported cart-pole feature: {exc.args[0]}") from exc

    def fit(self, X, X_next, U):
        """Fit two accelerations from velocity differences; dt is actual step duration."""
        t0 = time.perf_counter()
        X, X_next, U = _check_snapshots(X, X_next, U, 4)
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        Phi = self._features(X, U)
        accel = (X_next[2:4] - X[2:4]).T / self.dt
        coef, _, rank, s = np.linalg.lstsq(Phi, accel, rcond=None)
        if rank < Phi.shape[1]:
            raise ValueError(f"cart-pole feature library rank deficient ({rank}/{Phi.shape[1]})")
        self.coefficients = coef.T
        residual = Phi @ coef - accel
        self.condition_number = float(s[0] / s[-1])
        self.training_rmse = float(np.sqrt(np.mean(residual**2)))
        self.n_parameters = int(coef.size)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict_step(self, x, u):
        if self.coefficients is None:
            raise RuntimeError("model must be fit before prediction")
        x = np.asarray(x, float).reshape(4)
        action = np.asarray(u, float).reshape(1)
        phi = self._features(x[:, None], action[:, None])[0]
        a_v, a_w = self.coefficients @ phi
        v_next, w_next = x[2] + self.dt * a_v, x[3] + self.dt * a_w
        p_next = x[0] + 0.5 * self.dt * (x[2] + v_next)
        theta_next = x[1] + 0.5 * self.dt * (x[3] + w_next)
        return np.array([p_next, theta_next, v_next, w_next])

    def linearize(self, x0=None, u0=0.0, epsilon=1e-6):
        x0 = np.zeros(4) if x0 is None else np.asarray(x0, float).reshape(4)
        u0 = float(u0)
        A = np.empty((4, 4)); B = np.empty((4, 1))
        for j in range(4):
            d = np.zeros(4); d[j] = epsilon
            A[:, j] = (self.predict_step(x0 + d, [u0]) - self.predict_step(x0 - d, [u0])) / (2 * epsilon)
        B[:, 0] = (self.predict_step(x0, [u0 + epsilon]) - self.predict_step(x0, [u0 - epsilon])) / (2 * epsilon)
        return A, B


class NonlinearFeatureRegressionModel:
    """Direct next-state regression with nonlinear features but no kinematic constraints.

    This is a clean-comparison baseline: Pendulum angles are represented by
    sine/cosine outputs to handle wraparound, while all coordinates are
    otherwise predicted directly rather than integrated through mechanical
    update equations.
    """
    def __init__(self, kind, dt):
        if kind not in ("pendulum", "cartpole"):
            raise ValueError("kind must be 'pendulum' or 'cartpole'")
        self.kind=kind;self.dt=float(dt);self.coefficients=None
        self.fit_seconds=0.;self.condition_number=np.nan;self.training_rmse=np.nan
        self.n_parameters=0

    def _features(self, X, U):
        X=np.asarray(X,float);U=np.asarray(U,float)
        if self.kind=="pendulum":
            theta,omega=X
            return np.vstack((np.ones(X.shape[1]),np.cos(theta),np.sin(theta),omega,U[0]))
        p,theta,v,omega=X
        return np.vstack((np.ones(X.shape[1]),p,np.sin(theta),np.cos(theta),v,omega,U[0]))

    def fit(self, X, X_next, U):
        t0=time.perf_counter();X,X_next,U=map(lambda a:np.asarray(a,float),(X,X_next,U))
        Phi=self._features(X,U)
        if self.kind=="pendulum":
            Y=np.vstack((np.cos(X_next[0]),np.sin(X_next[0]),X_next[1]))
        else:
            Y=X_next
        self.coefficients=np.linalg.lstsq(Phi.T,Y.T,rcond=None)[0].T
        residual=self.coefficients@Phi-Y
        self.training_rmse=float(np.sqrt(np.mean(residual**2)))
        self.condition_number=float(np.linalg.cond(Phi.T))
        self.n_parameters=int(self.coefficients.size)
        self.fit_seconds=time.perf_counter()-t0
        return self

    def predict_step(self,x,u):
        x=np.asarray(x,float).reshape(-1,1);u=np.asarray(u,float).reshape(-1,1)
        pred=(self.coefficients@self._features(x,u))[:,0]
        if self.kind=="pendulum":
            norm=float(np.hypot(pred[0],pred[1]))
            if norm<=1e-12: theta=float(x[0,0])
            else: theta=float(np.arctan2(pred[1]/norm,pred[0]/norm))
            return np.array([theta,pred[2]])
        return pred

    def linearize(self,x0=None,u0=0.,epsilon=1e-6):
        n=2 if self.kind=="pendulum" else 4
        x0=np.zeros(n) if x0 is None else np.asarray(x0,float).reshape(n)
        A=np.empty((n,n));B=np.empty((n,1))
        for j in range(n):
            d=np.zeros(n);d[j]=epsilon
            A[:,j]=(self.predict_step(x0+d,[u0])-self.predict_step(x0-d,[u0]))/(2*epsilon)
        B[:,0]=(self.predict_step(x0,[u0+epsilon])-self.predict_step(x0,[u0-epsilon]))/(2*epsilon)
        return A,B


class MultiStepPhysicsInformed:
    """Noise-aware trajectory fit of a physics model over short time windows.

    The base model supplies the physical feature library and constrained
    one-step map. Coefficients are optimized to match multi-step observed
    trajectories, which avoids explicitly differencing adjacent noisy
    velocities. This remains a deterministic model fit; it does not estimate
    latent states or the distribution of process disturbances.
    """
    def __init__(self, base_model, horizon=5, max_windows=2000, seed=0, max_nfev=100):
        if horizon < 2: raise ValueError("multi-step horizon must be at least 2")
        self.base=base_model;self.horizon=int(horizon);self.max_windows=int(max_windows)
        self.seed=int(seed);self.max_nfev=int(max_nfev)
        self.coefficients=None;self.fit_seconds=0.;self.condition_number=np.nan
        self.training_rmse=np.nan;self.n_parameters=0;self.n_windows=0;self.optimization_success=False

    def fit_records(self, records):
        """Fit from episode-grouped transition records; windows never cross resets."""
        from data_collection import snapshots_from_records
        t0=time.perf_counter()
        X,Xn,U=snapshots_from_records(records)
        self.base.fit(X,Xn,U)
        episode_data=[];valid_total=0
        for _,ep in records.groupby("episode_id",sort=False):
            ep=ep.sort_values("step")
            states=np.vstack(ep.state_t.to_list());actions=np.vstack(ep.action_t.to_list())
            targets=np.vstack(ep.state_t_plus_1.to_list());n=len(ep)
            if n<self.horizon: continue
            starts=np.arange(n-self.horizon+1,dtype=np.int64)
            if isinstance(self.base,PhysicsInformedPendulum):
                bad=(np.abs(states[:,1])>=self.base.velocity_limit-1e-8)|(
                    np.abs(targets[:,1])>=self.base.velocity_limit-1e-8)
                prefix=np.r_[0,np.cumsum(bad,dtype=np.int64)]
                starts=starts[(prefix[starts+self.horizon]-prefix[starts])==0]
            if len(starts):
                episode_data.append((states,actions,targets,starts));valid_total+=len(starts)
        if valid_total==0: raise ValueError("no complete unsaturated multi-step windows")
        if valid_total>self.max_windows:
            rng=np.random.default_rng(self.seed)
            chosen=np.sort(rng.choice(valid_total,self.max_windows,replace=False))
        else: chosen=np.arange(valid_total,dtype=np.int64)
        cumulative=np.cumsum([len(e[3]) for e in episode_data]);window_specs=[]
        for selection in chosen:
            ei=int(np.searchsorted(cumulative,selection,side="right"))
            previous=0 if ei==0 else int(cumulative[ei-1])
            states,actions,targets,valid_starts=episode_data[ei]
            start=int(valid_starts[int(selection-previous)])
            window_specs.append((states[start],actions[start:start+self.horizon],
                                 targets[start:start+self.horizon]))
        window_x=np.vstack([w[0] for w in window_specs])
        window_u=np.stack([w[1] for w in window_specs])
        window_y=np.stack([w[2] for w in window_specs])
        states=np.vstack(records.state_t.to_list())
        scales=np.maximum(np.sqrt(np.mean(states**2,axis=0)),1e-3)
        initial=np.asarray(self.base.coefficients,float).reshape(-1)
        shape=self.base.coefficients.shape

        def residual(coef):
            self.base.coefficients=coef.reshape(shape)
            x=window_x.copy();chunks=[]
            for h in range(self.horizon):
                if isinstance(self.base,PhysicsInformedPendulum):
                    theta,omega=x.T;torque=np.clip(window_u[:,h,0],-self.base.torque_limit,self.base.torque_limit)
                    a,b,c=self.base.coefficients
                    omega_n=np.clip(omega+self.base.dt*(a*np.sin(theta)+b*torque+c*omega),
                                    -self.base.velocity_limit,self.base.velocity_limit)
                    theta_n=wrap_angle(theta+self.base.dt*omega_n)
                    x=np.column_stack((theta_n,omega_n))
                    err=window_y[:,h,:]-x;err[:,0]=wrapped_difference(window_y[:,h,0],x[:,0])
                else:
                    Phi=self.base._features(x.T,window_u[:,h,:].T)
                    acc=self.base.coefficients@Phi.T
                    v_n=x[:,2]+self.base.dt*acc[0];omega_n=x[:,3]+self.base.dt*acc[1]
                    p_n=x[:,0]+.5*self.base.dt*(x[:,2]+v_n)
                    theta_n=x[:,1]+.5*self.base.dt*(x[:,3]+omega_n)
                    x=np.column_stack((p_n,theta_n,v_n,omega_n))
                    err=window_y[:,h,:]-x
                chunks.append(err/scales)
            return np.concatenate(chunks,axis=0).reshape(-1)

        result=least_squares(residual,initial,method="trf",loss="linear",max_nfev=self.max_nfev,
                             x_scale="jac")
        self.base.coefficients=result.x.reshape(shape)
        self.coefficients=self.base.coefficients.copy()
        self.fit_seconds=time.perf_counter()-t0
        self.training_rmse=float(np.sqrt(np.mean(result.fun**2)))
        try:self.condition_number=float(np.linalg.cond(result.jac))
        except np.linalg.LinAlgError:self.condition_number=np.inf
        self.n_parameters=self.coefficients.size;self.n_windows=len(window_specs)
        self.optimization_success=bool(result.success)
        return self

    def predict_step(self,x,u): return self.base.predict_step(x,u)
    def linearize(self,*args,**kwargs): return self.base.linearize(*args,**kwargs)


def _check_snapshots(X, X_next, U, n):
    X, X_next, U = np.asarray(X, float), np.asarray(X_next, float), np.asarray(U, float)
    if X.ndim != 2 or X.shape[0] != n or X_next.shape != X.shape or U.ndim != 2 or U.shape[1] != X.shape[1] or not X.shape[1]:
        raise ValueError("X, X_next, U must be column snapshot matrices with matching sample count")
    if not all(np.all(np.isfinite(a)) for a in (X, X_next, U)):
        raise ValueError("snapshots must be finite")
    return X, X_next, U
