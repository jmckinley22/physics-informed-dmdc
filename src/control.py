"""Simple feedback control synthesis (LQR from fitted models) and closed-loop evaluation."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from envs import ENV_SPECS, get_physical_state, make_env, set_initial_state
from models import BaseModel


def design_lqr_gain(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray | None:
    """Solve discrete-time LQR gain K for u = -K x. Returns None if unstable/unsolvable."""
    try:
        P = solve_discrete_are(A, B, Q, R)
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        eigs = np.linalg.eigvals(A - B @ K)
        if not np.all(np.isfinite(K)) or np.max(np.abs(eigs)) >= 1.0:
            return None
        return K
    except (np.linalg.LinAlgError, ValueError):
        return None


def controller_from_model(model: BaseModel) -> np.ndarray | None:
    """Synthesize a simple linear feedback gain K from a fitted model (None for DMD without control)."""
    if not model.has_control:
        return np.zeros((1, model.state_dim), dtype=float)
    spec = ENV_SPECS[model.env_name]
    A, B = model.linearize()
    Q = np.diag(spec.Q_diag)
    R = np.array([[spec.R_val]], dtype=float)
    return design_lqr_gain(A, B, Q, R)


def evaluate_controller(
    env_key: str,
    K: np.ndarray | None,
    n_episodes: int = 10,
    horizon: int = 200,
    seed: int = 500,
    obs_noise_level: float = 0.0,
    coord_rms: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Run closed-loop episodes using u = clip(-K @ x_obs) and return survival, steps, and cost."""
    spec = ENV_SPECS[env_key]
    if K is None:
        penalty = float(horizon * np.sum(np.array(spec.Q_diag)))
        return {
            "survival_rate": 0.0,
            "mean_steps": 0.0,
            "mean_cost": penalty,
            "sample_angles": np.zeros(horizon + 1, dtype=float),
        }

    rng = np.random.default_rng(seed)
    env = make_env(env_key)
    Q = np.diag(spec.Q_diag)
    steps_list = []
    survived_list = []
    costs = []
    sample_angles = None

    try:
        for ep in range(n_episodes):
            x = set_initial_state(env, env_key, rng, scale=0.8)
            ep_cost = 0.0
            angles = [x[0] if env_key == "pendulum" else x[1]]
            steps = 0
            for _ in range(horizon):
                x_obs = x.copy()
                if obs_noise_level > 0.0 and coord_rms is not None:
                    x_obs = x_obs + rng.normal(0.0, obs_noise_level * coord_rms)
                u = float(np.clip((-K @ x_obs)[0], spec.action_low, spec.action_high))
                _, _, terminated, truncated, _ = env.step(np.array([u], dtype=np.float32))
                x = get_physical_state(env, env_key)
                ep_cost += float(x @ Q @ x + spec.R_val * (u ** 2))
                angles.append(x[0] if env_key == "pendulum" else x[1])
                steps += 1
                if terminated or truncated:
                    break
            steps_list.append(steps)
            survived_list.append(1.0 if steps == horizon else 0.0)
            costs.append(ep_cost / max(steps, 1))
            if ep == 0:
                padded = np.full(horizon + 1, np.nan, dtype=float)
                padded[: len(angles)] = angles
                sample_angles = padded
    finally:
        env.close()

    return {
        "survival_rate": float(np.mean(survived_list)),
        "mean_steps": float(np.mean(steps_list)),
        "mean_cost": float(np.mean(costs)),
        "sample_angles": sample_angles if sample_angles is not None else np.zeros(horizon + 1),
    }
