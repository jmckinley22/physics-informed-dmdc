"""Simple feedback control synthesis (LQR from fitted models) and closed-loop evaluation."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from envs import ENV_SPECS, get_physical_state, make_env, set_initial_state
from models import BaseModel, angle_indices


UPRIGHT_ANGLE_TOLERANCE = 0.1  # rad
UPRIGHT_SPEED_TOLERANCE = 0.5  # rad/s
UPRIGHT_TAIL_STEPS = 20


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
    """Synthesize LQR feedback, with a zero gain for the uncontrolled DMD baseline."""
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
    """Evaluate paired closed-loop trials and report survival, upright regulation, and cost."""
    if n_episodes < 1 or horizon < 1:
        raise ValueError("Episode count and horizon must be positive")
    spec = ENV_SPECS[env_key]
    if K is None:
        penalty = float(horizon * np.sum(np.array(spec.Q_diag)))
        return {
            "survival_rate": 0.0,
            "stabilization_rate": 0.0,
            "mean_steps": 0.0,
            "mean_cost": penalty,
            "sample_angles": np.zeros(horizon + 1, dtype=float),
        }

    reset_rng = np.random.default_rng(seed)
    noise_seeds = np.random.SeedSequence(seed).spawn(n_episodes)
    env = make_env(env_key)
    Q = np.diag(spec.Q_diag)
    angle_cols = list(angle_indices(env_key))
    angular_speed_cols = [i + spec.state_dim // 2 for i in angle_cols]
    required_upright_steps = min(UPRIGHT_TAIL_STEPS, horizon)
    steps_list = []
    survived_list = []
    stabilized_list = []
    costs = []
    sample_angles = None

    try:
        for ep, noise_seed in enumerate(noise_seeds):
            noise_rng = np.random.default_rng(noise_seed)
            x = set_initial_state(env, env_key, reset_rng, scale=0.8)
            ep_cost = 0.0
            angles = [x[angle_cols[0]]]
            upright_steps = 0
            for steps in range(1, horizon + 1):
                x_obs = x.copy()
                if obs_noise_level > 0.0 and coord_rms is not None:
                    x_obs = x_obs + noise_rng.normal(0.0, obs_noise_level * coord_rms)
                u = float(np.clip((-K @ x_obs)[0], spec.action_low, spec.action_high))
                _, _, terminated, truncated, _ = env.step(np.array([u], dtype=np.float32))
                x = get_physical_state(env, env_key)
                ep_cost += float(x @ Q @ x + spec.R_val * (u ** 2))
                angles.append(x[angle_cols[0]])
                upright = (
                    np.all(np.abs(x[angle_cols]) <= UPRIGHT_ANGLE_TOLERANCE)
                    and np.all(np.abs(x[angular_speed_cols]) <= UPRIGHT_SPEED_TOLERANCE)
                )
                upright_steps = upright_steps + 1 if upright else 0
                if terminated or truncated:
                    break
            steps_list.append(steps)
            survived = steps == horizon and not terminated
            survived_list.append(survived)
            stabilized_list.append(survived and upright_steps >= required_upright_steps)
            costs.append(ep_cost / steps)
            if ep == 0:
                padded = np.full(horizon + 1, np.nan, dtype=float)
                padded[: len(angles)] = angles
                sample_angles = padded
    finally:
        env.close()

    return {
        "survival_rate": float(np.mean(survived_list)),
        "stabilization_rate": float(np.mean(stabilized_list)),
        "mean_steps": float(np.mean(steps_list)),
        "mean_cost": float(np.mean(costs)),
        "sample_angles": sample_angles if sample_angles is not None else np.zeros(horizon + 1),
    }
