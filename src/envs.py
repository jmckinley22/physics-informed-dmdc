"""Unified Gymnasium/MuJoCo environment wrappers and episode data collection."""
from __future__ import annotations

from dataclasses import dataclass
import gymnasium as gym
import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are

from models import wrap_angle


@dataclass(frozen=True)
class EnvSpec:
    key: str
    gym_id: str
    label: str
    state_dim: int
    action_dim: int
    dt: float
    action_low: float
    action_high: float
    state_names: tuple[str, ...]
    Q_diag: tuple[float, ...]
    R_val: float


ENV_SPECS: dict[str, EnvSpec] = {
    "pendulum": EnvSpec(
        key="pendulum",
        gym_id="Pendulum-v1",
        label="Pendulum (Pendulum-v1)",
        state_dim=2,
        action_dim=1,
        dt=0.05,
        action_low=-2.0,
        action_high=2.0,
        state_names=("theta", "omega"),
        Q_diag=(100.0, 10.0),
        R_val=0.1,
    ),
    "cartpole": EnvSpec(
        key="cartpole",
        gym_id="InvertedPendulum-v5",
        label="CartPole (InvertedPendulum-v5)",
        state_dim=4,
        action_dim=1,
        dt=0.04,
        action_low=-3.0,
        action_high=3.0,
        state_names=("x", "theta", "v", "omega"),
        Q_diag=(1.0, 100.0, 1.0, 10.0),
        R_val=0.1,
    ),
    "double_pendulum": EnvSpec(
        key="double_pendulum",
        gym_id="InvertedDoublePendulum-v5",
        label="Double Pendulum (InvertedDoublePendulum-v5)",
        state_dim=6,
        action_dim=1,
        dt=0.05,
        action_low=-1.0,
        action_high=1.0,
        state_names=("x", "theta1", "theta2", "v", "omega1", "omega2"),
        Q_diag=(1.0, 100.0, 100.0, 1.0, 10.0, 10.0),
        R_val=0.1,
    ),
}


def make_env(env_key: str) -> gym.Env:
    return gym.make(ENV_SPECS[env_key].gym_id)


def get_physical_state(env: gym.Env, env_key: str) -> np.ndarray:
    """Extract canonical physical state [positions, velocities] with angles wrapped to [-pi, pi)."""
    plant = env.unwrapped
    if env_key == "pendulum":
        th, w = plant.state
        return np.array([wrap_angle(float(th)), float(w)], dtype=float)
    qpos = plant.data.qpos.copy()
    qvel = plant.data.qvel.copy()
    state = np.r_[qpos, qvel].astype(float)
    state[1] = wrap_angle(state[1])
    if env_key == "double_pendulum":
        state[2] = wrap_angle(state[2])
    return state


def set_initial_state(env: gym.Env, env_key: str, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Reset environment and set a small initial perturbation around the upright equilibrium."""
    env.reset(seed=int(rng.integers(0, 1_000_000)))
    plant = env.unwrapped
    if env_key == "pendulum":
        plant.state = np.array([rng.uniform(-0.25 * scale, 0.25 * scale), rng.uniform(-0.5 * scale, 0.5 * scale)])
    elif env_key == "cartpole":
        qpos = np.array([rng.uniform(-0.08 * scale, 0.08 * scale), rng.uniform(-0.08 * scale, 0.08 * scale)])
        qvel = np.array([rng.uniform(-0.15 * scale, 0.15 * scale), rng.uniform(-0.15 * scale, 0.15 * scale)])
        plant.set_state(qpos, qvel)
    else:
        qpos = np.array([
            rng.uniform(-0.04 * scale, 0.04 * scale),
            rng.uniform(-0.04 * scale, 0.04 * scale),
            rng.uniform(-0.04 * scale, 0.04 * scale),
        ])
        qvel = np.array([
            rng.uniform(-0.08 * scale, 0.08 * scale),
            rng.uniform(-0.08 * scale, 0.08 * scale),
            rng.uniform(-0.08 * scale, 0.08 * scale),
        ])
        plant.set_state(qpos, qvel)
    return get_physical_state(env, env_key)


def reference_linearization(env_key: str, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference (A, B) of the true simulator around the upright equilibrium."""
    spec = ENV_SPECS[env_key]
    env = make_env(env_key)
    try:
        env.reset(seed=0)
        plant = env.unwrapped

        def step_true(x: np.ndarray, u: np.ndarray) -> np.ndarray:
            if env_key == "pendulum":
                plant.state = np.array([x[0], x[1]], dtype=float)
                env.step(np.asarray(u, dtype=np.float32))
                return get_physical_state(env, env_key)
            nq = plant.model.nq
            plant.set_state(x[:nq], x[nq:])
            plant.data.ctrl[:] = u
            mujoco.mj_step(plant.model, plant.data, nstep=plant.frame_skip)
            return get_physical_state(env, env_key)

        x0 = np.zeros(spec.state_dim, dtype=float)
        u0 = np.zeros(spec.action_dim, dtype=float)
        A = np.empty((spec.state_dim, spec.state_dim), dtype=float)
        B = np.empty((spec.state_dim, spec.action_dim), dtype=float)
        for i in range(spec.state_dim):
            dx = np.zeros(spec.state_dim, dtype=float)
            dx[i] = eps
            A[:, i] = (step_true(x0 + dx, u0) - step_true(x0 - dx, u0)) / (2.0 * eps)
        for j in range(spec.action_dim):
            du = np.zeros(spec.action_dim, dtype=float)
            du[j] = eps
            B[:, j] = (step_true(x0, u0 + du) - step_true(x0, u0 - du)) / (2.0 * eps)
        return A, B
    finally:
        env.close()


def _teacher_gain(env_key: str) -> np.ndarray:
    """Compute a stabilizing reference LQR gain for collecting rich near-equilibrium trajectories."""
    spec = ENV_SPECS[env_key]
    A, B = reference_linearization(env_key)
    Q = np.diag(spec.Q_diag)
    R = np.array([[spec.R_val]], dtype=float)
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


def collect_episodes(
    env_key: str,
    n_episodes: int,
    horizon: int,
    seed: int,
    exploration_std: float = 0.25,
) -> list[dict[str, np.ndarray]]:
    """Run n_episodes simulations using a noisy stabilizing teacher and return trajectories."""
    spec = ENV_SPECS[env_key]
    rng = np.random.default_rng(seed)
    K_teacher = _teacher_gain(env_key)
    env = make_env(env_key)
    episodes: list[dict[str, np.ndarray]] = []
    try:
        for _ in range(n_episodes):
            x = set_initial_state(env, env_key, rng, scale=1.0)
            states = [x.copy()]
            actions = []
            for _ in range(horizon):
                u_nom = float((-K_teacher @ x)[0])
                u = float(np.clip(u_nom + rng.normal(0.0, exploration_std * spec.action_high), spec.action_low, spec.action_high))
                _, _, terminated, truncated, _ = env.step(np.array([u], dtype=np.float32))
                x = get_physical_state(env, env_key)
                actions.append([u])
                states.append(x.copy())
                if terminated or truncated:
                    break
            if len(actions) >= 2:
                episodes.append({
                    "states": np.asarray(states, dtype=float),
                    "actions": np.asarray(actions, dtype=float),
                })
    finally:
        env.close()
    return episodes


def stack_snapshots(episodes: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack episode trajectories into (X, Y, U) columns without crossing episode boundaries."""
    xs = [ep["states"][:-1].T for ep in episodes]
    ys = [ep["states"][1:].T for ep in episodes]
    us = [ep["actions"].T for ep in episodes]
    return np.hstack(xs), np.hstack(ys), np.hstack(us)


def add_gaussian_noise(
    episodes: list[dict[str, np.ndarray]],
    noise_level: float,
    coord_rms: np.ndarray,
    seed: int,
) -> list[dict[str, np.ndarray]]:
    """Add i.i.d. Gaussian observation noise scaled by noise_level * coord_rms to episode states."""
    if noise_level <= 0.0:
        return [{"states": ep["states"].copy(), "actions": ep["actions"].copy()} for ep in episodes]
    rng = np.random.default_rng(seed)
    noisy_eps = []
    for ep in episodes:
        noise = rng.normal(0.0, noise_level * coord_rms, size=ep["states"].shape)
        noisy_eps.append({"states": ep["states"] + noise, "actions": ep["actions"].copy()})
    return noisy_eps
