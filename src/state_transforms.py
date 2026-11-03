"""Observation-to-state mappings for Gymnasium environments."""
import numpy as np

def pendulum_state(observation):
    """InvertedPendulum observation already uses [position, angle, velocities]."""
    state = np.asarray(observation, dtype=float).reshape(-1)
    if state.size != 4:
        raise ValueError(f"expected four pendulum state values, got {state.size}")
    return state.copy()

def reacher_state(observation, angle_reference=None):
    """Decode joint angles and velocities; unwrap locally about a reference."""
    obs = np.asarray(observation, dtype=float).reshape(-1)
    if obs.size < 8:
        raise ValueError("Reacher observation must contain at least eight values")
    theta = np.arctan2(obs[2:4], obs[0:2])
    if angle_reference is not None:
        ref = np.asarray(angle_reference, dtype=float)
        theta = ref + (theta - ref + np.pi) % (2 * np.pi) - np.pi
    return np.r_[theta, obs[6:8]]
