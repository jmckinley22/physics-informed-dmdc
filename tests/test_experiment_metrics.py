from types import SimpleNamespace

import numpy as np
import pytest

import control
from experiments.run_all import _rollout_metrics


def test_rollout_caps_finite_errors_and_reports_aborted_rollouts():
    predictions = iter([
        np.array([[0.0], [300.0]]),
        np.array([[0.0], [np.nan]]),
        np.array([[0.0], [0.0]]),
    ])
    model = SimpleNamespace(angle_idx=(), rollout=lambda *_: next(predictions))
    episode = {"states": np.zeros((2, 1)), "actions": np.zeros((1, 1))}

    rmse, divergence_rate = _rollout_metrics(model, [episode] * 3)

    assert rmse == pytest.approx(np.sqrt(20_000 / 3))
    assert divergence_rate == pytest.approx(1 / 3)


def test_noisy_control_trials_stay_paired_after_early_termination(monkeypatch):
    starts = []
    actions = []

    class Plant:
        def __init__(self, episode_length):
            self.episode_length = episode_length

        def step(self, action):
            actions[-1].append(float(action[0]))
            return None, None, len(actions[-1]) == self.episode_length, False, None

        def close(self):
            pass

    def reset(_env, _env_key, rng, scale):
        state = rng.uniform(-0.05, 0.05, size=2)
        starts.append(state)
        actions.append([])
        return state

    plants = iter([Plant(1), Plant(3)])
    monkeypatch.setattr(control, "make_env", lambda _: next(plants))
    monkeypatch.setattr(control, "set_initial_state", reset)
    monkeypatch.setattr(control, "get_physical_state", lambda *_: np.zeros(2))
    params = {"n_episodes": 3, "horizon": 4, "obs_noise_level": 0.07, "coord_rms": np.ones(2)}

    for _ in range(2):
        control.evaluate_controller("pendulum", np.array([[1.0, 0.0]]), **params)

    np.testing.assert_array_equal(starts[:3], starts[3:])
    np.testing.assert_array_equal(
        [episode[0] for episode in actions[:3]], [episode[0] for episode in actions[3:]],
    )


def test_pendulum_survival_does_not_count_as_upright_stabilization():
    result = control.evaluate_controller("pendulum", np.zeros((1, 2)))

    assert result["survival_rate"] == 1.0
    assert result["stabilization_rate"] == 0.0
