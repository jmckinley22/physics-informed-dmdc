import importlib.util
import json
from pathlib import Path

import numpy as np

from drag_ablation import MatchedDragModel
from structural_mismatch import evaluate, reliability_from_errors

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('drag_factorial', ROOT / 'experiments/drag_factorial.py')
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)
CONFIG = json.loads((ROOT / 'configs/drag_factorial.json').read_text())


def test_independent_training_budgets_and_matched_features():
    small = study.collect_training(2, 314, 100, CONFIG)
    repeat = study.collect_training(2, 314, 100, CONFIG)
    large = study.collect_training(2, 1234, 250, CONFIG)
    assert small[0].shape == (2, 100)
    assert large[0].shape == (2, 250)
    np.testing.assert_array_equal(small[0], repeat[0])
    assert not np.array_equal(small[0], large[0][:, :100])
    free = MatchedDragModel(False).fit(*small)
    fixed = MatchedDragModel(True).fit(*small)
    np.testing.assert_array_equal(free.scales, fixed.scales)
    np.testing.assert_allclose(free.coefficients[:, 0], fixed.coefficients[:, 0], atol=1e-12)
    assert free.n_parameters == 36
    assert fixed.n_parameters == 18
    assert fixed.feature_rank == free.feature_rank == 18
    data = study.collect(2, 315, 10, 50)
    metric = evaluate(fixed, *data, [1, 1], include_episodes=True)
    assert metric['reliable_horizon'] == 50
    assert len(metric['episodes']) == 10
    assert all(ep['tolerance_prefix'] == 50 for ep in metric['episodes'])


def test_prefix_failure_persists_and_failed_fits_are_penalized():
    errors = np.zeros((10, 4))
    errors[:2, 1] = np.inf
    result = reliability_from_errors(errors)
    assert result['reliable_horizon'] == 1
    np.testing.assert_allclose(result['prefix_coverage'], [1, .8, .8, .8])
    failure = study.failed_metrics(10, CONFIG)
    assert failure['reliable_horizon'] == 0
    assert failure['penalized_rollout_rmse'] == CONFIG['failure_penalty']
    assert all(ep['finite_steps'] == 0 for ep in failure['episodes'])


def test_factorial_config_produces_paired_reproducible_splits(tmp_path):
    config = {**CONFIG, 'repeats': 2, 'drags': [0, 2], 'sample_counts': [100, 250],
              'validation_episodes': 3, 'test_episodes': 4, 'bootstrap_repeats': 100}
    output = study.run(config, tmp_path)
    fits = json.loads((output / 'fits.json').read_text())
    assert len(fits) == 48
    assert len({fit['training_seed'] for fit in fits}) == 4
    assert {fit['training_seed'] for fit in fits}.isdisjoint(
        {fit[key] for fit in fits for key in ('validation_seed', 'test_seed')}
    )
    assert all(cell['pairs'] == 2 for cell in json.loads((output / 'summary.json').read_text())['cells'])
