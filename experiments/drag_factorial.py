"""Run the paired drag-by-training-budget experiment from a saved configuration."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

# This script shares a name with a source module. Import the archived orchestration
# through its package path to keep the simulator import unambiguous.
sys.path.insert(0, str(ROOT))
from experiments.structural_mismatch import collect, select_models
from dmdc import OriginalDMDcModel
from drag_ablation import MatchedDragModel
from structural_mismatch import DEPLOYABLE, ExpandedNonlinearModel, StructuredDragModel, evaluate


def collect_training(drag, seed, count, config):
    horizon = config['training_episode_steps']
    states, actions = collect(drag, seed, (count + horizon - 1) // horizon, horizon,
                              config['angle_bound'], config['velocity_bound'])
    x = states[:, :-1].reshape(-1, 2)[:count].T
    y = states[:, 1:].reshape(-1, 2)[:count].T
    u = actions.reshape(-1, 1)[:count].T
    mask = (np.abs(x[1]) < 8 - 1e-6) & (np.abs(y[1]) < 8 - 1e-6)
    return x[:, mask], y[:, mask], u[:, mask]


def estimators():
    return {
        'DMDc': OriginalDMDcModel(),
        'Nonlinear features': ExpandedNonlinearModel(),
        'Incomplete physics': StructuredDragModel(),
        'Corrected physics': StructuredDragModel(include_drag=True),
        'Matched unrestricted': MatchedDragModel(constrained=False),
        'Matched kinematics': MatchedDragModel(constrained=True),
    }


def failed_metrics(episodes, config):
    horizon = config['horizon']
    penalty = config['failure_penalty']
    return {
        'reliable_horizon': 0, 'wilson_horizon': 0,
        'normalized_one_step_rmse': float('inf'),
        'penalized_rollout_rmse': penalty, 'numerical_failure_rate': 1.0,
        'prefix_coverage': [0.0] * horizon,
        'episodes': [
            {'episode': i, 'tolerance_prefix': 0, 'finite_steps': 0,
             'normalized_one_step_rmse': float('inf'), 'penalized_rollout_rmse': penalty}
            for i in range(episodes)
        ],
    }


def run(config, output_root):
    model_names = list(estimators())
    config = {**config, 'models': model_names,
              'collection': 'local feedback and uniform torque excitation, speed-cap mask',
              'split_policy': 'fresh training stream by budget and repeat; paired evaluation by repeat',
              'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ('experiments/drag_factorial.py',
                                             'experiments/structural_mismatch.py',
                                             'src/drag_ablation.py', 'src/structural_mismatch.py',
                                             'src/dmdc.py', 'src/physics_informed.py')},
              'versions': {name: version(name) for name in ('numpy', 'pandas', 'gymnasium', 'scipy')}}
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    output = Path(output_root) / identity
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    fits, episodes, selections = [], [], []
    for repeat in range(config['repeats']):
        base = config['base_seed'] + repeat * 10000
        for drag in config['drags']:
            splits = {
                name: collect(drag, base + offset, config[f'{name}_episodes'], config['horizon'],
                              config['angle_bound'], config['velocity_bound'])
                for name, offset in [('validation', 1), ('test', 2)]
            }
            for count in config['sample_counts']:
                # Counts are encoded in the seed, so running a subgrid preserves results.
                seed = base + 3000 + count
                X, Xn, U = collect_training(drag, seed, count, config)
                scales = np.maximum(np.sqrt(np.mean(X**2, axis=1)), 1e-6) if X.size else np.ones(2)
                condition = {'repeat': repeat, 'drag': drag, 'sample_count': count,
                             'training_seed': seed, 'validation_seed': base + 1, 'test_seed': base + 2}
                evaluated = {}
                for name, model in estimators().items():
                    fit = {**condition, 'model': name, 'fit_transitions': X.shape[1],
                           'state_rms': scales.tolist()}
                    start = perf_counter()
                    try:
                        if not X.size:
                            raise ValueError('no unsaturated transitions')
                        model.fit(X, Xn, U)
                        fit.update(status='least squares complete', seconds=perf_counter() - start,
                                   parameters=model.n_parameters, condition_number=model.condition_number)
                        if isinstance(model, OriginalDMDcModel):
                            fit.update(rank=model.result.p, coefficients=np.column_stack((model.A, model.B)).tolist())
                        else:
                            fit.update(rank=model.feature_rank, coefficients=model.coefficients.tolist())
                            if hasattr(model, 'scales'):
                                fit['feature_scales'] = model.scales.tolist()
                        if name == 'Corrected physics':
                            fit['coefficient_l2_error'] = float(np.linalg.norm(
                                model.coefficients - [15, 3, 0, -drag]))
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                        fit.update(status='fit failed', error=str(error), seconds=perf_counter() - start)
                    evaluated[name] = {}
                    for split, data in splits.items():
                        metric = (evaluate(model, *data, scales, config['epsilon_radians'],
                                           config['minimum_coverage'], config['failure_penalty'],
                                           include_episodes=True)
                                  if fit['status'] != 'fit failed' else failed_metrics(len(data[0]), config))
                        episodes.extend({**condition, 'model': name, 'split': split, **episode}
                                        for episode in metric.pop('episodes'))
                        evaluated[name][split] = metric
                        for key in ('reliable_horizon', 'wilson_horizon', 'normalized_one_step_rmse',
                                    'penalized_rollout_rmse', 'numerical_failure_rate'):
                            fit[f'{split}_{key}'] = metric[key]
                        fit[f'{split}_prefix_coverage'] = metric['prefix_coverage']
                    fits.append(fit)
                for rule, name in select_models({name: evaluated[name]['validation'] for name in DEPLOYABLE}).items():
                    val, test = evaluated[name]['validation'], evaluated[name]['test']
                    horizon = val['reliable_horizon']
                    selections.append({**condition, 'rule': rule, 'model': name,
                                       'validation_horizon': horizon, 'test_horizon': test['reliable_horizon'],
                                       'test_rollout_rmse': test['penalized_rollout_rmse'],
                                       'test_coverage_at_validation_horizon': test['prefix_coverage'][horizon-1] if horizon else None})
        print(f"Completed repeat {repeat + 1}/{config['repeats']}", flush=True)
    frame = pd.DataFrame(fits)
    frame.to_json(output / 'fits.json', orient='records', indent=2, double_precision=15)
    pd.DataFrame(episodes).to_csv(output / 'episodes.csv.gz', index=False,
                                  compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(selections).to_csv(output / 'selection.csv', index=False)
    cells = summarize(frame, config)
    (output / 'summary.json').write_text(json.dumps({'study_id': identity, 'config': config, 'cells': cells}, indent=2) + '\n')
    print(output, flush=True)
    return output


def summarize(frame, config):
    cells = []
    for (drag, count), condition in frame.groupby(['drag', 'sample_count']):
        horizon = condition.pivot(index='repeat', columns='model', values='test_reliable_horizon')
        rollout = condition.pivot(index='repeat', columns='model', values='test_penalized_rollout_rmse')
        structured, flexible = 'Incomplete physics', 'Nonlinear features'
        diff = horizon[structured] - horizon[flexible]
        log_ratio = np.log10(rollout[flexible].clip(lower=1e-12) / rollout[structured].clip(lower=1e-12))
        indices = np.random.default_rng(config['bootstrap_seed']).integers(
            len(diff), size=(config['bootstrap_repeats'], len(diff))
        )
        interval = lambda values: np.quantile(values.to_numpy()[indices].mean(axis=1), [.025, .975]).tolist()
        horizon_ci = interval(diff)
        cells.append({
            'drag': float(drag), 'sample_count': int(count), 'pairs': len(diff),
            'median_horizon': horizon.median().to_dict(),
            'median_rollout_rmse': rollout.median().to_dict(),
            'mean_horizon_difference': float(diff.mean()), 'horizon_ci': horizon_ci,
            'mean_log_rollout_advantage': float(log_ratio.mean()), 'rollout_ci': interval(log_ratio),
            'neither_useful': bool(horizon[[structured, flexible]].median().max() < config['useful_horizon']),
            'inconclusive': bool(horizon_ci[0] <= 0 <= horizon_ci[1]),
        })
    return cells


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/drag_factorial.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/drag_factorial')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.pilot:
        config.update(sample_counts=[100, 500, 2500], drags=[0, 0.5, 2], repeats=2,
                      validation_episodes=12, test_episodes=24)
    run(config, args.output)
