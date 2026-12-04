"""Export the discrete comparison and its source data for the paper and site."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(summary_path, manuscript, web):
    study = json.loads(summary_path.read_text())
    cells = study['cells']
    counts = sorted({cell['sample_count'] for cell in cells})
    drags = sorted({cell['drag'] for cell in cells})
    lookup = {(cell['drag'], cell['sample_count']): cell for cell in cells}
    fig, axes = plt.subplots(2, 1, figsize=(7.7, 6.8), layout='constrained', sharex=True)
    for ax, key, interval, title, limit in (
        (axes[0], 'mean_horizon_difference', 'horizon_ci', 'Reliable horizon difference (steps)', 30),
        (axes[1], 'mean_log_rollout_advantage', 'rollout_ci', 'Penalized rollout error (log₁₀ ratio)', 2),
    ):
        z = np.array([[lookup[d, n][key] for n in counts] for d in drags])
        image = ax.imshow(z, cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
        fig.colorbar(image, ax=ax, shrink=.83, extend='max' if z.max() > limit else 'neither')
        for i, d in enumerate(drags):
            for j, n in enumerate(counts):
                cell = lookup[d, n]
                lo, hi = cell[interval]
                marker = ('*' if lo <= 0 <= hi else '') + ('†' if cell['neither_useful'] else '')
                ax.text(j, i, f'{cell[key]:+.1f}{marker}\n[{lo:+.1f}, {hi:+.1f}]',
                        ha='center', va='center', fontsize=8,
                        color='white' if abs(cell[key]) > limit * .62 else '#14222a')
        ax.set(xticks=range(len(counts)), xticklabels=[f'{n:,}' for n in counts],
               yticks=range(len(drags)), yticklabels=[f'{d:g}' for d in drags],
               xlabel='Training transitions', title=title)
    axes[0].set_xlabel('')
    for ax in axes:
        ax.set_ylabel('Quadratic drag coefficient')
    fig.suptitle('Incomplete structured regression versus expanded nonlinear regression\n'
                 'Positive (blue) favors incomplete physics · Negative (red) favors nonlinear regression',
                 fontsize=12)
    manuscript.mkdir(parents=True, exist_ok=True)
    web.mkdir(parents=True, exist_ok=True)
    filename = 'model_suitability.png'
    fig.savefig(manuscript / filename, dpi=230)
    (web / filename).write_bytes((manuscript / filename).read_bytes())
    (web / 'drag_factorial_v1.json').write_text(json.dumps(study, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--manuscript', type=Path, default=Path('report/figures'))
    parser.add_argument('--web', type=Path, default=Path('web/public/assets'))
    args = parser.parse_args()
    render(args.summary, args.manuscript, args.web)
