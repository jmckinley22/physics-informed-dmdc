# Physics-Informed DMDc: Consolidated Experiments

This repository compares **four modeling approaches** across **three mechanical control environments**, evaluating open-loop prediction, simple LQR feedback control, and robustness to Gaussian observation noise.

## Modeling Approaches (`src/models.py`)

1. **DMD (no control)**: $x_{k+1} = A x_k$ via truncated SVD. Cannot choose actions ($u_k = 0$).
2. **DMDc**: $x_{k+1} = A x_k + B u_k$ via truncated SVD on $[X; U]$.
3. **Nonlinear Features**: $x_{k+1} = W \phi(x_k, u_k)$ via ridge-stabilized least squares on trigonometric and state-action features.
4. **Physics-Informed DMDc** uses four-step average accelerations and rigid-body Euler–Lagrange features to fit the velocity dynamics. It advances positions with semi-implicit Euler for Pendulum and trapezoidal integration for the MuJoCo environments.

## Environments (`src/envs.py`)

1. **Pendulum** (`Pendulum-v1`, $\Delta t = 0.05\text{ s}$)
2. **CartPole** (`InvertedPendulum-v5`, $\Delta t = 0.04\text{ s}$)
3. **Double Pendulum** (`InvertedDoublePendulum-v5`, $\Delta t = 0.05\text{ s}$)

## Quick Start

```bash
# Run regression tests
python -m pytest -q

# Run all 4 models x 3 environments (clean + Gaussian noise + control) and generate plots
python experiments/run_all.py --output results
```

## Evaluation and outputs

- Controller comparisons use paired initial conditions and per-episode observation noise. Upright stabilization requires completing the trial and keeping each pole joint within 0.1 rad of upright and 0.5 rad/s of zero angular speed over the final 20 steps. [Control metrics](results/tables/control_metrics.csv)
- Each 20-step rollout contributes at most 100 RMSE before aggregation. The prediction table also reports the divergence rate. [Prediction metrics](results/tables/prediction_metrics.csv) · [Comparison plots](results/figures/)

## Report and presentation

- The short report presents the experimental protocol, results, and near-upright Double Pendulum refit. [Short report PDF](output/pdf/short_report.pdf) · [LaTeX source](report/short_report.tex)
- The 11-slide presentation shows the benchmark plots and distinguishes upright stabilization from survival under observation noise. [Presentation PDF](output/pdf/Data_Driven_DMDc_Presentation.pdf) · [Editable PowerPoint](report/Data_Driven_DMDc_Presentation.pptx)
