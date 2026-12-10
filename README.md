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
# Run unit and integration tests
python -m pytest -q

# Run all 4 models x 3 environments (clean + Gaussian noise + control) and generate plots
python experiments/run_all.py --output results
```

## Code and result changes

- [Controller evaluation](src/control.py) pairs initial conditions and per-episode observation noise across controllers. [Control metrics](results/tables/control_metrics.csv) distinguish full-horizon survival from upright stabilization. Stabilization requires completing the trial and keeping each pole joint within 0.1 rad of upright and 0.5 rad/s of zero angular speed over the final 20 steps.
- The [experiment runner](experiments/run_all.py) caps each 20-step rollout at 100 RMSE before aggregation. [Prediction metrics](results/tables/prediction_metrics.csv) report the divergence rate separately. Rerunning the experiment also regenerates the four comparison plots in [results/figures](results/figures/).
- The [submission PDF](output/pdf/short_report.pdf) and its [LaTeX source](report/short_report.tex) reflect the regenerated results. The [regression tests](tests/test_experiment_metrics.py) verify the paired trials, rollout cap, and stabilization metric.

## PowerPoint and presentation PDF

The [PowerPoint source](report/Data_Driven_DMDc_Presentation.pptx) reflects the verified results and includes the regenerated plots on slides 7–10. Re-export `Data_Driven_DMDc_Presentation.pdf` from this deck for a matching slides PDF.

| Slides | Revision |
| --- | --- |
| 4 and 10 | The four-step fit is described as part of the complete physics-informed method. Conclusions are scoped by benchmark and metric. |
| 6 and 11 | The protocol describes paired trials, the rollout cap, divergence, survival, and upright stabilization. It notes that fitting and feedback noise vary together and that some Double Pendulum training episodes ended early. The linearization notes distinguish fitted DMDc matrices from finite differences for nonlinear models. |
| 7 · Pendulum | Uncontrolled DMD completes every trial and stabilizes none. Its mean cost is 258.64 at every tested noise level. Physics-informed DMDc has the lowest 20-step rollout RMSE at every noise level. Nonlinear Features has the lowest one-step RMSE at 1% noise. |
| 8 · CartPole | At 7% noise, the physics-informed model stabilizes every trial and has a mean cost of 0.0551, compared with 0.0577–0.0580 for the other controllable models. |
| 9 · Double Pendulum | The physics-informed model stabilizes all clean and 1%-noise trials under the original training protocol. At 2%, 5%, and 7% noise, survival is 100%, 100%, and 70%, and zero trials meet the final upright criterion. In clean prediction it diverges on 13 of 15 rollouts. Ordinary DMDc completes all 15 rollouts and stabilizes 10 of 10 clean control trials in a follow-up fit using near-upright transitions. |
