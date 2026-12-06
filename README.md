# Physics-Informed DMDc: Consolidated Experiments

This repository compares **four modeling approaches** across **three mechanical control environments**, evaluating open-loop prediction, simple LQR feedback control, and robustness to Gaussian observation noise.

## Modeling Approaches (`src/models.py`)

1. **DMD (no control)**: $x_{k+1} = A x_k$ via truncated SVD. Cannot choose actions ($u_k = 0$).
2. **DMDc**: $x_{k+1} = A x_k + B u_k$ via truncated SVD on $[X; U]$.
3. **Nonlinear Features**: $x_{k+1} = W \phi(x_k, u_k)$ via ridge-stabilized least squares on trigonometric and state-action features.
4. **Physics-Informed DMDc**: Regresses accelerations $\ddot{q} \approx (v_{k+1} - v_k) / \Delta t$ onto rigid-body Euler–Lagrange features (gravity $\sin\theta$, damping, centrifugal coupling $\omega^2 \sin\theta$, and control input $u$) while enforcing exact kinematic integration for positions and angles.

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

Outputs are written to `results/tables/prediction_metrics.csv`, `results/tables/control_metrics.csv`, and `results/figures/` (`pendulum_comparison.png`, `cartpole_comparison.png`, `double_pendulum_comparison.png`, `all_environments_summary.png`).
