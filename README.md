# Physics-Informed DMDc for Robotic Systems

**Authors:** Jackson McKinley and Grant Lawley

This code repository reproduces data-driven model identification and control comparisons for Gymnasium Pendulum-v1 and InvertedPendulum-v5. It includes the original DMDc baseline, an unconstrained nonlinear-feature regression baseline, a physics-structured estimator, and a five-step refinement. The structured model is this project’s implementation; it is not the piDMD algorithm.

This is a code-only GitHub submission. The assignment manuscript (LaTeX source and PDF), saved figures, raw trajectories, and generated result tables are excluded. The local `report/`, `output/`, and `results/` folders are Git-ignored; experiment scripts and notebooks recreate generated data and figures under `results/` when run.

## Environment

Python 3.11 or newer is required. Direct dependencies are pinned in `requirements.txt` and `pyproject.toml`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

## Reproduce

From the repository root, run these commands in order. The clean comparison collects training, validation, and test trajectories; the robustness stage adds noisy identification, noisy feedback, and sample-efficiency studies; the finalizer creates the paired summaries and figures. The final command runs physical process/actuator/combined disturbance, five-step fitting, and impulse-recovery experiments.

```bash
python experiments/reproduce_paper.py
python experiments/physics_informed_comparison.py --output results/physics_informed --seeds 10
python experiments/physics_informed_robustness.py --data results/physics_informed --output results/physics_informed
python experiments/finalize_physics_study.py
python experiments/disturbance_robustness.py --output results/disturbance_extension --measurement-replicates 10
```

The main Jupyter workflow is `notebooks/final_reproduction.ipynb`. It covers the original numerical example, clean prediction/control, measurement noise, and sample efficiency. `notebooks/disturbance_robustness.ipynb` covers physical disturbances, multi-step fitting, and impulse recovery. Both notebooks call the accompanying source modules and regenerate outputs locally; the notebooks intentionally have no cached result outputs. Register the active environment as the project kernel once with `python -m ipykernel install --user --name dmdc-control --display-name "Python 3.11 (DMDc project venv)"`. Select this kernel in Jupyter. To run either notebook end-to-end from a terminal, use `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dmdc-control notebooks/final_reproduction.ipynb` and the same command with `notebooks/disturbance_robustness.ipynb`.

Generated trajectories, tables, and figures are stored below `results/` and ignored by Git. The scripts retain per-seed and per-episode metrics, fitted parameters, eigenvalues, and rollout data for inspection after a run. Do not stage or commit these generated files for the current code-only submission.

## Model summary

Original DMDc fits `x[k+1] = A x[k] + B u[k]` by truncated SVD regression on augmented state/action snapshots. The nonlinear-feature baseline uses a fixed trigonometric feature library and ordinary least squares to predict next state directly, without imposing kinematic constraints. For Pendulum-v1, the physics-structured model fits angular acceleration `a sin(theta) + b u + c omega` from velocity differences and preserves semi-implicit integration. For InvertedPendulum-v5, it fits cart and pole accelerations using `[sin(theta), v, omega, omega^2 sin(theta), u]`, then uses trapezoidal position/angle updates. Neither structured model receives hidden simulator masses or inertias.

Disturbance levels are scaled to clean training velocity RMS. Process noise is a discrete per-step velocity perturbation rather than a continuous-time diffusion intensity. The disturbance notebook reports endpoint errors at 1, 5, 10, 20, and 50 steps, numerical divergence, healthy-angle exits, recovery success, angle deviation, and control saturation.
