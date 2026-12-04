# When Physics Helps and Hurts Data-Driven System Identification

**Authors:** Jackson McKinley and Grant Lawley

This repository contains the paper and reproduction code for data-driven model identification and control comparisons for Gymnasium Pendulum-v1 and InvertedPendulum-v5. It includes the original DMDc baseline, an unconstrained nonlinear-feature regression baseline, a physics-structured estimator, and a five-step refinement. The structured model is this project’s implementation; it is not the piDMD algorithm.

The repository includes the revised [paper PDF](output/pdf/dmdc_final_paper.pdf), [LaTeX source](report/dmdc_final_paper.tex), custom style, and the selected figures referenced by the manuscript. Raw trajectories, generated result tables, exploratory outputs, ZIP exports, and LaTeX build intermediates remain ignored. See [report/README.md](report/README.md) for paper and Overleaf instructions.

## Research question

Under what conditions does known mechanical structure improve data-driven identification, and when does it become a liability?

1. **Learning Motion.** Accurate structure gives excellent broad Pendulum-v1 predictions. On InvertedPendulum-v5 it improves one-step error, while direct nonlinear regression has the best 50-step prediction.
2. **Breaking the Assumptions.** The original refit-versus-transfer study shows a reversal when quadratic drag is missing. The new factorial study confirms that reversal at each of five sample budgets. At the strongest drag, expanding the training data from 100 to 2,500 transitions improves the median flexible horizon from 31 to 42 steps. Incomplete physics stays near 12. The matched kinematic comparison reaches the 50-step ceiling in both variants.
3. **Controlling Motion.** The tested local LQRs show similar regulation despite the forecast differences. Quadratic drag has a zero derivative at the upright equilibrium and can still affect motion away from equilibrium.

Read the [manuscript](output/pdf/dmdc_final_paper.pdf), [research audit](research/audit.md), [related-work comparison](research/related_work.md), and [reproduction notebook](notebooks/research_reproduction.ipynb).

## Reproduce the factorial study and matched-feature comparison

From the project environment:

```bash
python experiments/drag_factorial.py --pilot
study_dir=$(python experiments/drag_factorial.py | tail -n 1)
python experiments/render_model_suitability.py "$study_dir/summary.json"
```

The runner prints the output directory. The identifier includes source and package versions. If any change, pass the printed directory to the renderer. The [configuration](configs/drag_factorial.json) specifies five budgets, five drag levels, ten independent training collections per cell and disjoint validation and test streams. It uses common random numbers across drag levels. The fit table records coefficients, feature scaling, rank, condition number, timing and forecast failures. Episode-level rows and validation-selection outcomes are saved alongside it. The versioned [aggregate](web/public/assets/drag_factorial_v1.json) supports the published figure.

## Environment

Python 3.11 or newer is required. Direct dependencies are pinned in `requirements.txt` and `pyproject.toml`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

## Reproduce

From the repository root, run these commands in order. The clean comparison collects training, validation, and test trajectories; the robustness stage adds noisy identification, noisy feedback, and sample-efficiency studies; the finalizer creates the paired summaries and figures. The disturbance command runs physical process/actuator/combined disturbance, five-step fitting, and impulse-recovery experiments. The structural-mismatch command runs four drag levels with ten independent training collections, separate validation/test sets, and validation-only model selection. The last command renders the manuscript figures from the saved result tables into `report/figures/`.

```bash
python experiments/reproduce_paper.py
python experiments/physics_informed_comparison.py --output results/physics_informed --seeds 10
python experiments/physics_informed_robustness.py --data results/physics_informed --output results/physics_informed
python experiments/finalize_physics_study.py
python experiments/disturbance_robustness.py --output results/disturbance_extension --measurement-replicates 10
python experiments/structural_mismatch.py --output results/structural_mismatch/study --repeats 10 --base-seed 96000
python experiments/render_manuscript_figures.py --results results --output report/figures
```

The focused research extension is `notebooks/structural_mismatch.ipynb`: it compares refitting with frozen nominal parameters, evaluates an empirical prediction-tolerance horizon, and tests model selection under matched LQR trials. Its corrected-physics model is a diagnostic reference excluded from selection. The original fixed-budget study supplies refit and frozen-coefficient evidence. The independent clean budget-by-drag extension is reproduced with the main research notebook.

The main Jupyter workflow is `notebooks/final_reproduction.ipynb`. It covers the original numerical example, clean prediction/control, measurement noise, and sample efficiency. `notebooks/disturbance_robustness.ipynb` covers physical disturbances, multi-step fitting, and impulse recovery. All three notebooks call the accompanying source modules and regenerate outputs locally; the notebooks intentionally have no cached result outputs. Register the active environment as the project kernel once with `python -m ipykernel install --user --name dmdc-control --display-name "Python 3.11 (DMDc project venv)"`. Select this kernel in Jupyter. To run a notebook end-to-end from a terminal, use `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dmdc-control notebooks/final_reproduction.ipynb` and the same command with `notebooks/disturbance_robustness.ipynb` or `notebooks/structural_mismatch.ipynb`.

Generated trajectories, result tables, and experiment plots are stored below `results/` and ignored by Git. The scripts retain per-seed and per-episode metrics, fitted parameters, eigenvalues, and rollout data for inspection after a run. Only the selected manuscript figures in `report/figures/` are tracked. Tables in the manuscript are static LaTeX; review their values when rerunning or changing experiments.

## Model summary

Original DMDc fits `x[k+1] = A x[k] + B u[k]` by truncated SVD regression on augmented state/action snapshots. The nonlinear-feature baseline uses a fixed trigonometric feature library and ordinary least squares to predict next state directly, without imposing kinematic constraints. For Pendulum-v1, the physics-structured model fits angular acceleration `a sin(theta) + b u + c omega` from velocity differences and preserves semi-implicit integration. For InvertedPendulum-v5, it fits cart and pole accelerations using `[sin(theta), v, omega, omega^2 sin(theta), u]`, then uses trapezoidal position/angle updates. Neither structured model receives hidden simulator masses or inertias.

Process-disturbance levels are scaled to clean training velocity RMS; actuator-noise levels are fractions of the action limit. Process noise is a discrete per-step velocity perturbation rather than a continuous-time diffusion intensity. The disturbance notebook finishes by rendering manuscript figures and compiling the paper when `latexmk` is installed. It reports endpoint errors at 1, 5, 10, 20, and 50 steps, numerical divergence, healthy-angle exits, recovery success, angle deviation, and control saturation.

## Build the paper

Install TeX Live (or MacTeX) with `latexmk`, then run from the repository root:

```bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf report/dmdc_final_paper.tex
```

This produces `output/pdf/dmdc_final_paper.pdf`. The bibliography is embedded in the LaTeX source. To continue editing in Overleaf, upload the contents of `report/` (source, style, and `figures/`) as the project root and select `dmdc_final_paper.tex` with pdfLaTeX. See the [paper README](report/README.md) for details.

To create the complete Overleaf handoff from the current checkout, run `python experiments/export_overleaf.py`. It writes `output/overleaf_export.zip`, including the paper, its figures and the reproduction notebooks with code. Stage intended new source files first so the exporter can use the versioned file list. The ZIP omits raw data, cached outputs, earlier drafts, and build files.

## Reliability-study interpretation

The reliable horizon is the largest tested prefix (up to 50 steps) meeting a 0.05-radian angle-error tolerance on at least 90% of validation trajectories. It is an empirical statistic rather than a stability or safety guarantee. Target-condition validation for frozen models is separate from evaluating their nominal advertised horizon under unseen physics. The study uses fresh collection streams for each of ten repeats; original clean/noise intervals retain their earlier, fixed-collection interpretation. The unified notebook ties together nominal identification, structural mismatch and feedback. The original notebooks supply supporting diagnostics.
