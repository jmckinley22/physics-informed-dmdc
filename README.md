# From Data to Dynamics: Predictive Modeling and Optimal Control of Simulated Systems via DMDc

**Authors:** Jackson McKinley and Grant Lawley

The Johns Hopkins Mathematical Methods for Engineers project derives dynamic mode decomposition and its controlled extension, then applies the fitted models to simulated mechanical prediction and regulation. Read the [course paper](output/pdf/dmdc_final_paper.pdf), [native LaTeX](report/dmdc_final_paper.tex), [citation and evidence audit](research/citation_audit.md), and [reproduction notebook](notebooks/research_reproduction.ipynb). The [paper README](report/README.md) links the full-length archive and presentation materials.

## Research question

How can Dynamic Mode Decomposition with Control be used to identify, predict, and control mechanical systems, and how does incorporating physical knowledge affect its performance?

1. **DMD and DMDc.** The reference-paper example recovers closed-loop eigenvalues with DMD and open-loop eigenvalues with known-input-matrix DMDc. Independent excitation allows joint identification when the augmented snapshots have full row rank.
2. **Predicting motion.** Accurate structure gives close broad-motion Pendulum-v1 predictions. In InvertedPendulum-v5, structure reduces one-step error while direct nonlinear regression has the lowest clean 50-step endpoint error.
3. **Controlling motion.** CartPole controllers designed with DMDc, nonlinear regression, and structured regression yield similar local LQR costs to the simulator-reference controller.
4. **Missing physics.** The factorial study varies quadratic drag and training budget. At maximum drag, incomplete physics rises from 11 to 12 median reliable steps, expanded nonlinear regression rises from 31 to 42, and corrected physics reaches 50 at both budgets. The matched-feature ablation reaches the 50-step ceiling with both variants.

The archived manuscript, scripts, and notebooks retain supporting studies on transfer, measurement noise, sample efficiency, trajectory refinement, disturbances, and recovery.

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
python experiments/reproduce_paper.py --output results/dmdc_reproduction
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

Install TeX Live (or MacTeX) with `latexmk`, Biber, and biblatex-apa, then run from the repository root:

```bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf report/dmdc_final_paper.tex
```

This produces `output/pdf/dmdc_final_paper.pdf`. The APA bibliography is generated with Biber from `report/references.bib`. To continue editing in Overleaf, upload the contents of `report/` (source, bibliography, style, and `figures/`) as the project root and select `dmdc_final_paper.tex` with pdfLaTeX. See the [paper README](report/README.md) for details.

To create the complete Overleaf handoff from the current checkout, run `python experiments/export_overleaf.py`. It writes `output/overleaf_export.zip`, including the paper, its figures and the reproduction notebooks with code. Stage intended new source files first so the exporter can use the versioned file list. The ZIP omits raw data, cached outputs, earlier drafts, and build files.

## Reliability-study interpretation

The reliable horizon is the largest tested prefix (up to 50 steps) meeting a 0.05-radian angle-error tolerance on at least 90% of evaluated trajectories. The main factorial comparison reports descriptive horizons from held-out test trajectories. It is an empirical statistic rather than a stability or safety guarantee. Target-condition validation for frozen models is separate from evaluating their nominal advertised horizon under unseen physics. The study uses fresh collection streams for each of ten repeats; original clean/noise intervals retain their earlier, fixed-collection interpretation. The unified notebook ties together nominal identification, structural mismatch and feedback. The original notebooks supply supporting diagnostics.
