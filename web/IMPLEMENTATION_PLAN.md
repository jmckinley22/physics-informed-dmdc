# Presentation-aligned research laboratory

## Audit findings

- `src/dmd.py` and `src/dmdc.py` are the authoritative SVD estimators. `experiments/reproduce_paper.py` and the first section of `notebooks/final_reproduction.ipynb` define the 2D demonstration and its expected eigenvalues.
- `src/physics_informed.py` supplies direct nonlinear-feature, physics-structured and episode-contained five-step models. `src/lqr_controller.py` supplies controllability checks, DARE synthesis and closed-loop diagnostics.
- The MuJoCo worker contains the original InvertedPendulum XML, 0.04 s control step, actuator bounds, and reference finite-difference LQR. The compute worker previously mirrored DMDc, LQR and regression but lacked ordinary DMD/known-B integration and did not consistently enforce source rank/metric semantics.
- The repository includes verified figures, tables, paper source and a PDF, plus published mismatch coverage JSON. The named presentation deck is not present in the repository, so presentation-specific statements must be checked against the paper and experiment artifacts until the deck is available.

## Milestones

1. **Original DMD/DMDc reproduction — implemented:** Pyodide loads the native Python estimators; the site computes the closed-loop aliasing example, known-B recovery, fixed-feedback joint fit, independent excitation, matrices, ranks, errors, trajectories and eigenvalues.
2. **Live identification and prediction — implemented for CartPole:** browser MuJoCo collects seeded, disjoint training and evaluation streams with independent excitation; source DMDc, nonlinear and structured models recursively consume the same held-out actions. Numerical rank and identifiability are displayed. More episode-safe horizons than the first 50 evaluation transitions are not yet available.
3. **Stability and control — implemented for CartPole:** source equilibrium linearizations and LQR design feed unit-circle/open/closed-loop displays; selected learned gains are applied to actual MuJoCo. Visitors can inject matched manual pulses and compare controllers by repeating from reset, but automated side-by-side controller outcome summaries are not yet implemented.
4. **Presentation demonstrations — partial:** all seven experiments have direct hash selectors. A presentation deck was not found, so custom slide-specific presets remain unverified.
5. **Remaining studies — published view only:** Pendulum local/broad prediction, repeated noise/sample-efficiency runs, physical-disturbance aggregates, five-step refinement and structural mismatch are still precomputed paper outputs. Browser controls do not refit these studies.
6. **Final verification — partial:** Vite production build and Node tests pass. New Playwright workflows are authored, but the managed sandbox blocks preview binding (`listen EPERM`); Python tests also cannot run because system Python has neither project dependencies nor pytest. Browser Pyodide parity therefore remains to be run in an environment with browser/network access.

## Scientific safeguards

- Native Python is the algorithm source where Pyodide can execute it; compatibility wrappers only serialize NumPy results for the UI.
- Report fixed-feedback rank deficiency explicitly. Do not infer separate A/B recovery from a deficient augmented snapshot matrix.
- Keep training and evaluation episodes separate; recursive forecasts consume recorded applied actions and never receive later ground-truth states.
- Preserve paper limitations, failure counts and the distinction between live outputs and published aggregate results.
