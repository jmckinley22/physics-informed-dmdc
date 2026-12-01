# Research site

Vite static site for GitHub Pages. From `web/`, run `npm ci`, `npm test`, and `npm run build`. The Actions workflow sets `GITHUB_PAGES=true` and derives the base path from `GITHUB_REPOSITORY`. No API service is required.

## Feasibility status

`src/compute.worker.js` lazy-loads Pyodide, NumPy, and SciPy only after opening the laboratory. It provides the original joint SVD DMDc fit, SciPy `solve_discrete_are` LQR, and a transition using the same nonlinear drag equation, clipping, and semi-implicit update from `src/structural_mismatch.py`. Browser/native equality, worker cold-start, package loading from the Pages origin, memory, and sustained runtime have not been measured in an actual browser deployment. The DMDc demo input is synthetic and must not be confused with published experiments.

The official MuJoCo WebAssembly path remains unverified. The site does not replace `InvertedPendulum-v5` with another CartPole. Until the upstream JS bindings are shown to load on Pages without cross-origin isolation requirements, and the original Gymnasium model XML and environment configuration are compared field by field, that experiment is represented only by its precomputed paper figures and exported metrics. No online computation is claimed for that environment.

Published values are exported from `results/physics_informed/tables/clean_prediction_metrics.json`; paper figures are copied from `report/figures/`. These display immediately without initializing Python. The site marks them as precomputed research outputs.

## Live experiment scope

The browser worker now exposes DMDc (including p/r rank choices and affine offsets), nonlinear feature least squares, structured quadratic-drag regression, prediction metrics, discrete SciPy LQR, and a deterministic drag-pendulum rollout. The page currently offers the rollout directly; regression/LQR entry controls and parity checks remain in progress. SciPy's WASM wheel loading and numerical equality have not yet been confirmed in a browser.

For the original `InvertedPendulum-v5` from the repository's Gymnasium 1.2.0 / MuJoCo 3.17.0 setup, the installed source uses `inverted_pendulum.xml`, RK4, MuJoCo timestep 0.02 s, frame skip 2 (control interval 0.04 s), state `[cart position, pole angle, cart velocity, pole angular velocity]`, action limits `[-3, 3]`, angle termination `abs(theta) > 0.2`, nonfinite termination, and a 1,000-control-step TimeLimit. No WASM simulation is exposed until the original model and this transition behavior are verified against the official browser bindings.
