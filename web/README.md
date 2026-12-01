# Research site

Vite static site for GitHub Pages. From `web/`, run `npm ci`, `npm test`, and `npm run build`. The Actions workflow sets `GITHUB_PAGES=true` and derives the base path from `GITHUB_REPOSITORY`. No API service is required.

## Feasibility status

`src/compute.worker.js` lazy-loads Pyodide, NumPy, and SciPy only after opening the laboratory. It provides the original joint SVD DMDc fit, SciPy `solve_discrete_are` LQR, and a transition using the same nonlinear drag equation, clipping, and semi-implicit update from `src/structural_mismatch.py`. Browser/native equality, worker cold-start, package loading from the Pages origin, memory, and sustained runtime have not been measured in an actual browser deployment. The DMDc demo input is synthetic and must not be confused with published experiments.

The live lab uses the official `@mujoco/mujoco` 3.17.0 single-thread WebAssembly bindings with the checked-in Gymnasium `InvertedPendulum-v5` XML. The model is loaded only when the lab enters the viewport. It retains the source RK4 integrator, 0.02 s timestep, two-step frame skip, state order, actuator limits, nonfinite/angle termination, and 1,000-control-step limit. A Gymnasium `reset(seed=0)` state and one action were compared against native Python and match to floating-point precision. The browser worker uses static WASM and XML assets; it requires no cross-origin isolation headers. No alternate CartPole implementation is substituted.

Published values are exported from `results/physics_informed/tables/clean_prediction_metrics.json`; paper figures are copied from `report/figures/`. These display immediately without initializing Python. The site marks them as precomputed research outputs.

## Live experiment scope

The Pyodide worker exposes DMDc (including p/r rank choices and affine offsets), nonlinear feature least squares, structured quadratic-drag regression, prediction metrics, discrete SciPy LQR, and a deterministic drag-pendulum rollout. The current live experiment view is the actual MuJoCo environment. Published charts are marked as precomputed; newly stepped states are labeled as browser runs.

For the original `InvertedPendulum-v5` from Gymnasium 1.2.0 / MuJoCo 3.17.0, the installed source uses `inverted_pendulum.xml`, RK4, timestep 0.02 s, frame skip 2 (control interval 0.04 s), state `[cart position, pole angle, cart velocity, pole angular velocity]`, action limits `[-3, 3]`, angle termination `abs(theta) > 0.2`, nonfinite termination, and a 1,000-control-step TimeLimit. The initial browser/native transition parity check is also included in the Playwright suite.
