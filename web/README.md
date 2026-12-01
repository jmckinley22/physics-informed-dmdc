# Research site

The Vite single-page site deploys to GitHub Pages. From `web/`, run `npm ci`, `npm test`, and `npm run build`. The Actions workflow only publishes `main` and uploads the single artifact required by GitHub Pages. No secrets, backend, or account are needed.

## Live experiment

The lab runs the original Gymnasium `InvertedPendulum-v5` XML with official `@mujoco/mujoco` 3.17.0 single-thread WebAssembly bindings. It preserves RK4, the 0.02 s physics timestep, two substeps per 0.04 s control step, Gymnasium state ordering, actuator bounds, and episode termination. The seeded initial state and an action transition match native Gymnasium at floating-point precision. The single-thread build does not require cross-origin isolation headers.

## Published results

The first view centers the live experiment and one published metrics summary. The eight research figures and the methods/paper gallery remain available in collapsed sections. Published files are labeled as precomputed. `web/public/assets/` contains only the 13 assets used by those views; the original experiment outputs remain in the research repository.

The source-only `src/compute.worker.js` retains the browser DMDc, LQR, regression, and metric routines for future UI controls. The focused page does not instantiate it; adding it back will require an explicit user-facing control and E2E coverage. If invoked, it loads pinned Pyodide, NumPy, and SciPy from their free CDN on demand.
