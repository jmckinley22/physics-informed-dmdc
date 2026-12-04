# Interactive research site

Overview introduces the paper and previews a saved Pendulum episode. Missing Physics opens with the synchronized replay above the 25-cell factorial map. DMD & DMDc presents the two-state reference example and separate joint-recovery check. Predict Motion offers broad Pendulum and recursive CartPole presets. Optimal Control compares matched local LQR trials. Further Exploration retains the stability, noise, sample-size, disturbance, and five-step refinement workflows. Previous `#experiment-…` links still select their associated workflows.

Model coefficients and forecasts are computed in Pyodide from browser-generated snapshots, with physics in the rotational Pendulum worker or MuJoCo WASM. Published aggregates come from native Python runs. The interactive map reads `public/assets/drag_factorial_v1.json` and choosing a cell only selects live defaults. An explicit run collects browser data. The initial replay uses episode 0, repeat 0 of the archived drag-2 fixed-budget refit study. It replays the saved test inputs through archived coefficients without refitting. `PYTHONPATH=src python web/export_saved_replay.py` verifies the saved cohort metrics while exporting the display asset from local research artifacts. The saved two-state matrices and CartPole controller means in `src/paperResults.json` are extracted from the artifacts listed in that file. The mismatch demo shows the first tolerance violation in one forecast. The study horizon in the published data summarizes independent test trajectories.

From this directory, use `npm run dev` for the local site, `npm test` for Node and Playwright checks, and `npm run build` for the static package. Live browser fitting requires the pinned Pyodide CDN. GitHub Pages uses the existing workflow and repository-relative Vite base.

## What runs in the browser

The interactive laboratory executes the original Gymnasium `InvertedPendulum-v5` MuJoCo XML using pinned `@mujoco/mujoco` 3.17.0 WebAssembly. Physics remains RK4 at 0.02 s with two substeps per 0.04 s control interval, qpos followed by qvel state order, and original actuator bounds. The UI calls the bounded `ctrl` value an actuator command because the XML motor uses gear 100. Reset restores the checked seed 0 state.

The **DMD / DMDc** experiment runs the source `src/dmd.py` and `src/dmdc.py` estimators in Pyodide. It demonstrates closed-loop aliasing and known-B recovery on the published two-state system, plus a one-input excitation check in the browser. The separate native two-input recovery errors are shown from the saved Python result. The **Identification / prediction**, **Eigenvalues / stability**, and **Closed-loop LQR** experiments collect seeded training and held-out trajectories from the actual MuJoCo worker, then run source DMDc, nonlinear-feature, physics-structured, and LQR routines in the compute worker. The UI reports matrix rank and identifiability, matrices, eigenvalues, conditioning, fit/held-out errors, and fit time. Recursive forecasts start from a held-out state and consume the same recorded actions without later ground-truth correction. Learned gains can be selected in stabilized mode and are applied to MuJoCo with ±3 actuator clipping.

Three modes are available. **Stabilized** uses the paper's reference LQR setup: central-difference linearization of the MuJoCo plant at the upright equilibrium (`epsilon=1e-5`), `Q=diag(1,100,1,10)`, `R=0.1`, and action clipping to the original ±3 bounds. It runs continuously until paused or reset. Learned-controller selections use the learned equilibrium and source LQR gain against MuJoCo observations. **Free** disables only the Gymnasium angle/time episode termination; nonfinite states still stop the run and the source model constraints remain in force. **Research** preserves the original ±0.2 rad termination and 1,000 control-step truncation, with external disturbances disabled.

Momentary disturbances apply external generalized cart force for one control interval, separate from the actuator command. Playback speeds change pacing only; physics dt is fixed. The graph keeps a bounded rolling time window (30 seconds by default). Metrics use simulated time. The Fit action runs identification and estimates feedback gains from browser-collected data.

Published noise, sample-efficiency, physical-disturbance, five-step refinement, and structural-mismatch summaries display saved results. Their optional browser demonstrations fit new models from browser-collected data. The paper and notebooks contain full protocols and limitations.

The laboratory navigation sits above an experiment-specific workspace. Parameters and actions stay in the narrow sidebar; the selected experiment's live outputs use the flexible main column, and matching published findings follow at full width. The live MuJoCo workspace appears only for feedback control. The remaining published figures and tables are grouped in the expandable results archive.

## Development and verification

From this directory:

```sh
npm ci
npx playwright install chromium  # once per local machine
npm run dev
npm test
npm run build
```

`npm test` runs Node tests plus Playwright against a production Vite preview. Browser checks cover plots, published artifacts, mobile overflow, resources, lifecycle controls, one stored native reset/transition parity fixture, termination, and episode duration. The LQR validation holds the seed 0 plant for 60 simulated seconds with maximum pole angle below 0.2 rad. One-step pulses from 10–500 N returned to the defined settling tolerance; 1,000 N and 5,000 N pulses crossed the task threshold and did not recover within the 320 simulated seconds observed. Those exploratory LQR runs continued without task termination. These are deterministic browser-model checks; randomized multi-step parity against a locally running native Gymnasium package remains outstanding.

## GitHub Pages

`.github/workflows/pages.yml` builds and tests on `main` and publishes `web/dist` through GitHub Pages. Vite derives the repository base path from `GITHUB_REPOSITORY`. The worker and WebAssembly assets are emitted by Vite; the model XML, paper PDF, notebook, published metrics, coverage data, and figures are served from `public/assets/`.

## Known limitations

- Browser reset uses a fixed checked seed 0 state; arbitrary seeded resets are not exposed.
- Native parity has one stored browser transition target. Longer, randomized native Gymnasium comparisons remain outstanding.
- Published result details are summarized at a high level; consult the paper for exact sample counts, intervals, and protocol definitions.
- Structural mismatch coverage is a pilot diagnostic. Its pointwise Wilson lower bound is not a simultaneous guarantee.
