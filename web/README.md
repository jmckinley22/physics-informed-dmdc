# Physics-Informed DMDc research site

This Vite and React site presents the paper *Physics-Informed DMDc for Robotic Systems*, published experiment figures, and one browser simulation. Authors: Jackson McKinley and Grant Lawley, Johns Hopkins University. GitHub Pages is the deployment target; the site needs no backend, database, authentication, custom domain, or paid hosting.

## What runs in the browser

The interactive laboratory executes the original Gymnasium `InvertedPendulum-v5` MuJoCo XML using pinned `@mujoco/mujoco` 3.17.0 WebAssembly. Physics remains RK4 at 0.02 s with two substeps per 0.04 s control interval, qpos followed by qvel state order, and original actuator bounds. The UI calls the bounded `ctrl` value an actuator command because the XML motor uses gear 100. Reset restores the checked seed 0 state.

Three modes are available. **Stabilized** uses the paper's reference LQR setup: central-difference linearization of the MuJoCo plant at the upright equilibrium (`epsilon=1e-5`), `Q=diag(1,100,1,10)`, `R=0.1`, and action clipping to the original ±3 bounds. It runs continuously until paused or reset. **Free** disables only the Gymnasium angle/time episode termination; nonfinite states still stop the run and the source model constraints remain in force. **Research** preserves the original ±0.2 rad termination and 1,000 control-step truncation, with external disturbances disabled.

Momentary disturbances apply external generalized cart force for one control interval, separate from the actuator command. Playback speeds change pacing only; physics dt is fixed. The graph keeps a bounded rolling time window (30 seconds by default). Metrics use simulated time. It does not perform live DMDc identification or learned-model prediction/control.

Published prediction, controller, noise, disturbance, and structural mismatch plots are precomputed research outputs. The paper and notebooks contain full protocols and limitations. The browser simulation is not the source of those figures.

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
