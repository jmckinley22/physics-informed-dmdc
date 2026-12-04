import { test, expect } from "@playwright/test";

test("production page assets, accessible results, and responsive layout", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const workers = [];
  page.on("worker", (worker) => {
    if (worker.url().includes("compute.worker")) workers.push(worker.url());
  });
  await page.goto("./");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "From Data to Dynamics: Predictive Modeling and Optimal Control of Simulated Systems via DMDc",
  );
  await expect(
    page.getByRole("link", { name: "Read the paper (PDF)" }),
  ).toHaveAttribute("href", /dmdc_final_paper\.pdf$/);
  await expect(
    page.getByRole("link", { name: "Reproduction notebook" }),
  ).toHaveAttribute("href", /research_reproduction\.ipynb$/);
  for (const name of ["Read the paper (PDF)", "Reproduction notebook"]) {
    const href = await page.getByRole("link", { name }).getAttribute("href");
    expect(
      (await page.request.get(new URL(href, page.url()).toString())).ok(),
    ).toBe(true);
  }
  const principal = page.getByRole("navigation", { name: "Principal sections" });
  await expect(principal.getByRole("link")).toHaveCount(6);
  await expect(page.locator(".overview-frames .prediction-frame")).toHaveCount(2);
  await expect(page.locator(".suitability-map")).toHaveCount(0);
  await page.getByRole("link", { name: "Open synchronized Pendulum demonstration" }).click();
  const savedReplay = page.getByRole("region", { name: "Saved representative research trajectory" });
  await expect(savedReplay.locator(".prediction-frame")).toHaveCount(5);
  await expect(savedReplay.getByText(/2,500 fitted transitions/)).toBeVisible();
  const firstFrame = savedReplay.getByRole("img", { name: /Ground truth/ });
  const initialFrame = await firstFrame.getAttribute("aria-label");
  await savedReplay.getByRole("button", { name: "Play", exact: true }).click();
  await expect(firstFrame).not.toHaveAttribute("aria-label", initialFrame);
  await savedReplay.getByRole("button", { name: "Pause", exact: true }).click();
  await savedReplay.getByRole("button", { name: "Restart", exact: true }).click();
  await expect(savedReplay.getByLabel("Mismatch forecast step")).toHaveValue("0");
  await expect(page.locator(".suitability-map button")).toHaveCount(25);
  await expect(page.getByRole("heading", { name: "Drag 2 · 100 transitions" })).toBeVisible();
  await expect(page.getByText("31 → 42 steps")).toBeVisible();
  await expect(page.getByText("11 → 12 steps")).toBeVisible();
  await expect(page.getByText("50 → 50 steps")).toBeVisible();
  await page.locator(".suitability-map").getByRole("button", { name: /Drag 2, 2,500 transitions/ }).click();
  await expect(page.getByRole("heading", { name: "Drag 2 · 2,500 transitions" })).toBeVisible();
  await expect(page.getByRole("combobox", { name: "Training budget", exact: true })).toHaveValue("2500");
  await expect(page.getByRole("combobox", { name: "Quadratic drag", exact: true })).toHaveValue("2");
  await expect(page.getByText("-29.7 steps", { exact: true })).toBeVisible();
  await expect(page.getByText(/95% pointwise interval \[-30.7, -28.8\]/)).toBeVisible();
  await expect(savedReplay.locator(".prediction-frame")).toHaveCount(5);
  await expect(page.getByRole("region", { name: "Newly computed browser trajectory" })).toHaveCount(0);
  expect(workers).toEqual([]);
  await page.getByRole("button", { name: "Penalized normalized rollout error" }).click();
  await expect(page.getByText("-1.41", { exact: true }).last()).toBeVisible();
  await expect(page.getByText(/95% pointwise interval \[-1.47, -1.35\]/)).toBeVisible();
  const figure = page.getByRole("link", { name: "Download Figure 5" });
  await expect(figure).toHaveAttribute("download", "");
  expect((await page.request.get(new URL(await figure.getAttribute("href"), page.url()).toString())).ok()).toBe(true);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await principal.getByRole("link", { name: "Further Exploration" }).click();
  await page.getByText("Browse all published results").click();
  const image = page.locator(".selected-result img");
  await image.scrollIntoViewIfNeeded();
  await expect(image).toBeVisible();
  await expect
    .poll(() => image.evaluate((x) => x.complete && x.naturalWidth > 0))
    .toBe(true);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  expect(errors).toEqual([]);
});

test("paper and supplementary demonstrations execute and remain responsive", async ({ page }, testInfo) => {
  test.setTimeout(600_000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("./#experiment-dmd");
  const views = [
    ["prediction", "Live prediction comparison"],
    ["control", "Live feedback comparison"],
    ["dmd", "Physical DMD versus DMDc"],
    ["eigen", "Stability"],
    ["noise", "Noise and data"],
    ["disturbance", "Disturbances"],
  ];
  for (const [id, title] of views) {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.goto(`./#experiment-${id}`);
    if (id === "dmd") await page.getByText("Additional physical DMD versus DMDc demonstration", { exact: true }).click();
    await expect(page.getByRole("navigation", { name: "Principal sections" }).getByRole("link")).toHaveCount(6);
    await expect(page.locator(".lab-heading h2")).toHaveText(title);
    await expect(page.locator(`a[href="#experiment-${id}"]`)).toHaveAttribute("aria-current", "page");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1440);
    expect(await page.locator(".experiment-controls").evaluate((node) => node.contains(document.querySelector(".dmdc-output")))).toBe(false);
    if (id === "control" && await page.locator(" .controller-copies .prediction-frame").count())
      await expect(page.locator(" .controller-copies .prediction-frame")).toHaveCount(4);
    else await expect(page.locator(".lab-layout")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath(`${id}-desktop.png`), fullPage: true });

    await page.locator(".settings-panel").evaluate((node) => { node.open = true; });
    await page.getByLabel("Training transitions").fill("150");
    await page.locator(".settings-panel").evaluate((node) => { node.open = false; });
    if (id === "dmd") {
      await page.getByRole("button", { name: "Run physical comparison" }).click();
      await page.screenshot({ path: testInfo.outputPath(`${id}-loading.png`), fullPage: true });
      await expect(page.getByText(/Physical DMD and DMDc comparison computed/)).toBeVisible({ timeout: 90_000 });
    } else {
      const buttonName = id === "prediction" ? "Run model comparison" : id === "eigen" ? "Analyze stability" : id === "control" ? "Fit models and design controllers" : id === "noise" ? "Fit and evaluate models" : "Run disturbance experiment";
      await page.getByRole("button", { name: buttonName }).click();
      await expect(page.locator(".output-status")).toBeVisible();
      await page.screenshot({ path: testInfo.outputPath(`${id}-loading.png`), fullPage: true });
      await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 150_000 });
      if (id === "prediction") await expect(page.locator(".prediction-frames")).toBeVisible();
      if (id === "eigen") await expect(page.getByRole("img", { name: /eigenvalues and unit circle/ })).toBeVisible();
      if (id === "control") await expect(page.locator(" .controller-copies .prediction-frame")).toHaveCount(4);
    }
    await page.screenshot({ path: testInfo.outputPath(`${id}-results-desktop.png`), fullPage: true });
    await page.setViewportSize({ width: 390, height: 844 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await page.screenshot({ path: testInfo.outputPath(`${id}-mobile.png`), fullPage: true });
  }
  expect(errors).toEqual([]);
});

test("feedback workspace offers matched simulation playback and disturbance controls", async ({ page }) => {
  test.setTimeout(150_000);
  await page.goto("./#experiment-control");
  await page.getByRole("button", { name: "Fit models and design controllers" }).click();
  await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 120_000 });
  await page.getByRole("button", { name: "Start all" }).click();
  await expect(page.getByRole("button", { name: "Pause all" })).toBeVisible();
  await expect(page.getByText(/Running · each running plant/)).toBeVisible();
  await page.getByRole("button", { name: "Disturb all right" }).click();
  await expect(page.getByText("Awaiting pulse")).toHaveCount(0);
  await page.getByRole("button", { name: "Pause all" }).click();
  await expect(page.getByText(/Paused · each running plant/)).toBeVisible();
  await page.getByRole("button", { name: "Reset all" }).click();
  await expect(page.getByText("Awaiting pulse")).toHaveCount(4);
  await expect(page.getByRole("img", { name: /trajectory comparison/ })).toBeVisible();
});

test("original 2D DMD and DMDc reproduce the closed-loop spectrum and excitation rank", async ({ page }) => {
  test.setTimeout(180_000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await page.getByRole("link", { name: "DMD & DMDc", exact: true }).click();
  await expect(page.getByText(/ordinary DMD identifies the closed-loop spectrum 0.5 and 0.1/i)).toBeVisible();
  await expect(page.getByText(/1.40 × 10⁻¹⁵/)).toBeVisible();
  const plot = page.locator(".spectrum-study").getByRole("img", { name: /eigenvalues and unit circle/ });
  await expect(plot).toBeVisible();
  expect(Number(await plot.locator("circle[stroke-dasharray]").getAttribute("r"))).toBeLessThan(140);
  await page.getByRole("button", { name: "Known-B DMDc" }).click();
  await expect(plot.locator("title").last()).toContainText("Known-B DMDc");
  await page.getByRole("button", { name: "Run browser two-state example" }).click();
  await expect(page.getByText(/2D experiment computed/)).toBeVisible({ timeout: 150_000 });
  await expect(page.getByText(/augmented numerical rank 2\/3/)).toBeVisible();
  await expect(page.getByText(/Independent excitation: rank 3\/3/)).toBeVisible();
  expect(errors).toEqual([]);
});

test("live DMDc collects MuJoCo data, fits matrices, predicts recursively, and exposes its LQR", async ({ page }) => {
  test.setTimeout(180_000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await page.getByRole("link", { name: "Predict Motion", exact: true }).click();
  await page.locator(".settings-panel").evaluate(node => { node.open = true; });
  await page.getByLabel("Training transitions").fill("150");
  await page.getByLabel("Forecast horizon").selectOption("5");
  await page.locator(".settings-panel").evaluate(node => { node.open = false; });
  await page.getByRole("button", { name: "Run model comparison" }).click();
  await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 150_000 });
  await expect(page.getByRole("heading", { name: "Live model identification and prediction" })).toBeVisible();
  await expect(page.getByRole("img", { name: /trajectory comparison/ }).first()).toBeVisible();
  await expect(page.getByText("Dashed horizontal lines mark the ±0.2 rad task angle boundary.")).toBeVisible();
  await page.getByRole("button", { name: "Broad Pendulum motion" }).click();
  await expect(page.getByRole("heading", { name: "Broad Pendulum motion" })).toBeVisible();
  await expect(page.getByText("9.20e-8", { exact: true })).toBeVisible();
  await expect(page.getByRole("img", { name: /Paper Figure 2/ })).toBeVisible();
  await page.getByRole("link", { name: "Optimal Control", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Optimal Control", exact: true })).toBeVisible();
  await page.locator(".settings-panel").evaluate(node => { node.open = true; });
  await page.getByLabel("Training transitions").fill("150");
  await page.locator(".settings-panel").evaluate(node => { node.open = false; });
  await page.getByRole("button", { name: "Fit models and design controllers" }).click();
  await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 150_000 });
  await page.getByText("Model matrices, coefficients, and fit diagnostics").click();
  await expect(page.getByText(/DMDc LQR gain K/)).toBeVisible();
  await expect(page.locator(" .controller-copies .prediction-frame")).toHaveCount(4);
  await page.getByRole("button", { name: "Start all" }).click();
  await expect(page.locator(".multi-controller-workspace").getByRole("table")).toBeVisible();
  expect(errors).toEqual([]);
});

test("browser MuJoCo matches the checked Gymnasium reset and transition fixture", async ({
  page,
}) => {
  await page.goto("./");
  const reference = {
    reset: [
      0.0027392337464290863, -0.004604265724722594, -0.009180529521276107,
      -0.009669447289429419,
    ],
    step: [
      0.007367022835798408, -0.016571770492006272, 0.2399056544784307,
      -0.5830112690199025,
    ],
  };
  const result = await page.evaluate(async ({ reset }) => {
    const info = await window.__mujocoTest.simulate("init");
    const initial = await window.__mujocoTest.simulate("set-state", {
      state: reset,
    });
    const transition = await window.__mujocoTest.simulate("step", {
      action: 0.75,
    });
    return { info, initial, transition };
  }, reference);
  expect(result.info.integrator).toBe("RK4");
  expect(result.info.timestep).toBe(0.02);
  expect(result.info.frame_skip).toBe(2);
  expect(result.info.control_dt).toBe(0.04);
  expect(result.info.action_range).toEqual([-3, 3]);
  result.initial.state.forEach((x, i) =>
    expect(x).toBeCloseTo(reference.reset[i], 13),
  );
  result.transition.state.forEach((x, i) =>
    expect(x).toBeCloseTo(reference.step[i], 10),
  );
  await page.evaluate(() =>
    window.__mujocoTest.simulate("set-state", { state: [0, 0.199, 0, 5] }),
  );
  const boundary = await page.evaluate(() =>
    window.__mujocoTest.simulate("step", { action: 99 }),
  );
  expect(boundary.action).toBe(3);
  expect(boundary.terminated).toBe(true);
});

test("browser DMDc reproduces the native source SVD model coefficients", async ({ page }) => {
  await page.goto("./");
  const fit = await page.evaluate(async () => {
    const A = [[1, .1], [-.2, .9]], B = [[.3], [.4]];
    const X = [[1,0,1,2,-1,.4],[0,1,1,-1,2,.3]];
    const U = [[0,1,-1,2,.5,-.7]];
    const Xn = A.map((row,i) => X[0].map((_,j) => row.reduce((sum,value,k)=>sum+value*X[k][j],0)+B[i][0]*U[0][j]));
    return window.__computeTest("dmdc", { X, Xn, U });
  });
  expect(fit.numerical_rank).toBe(3);
  fit.A.forEach((row,i)=>row.forEach((value,j)=>expect(value).toBeCloseTo([[1,.1],[-.2,.9]][i][j],10)));
  fit.B.forEach((row,i)=>expect(row[0]).toBeCloseTo([.3,.4][i],10));
  expect(fit.rmse).toBeLessThan(1e-10);
  expect(fit.condition_number).toBeGreaterThan(1);
});

test("Pendulum-v1 worker matches the Gymnasium semi-implicit transition and limits", async ({ page }) => {
  await page.goto("./");
  const step = await page.evaluate(async () => {
    const worker = window.__mujocoTest;
    const info = await worker.simulate("init", { drag: 0 }, "Pendulum-v1");
    await worker.simulate("set-state", { state: [.2, .5] }, "Pendulum-v1");
    const normal = await worker.simulate("step", { mode: "free", action: .25 }, "Pendulum-v1");
    await worker.simulate("set-state", { state: [.2, 7.99] }, "Pendulum-v1");
    const clipped = await worker.simulate("step", { mode: "free", action: 20 }, "Pendulum-v1");
    return { info, normal, clipped };
  });
  expect(step.info.integrator).toBe("semi-implicit Euler");
  expect(step.info.control_dt).toBe(.05);
  expect(step.info.action_range).toEqual([-2, 2]);
  expect(step.normal.action).toBe(.25);
  expect(step.normal.state[0]).toBeCloseTo(.2343251, 6);
  expect(step.normal.state[1]).toBeCloseTo(.6865019, 6);
  expect(step.clipped.action).toBe(2);
  expect(Math.abs(step.clipped.state[1])).toBeLessThanOrEqual(8);
});

test("live five-step refinement calls the source optimizer in the physical workflow", async ({ page }) => {
  test.setTimeout(180_000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./#experiment-disturbance");
  await page.locator(".settings-panel").evaluate(node => { node.open = true; });
  await page.getByLabel("Physics environment").selectOption("Pendulum-v1");
  await page.getByLabel("Disturbance protocol").selectOption("refinement");
  await page.getByRole("button", { name: "Run disturbance experiment" }).click();
  await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 120_000 });
  await expect(page.getByText(/Source objective fit/i)).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/MultiStepPhysicsInformed.fit_records/i)).toBeVisible();
  expect(errors).toEqual([]);
});

test("reference LQR holds nominal state for 60 simulated seconds and reports disturbance outcomes", async ({
  page,
}) => {
  await page.goto("./");
  const outcomes = await page.evaluate(async () => {
    const worker = window.__mujocoTest;
    const info = await worker.simulate("init");
    const nominal = [];
    for (let i = 0; i < 15; i++)
      nominal.push(
        await worker.simulate("advance", {
          count: 100,
          mode: "stabilized",
          controller: "reference",
        }),
      );
    const nominalMaxAngle = Math.max(
      ...nominal.flatMap((batch) =>
        batch.samples.map((sample) => Math.abs(sample.state[1])),
      ),
    );
    const nominalFinal = nominal.at(-1);
    const disturbances = [];
    for (const magnitude of [10, 25, 50, 100, 250, 500, 1000, 5000]) {
      await worker.simulate("reset");
      for (let i = 0; i < 3; i++)
        await worker.simulate("advance", {
          count: 100,
          mode: "stabilized",
          controller: "reference",
        });
      const pulse = await worker.simulate("advance", {
        count: 1,
        mode: "stabilized",
        controller: "reference",
        disturbance: magnitude,
      });
      const settled = (sample) =>
        Math.abs(sample.state[0]) < 0.05 &&
        Math.abs(sample.state[1]) < 0.01 &&
        Math.abs(sample.state[2]) < 0.1 &&
        Math.abs(sample.state[3]) < 0.1;
      let recoverySeconds = pulse.samples.some(settled) ? 0 : null;
      let recovered = recoverySeconds !== null;
      let crossed = pulse.samples.some((sample) => sample.thresholdCrossed);
      let failed = pulse.terminated || pulse.truncated;
      let maxAngle = Math.max(
        ...pulse.samples.map((sample) => Math.abs(sample.state[1])),
      );
      for (let i = 0; i < 80 && !recovered && !failed; i++) {
        const batch = await worker.simulate("advance", {
          count: 100,
          mode: "stabilized",
          controller: "reference",
        });
        const settledIndex = batch.samples.findIndex(settled);
        if (settledIndex >= 0 && recoverySeconds === null) {
          recoverySeconds =
            batch.samples[settledIndex].steps * 0.04 - pulse.steps * 0.04;
          recovered = true;
        }
        crossed ||= batch.samples.some((sample) => sample.thresholdCrossed);
        failed = batch.terminated || batch.truncated;
        maxAngle = Math.max(
          maxAngle,
          ...batch.samples.map((sample) => Math.abs(sample.state[1])),
        );
      }
      disturbances.push({
        magnitude,
        recovered,
        recoverySeconds,
        crossed,
        failed,
        maxAngle,
        evaluatedSecondsAfterPulse: 320,
      });
    }
    return {
      gain: info.gain,
      finalStep: nominalFinal.steps,
      nominalMaxAngle,
      nominalTerminated: nominalFinal.terminated,
      disturbances,
    };
  });
  expect(outcomes.gain).toHaveLength(4);
  expect(outcomes.finalStep).toBe(1500);
  expect(outcomes.nominalTerminated).toBe(false);
  expect(outcomes.nominalMaxAngle).toBeLessThan(0.2);
  for (const outcome of outcomes.disturbances.filter(
    (item) => item.magnitude <= 500,
  ))
    expect(outcome.recovered).toBe(true);
  for (const outcome of outcomes.disturbances.filter(
    (item) => item.magnitude >= 1000,
  )) {
    expect(outcome.crossed).toBe(true);
    expect(outcome.recovered).toBe(false);
  }
  console.log(
    "LQR validation:",
    JSON.stringify({
      gain: outcomes.gain,
      nominalSeconds: outcomes.finalStep * 0.04,
      nominalMaxAngle: outcomes.nominalMaxAngle,
      disturbances: outcomes.disturbances,
    }),
  );
});

test("free mode ignores the Gymnasium angle termination; research mode retains its 1,000-step cap", async ({
  page,
}) => {
  await page.goto("./");
  const result = await page.evaluate(async () => {
    const worker = window.__mujocoTest;
    const info = await worker.simulate("init");
    await worker.simulate("set-state", { state: [0, 0.199, 0, 5] });
    const free = await worker.simulate("step", { mode: "free", action: 0 });
    let state = [0, 0, 0, 0];
    await worker.simulate("set-state", { state });
    let research;
    for (let i = 0; i < 1000; i++) {
      const command = Math.max(
        -3,
        Math.min(
          3,
          -info.gain.reduce((sum, gain, j) => sum + gain * state[j], 0),
        ),
      );
      research = await worker.simulate("step", {
        mode: "research",
        action: command,
      });
      state = research.state;
      if (research.terminated || research.truncated) break;
    }
    return { free, research };
  });
  expect(result.free.terminated).toBe(false);
  expect(result.free.thresholdCrossed).toBe(true);
  expect(result.research.steps).toBe(1000);
  expect(result.research.truncated).toBe(true);
});

test("mode, controller, playback speed, and momentary disturbance controls are accessible", async ({
  page,
}) => {
  await page.goto("./#experiment-control");
  await page.getByText("Individual plant controls", { exact: true }).click();
  await expect(
    page.getByRole("combobox", { name: "Simulation mode" }),
  ).toHaveValue("stabilized");
  await expect(page.getByRole("combobox", { name: "Controller" })).toHaveValue(
    "reference",
  );
  await page
    .getByRole("combobox", { name: "Simulation speed" })
    .selectOption("2");
  await expect(
    page.getByRole("combobox", { name: "Simulation speed" }),
  ).toHaveValue("2");
  await page
    .getByRole("combobox", { name: "Simulation mode" })
    .selectOption("free");
  await page.getByRole("button", { name: "Pulse right" }).click();
  await expect(page.getByTestId("simulation-status")).toContainText(
    "pulse queued: +25 N",
  );
  await page
    .getByRole("combobox", { name: "Simulation mode" })
    .selectOption("research");
  await expect(
    page.getByRole("button", { name: "Pulse right" }),
  ).toBeDisabled();
});

test("all omitted-drag forecast paths agree with native Python on shared data", async ({ page }) => {
  const { readFile } = await import("node:fs/promises");
  const fixture = JSON.parse(await readFile(new URL("../test-fixtures/drag_reference.json", import.meta.url), "utf8"));
  await page.goto("./");
  const result = await page.evaluate(async (input) => window.__computeTest("structural_mismatch", input), fixture.input);
  expect(result.fit_transitions).toBe(100);
  expect(result.forecast_horizon).toBe(12);
  for (const [model, native] of Object.entries(fixture.paths)) {
    const browser = result.trajectories[model === "Nonlinear features" ? "Expanded nonlinear" : model];
    expect(browser).toHaveLength(native.length);
    browser.forEach((state, i) => state.forEach((value, j) => expect(value).toBeCloseTo(native[i][j], 8)));
  }
});

test("a failed numerical runtime can be retried without reloading the page", async ({ page }) => {
  const runtime = "**/pyodide.mjs";
  await page.route(runtime, (route) => route.abort("failed"));
  await page.goto("./#experiment-mismatch");
  await page.getByRole("button", { name: "Run Live Demonstration" }).click();
  await expect(page.getByText(/Live demonstration failed.*Pyodide initialization failed/)).toBeVisible();
  await page.unroute(runtime);
  await page.getByRole("button", { name: "Run Live Demonstration" }).click();
  await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 60_000 });
});

test("live mismatch adopts grid parameters and discards a pending result for old settings", async ({ page }) => {
  await page.goto("./#experiment-mismatch");
  const run = page.getByRole("button", { name: "Run Live Demonstration" });
  const budget = page.getByRole("combobox", { name: "Training budget", exact: true });
  const live = page.locator(".live-study");
  await expect(budget).toHaveValue("100");
  await expect(live.locator(":scope > details")).not.toHaveAttribute("open", "");
  let releaseRuntime;
  const waiting = new Promise((resolve) => { releaseRuntime = resolve; });
  let markRequested;
  const runtimeRequested = new Promise((resolve) => { markRequested = resolve; });
  const saved = live.getByRole("region", { name: "Saved representative research trajectory" });
  const computed = live.getByRole("region", { name: "Newly computed browser trajectory" });
  await page.route("**/pyodide.mjs", async (route) => {
    markRequested();
    await waiting;
    await route.continue();
  });
  await run.click();
  await runtimeRequested;
  try {
    await expect(live.getByRole("status")).toContainText("Fitting four models");
    await expect(saved.locator(".prediction-frame")).toHaveCount(5);
    await budget.selectOption("250");
    await expect(page.getByRole("heading", { name: "Drag 2 · 250 transitions" })).toBeVisible();
    await expect(run).toBeEnabled();
    await expect(computed).toHaveCount(0);
    await expect(saved.locator(".prediction-frame")).toHaveCount(5);
    await run.click();
  } finally {
    releaseRuntime();
  }
  await expect(live.getByRole("status")).toContainText(/Fit completed · 250 transitions fitted/, { timeout: 120_000 });
  await expect(computed.locator(".prediction-frame")).toHaveCount(5);
  await expect(saved).toHaveCount(0);
  await live.getByRole("button", { name: "Play", exact: true }).click();
  await expect.poll(async () => Number(await live.getByLabel("Mismatch forecast step").inputValue())).toBeGreaterThan(0);
  await live.getByRole("button", { name: "Pause", exact: true }).click();
  await live.getByRole("button", { name: "Restart", exact: true }).click();
  await expect(live.getByLabel("Mismatch forecast step")).toHaveValue("0");
  await live.getByText("Advanced live settings", { exact: true }).click();
  await live.getByLabel("Freeze coefficients fitted at zero drag").check();
  await expect(computed).toHaveCount(0);
  await expect(saved.locator(".prediction-frame")).toHaveCount(5);
  await run.click();
  await expect(live.getByText(/Training drag 0 · evaluation drag 2/)).toBeVisible();
});
