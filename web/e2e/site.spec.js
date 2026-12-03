import { test, expect } from "@playwright/test";

test("production page assets, accessible results, and responsive layout", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Physics-Informed DMDc for Robotic Systems",
  );
  await expect(
    page.getByRole("link", { name: "Read the paper (PDF)" }),
  ).toHaveAttribute("href", /dmdc_final_paper\.pdf$/);
  await expect(
    page.getByRole("link", { name: "Reproduction notebook" }),
  ).toHaveAttribute("href", /final_reproduction\.ipynb$/);
  for (const name of ["Read the paper (PDF)", "Reproduction notebook"]) {
    const href = await page.getByRole("link", { name }).getAttribute("href");
    expect(
      (await page.request.get(new URL(href, page.url()).toString())).ok(),
    ).toBe(true);
  }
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
  await expect(page.locator(".simulation-workspace")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("all seven experiment views keep outputs in the main column and remain responsive", async ({ page }, testInfo) => {
  test.setTimeout(180_000);
  const views = [
    ["dmd", "DMD / DMDc"],
    ["prediction", "Identification / prediction"],
    ["eigen", "Eigenvalues / stability"],
    ["control", "Closed-loop LQR"],
    ["noise", "Noise / sample efficiency"],
    ["disturbance", "Disturbances / refinement"],
    ["mismatch", "Structural mismatch"],
  ];
  for (const [id, title] of views) {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.goto(`./#experiment-${id}`);
    await expect(page.locator(".lab-heading h2")).toHaveText(title);
    await expect(page.locator(`#experiment-${id}`)).toHaveAttribute("aria-current", "page");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1440);
    expect(await page.locator(".experiment-controls").evaluate((node) => node.contains(document.querySelector(".dmdc-output")))).toBe(false);
    if (id !== "control") await expect(page.locator(".simulation-workspace")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath(`${id}-desktop.png`), fullPage: true });

    if (id === "dmd") {
      await page.getByRole("button", { name: "Run 2D DMD / DMDc reproduction" }).click();
      await expect(page.getByText(/2D experiment computed/)).toBeVisible({ timeout: 30_000 });
    } else if (id === "prediction" || id === "eigen" || id === "control") {
      const buttonName = id === "prediction" ? "Collect data and compare predictions" : id === "eigen" ? "Fit models and analyze stability" : "Fit models and design controllers";
      await page.getByRole("button", { name: buttonName }).click();
      await expect(page.locator(".output-status")).toBeVisible();
      await page.screenshot({ path: testInfo.outputPath(`${id}-loading.png`), fullPage: true });
      await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 90_000 });
      if (id === "prediction") await expect(page.locator(".prediction-frames")).toBeVisible();
      if (id === "eigen") await expect(page.getByRole("img", { name: /eigenvalues and unit circle/ })).toBeVisible();
      if (id === "control") await expect(page.locator(".simulation-workspace")).toBeVisible();
    }
    await page.screenshot({ path: testInfo.outputPath(`${id}-results-desktop.png`), fullPage: true });
    await page.setViewportSize({ width: 390, height: 844 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await page.screenshot({ path: testInfo.outputPath(`${id}-mobile.png`), fullPage: true });
  }
});

test("simulation can pause during initialization, reset, and shows a unit-specific plot", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./#experiment-control");
  const toggle = page.getByTestId("simulation-toggle");
  await toggle.click();
  await toggle.click();
  await expect(page.getByTestId("simulation-status")).toContainText("Paused");
  await page.getByTestId("simulation-reset").click();
  await expect(page.getByTestId("simulation-status")).toContainText(
    "Reset · ready",
  );
  await expect(
    page.getByRole("img", {
      name: /Pole angle \(rad\) over Simulation time \(s\)/,
    }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("original 2D DMD and DMDc reproduce the closed-loop spectrum and excitation rank", async ({ page }) => {
  test.setTimeout(180_000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await page.getByRole("button", { name: "Run 2D DMD / DMDc reproduction" }).click();
  await expect(page.getByText(/2D experiment computed/)).toBeVisible({ timeout: 150_000 });
  await expect(page.getByText(/ordinary DMD identifies the closed-loop eigenvalues 0.5 and 0.1/i)).toBeVisible();
  await expect(page.getByText(/augmented numerical rank 2\/3/)).toBeVisible();
  await expect(page.getByText(/Independent excitation: rank 3\/3/)).toBeVisible();
  await expect(page.getByRole("img", { name: /eigenvalues and unit circle/ })).toBeVisible();
  expect(errors).toEqual([]);
});

test("live DMDc collects MuJoCo data, fits matrices, predicts recursively, and exposes its LQR", async ({ page }) => {
  test.setTimeout(180_000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await page.getByRole("button", { name: "Identification / prediction" }).click();
  await page.getByRole("button", { name: "Collect data and compare predictions" }).click();
  await expect(page.getByText(/Fit completed/)).toBeVisible({ timeout: 150_000 });
  await expect(page.getByRole("heading", { name: "Live model identification and prediction" })).toBeVisible();
  await expect(page.getByRole("img", { name: /actual and DMDc prediction/ }).first()).toBeVisible();
  await page.getByRole("button", { name: "Closed-loop LQR" }).click();
  await expect(page.getByRole("heading", { name: "Learned-model feedback control" })).toBeVisible();
  await page.getByText("Model matrices, coefficients, and fit diagnostics").click();
  await expect(page.getByText(/DMDc LQR gain K/)).toBeVisible();
  const learned = page.getByRole("option", { name: "DMDc-derived LQR" });
  await expect(learned).toBeEnabled();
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
