import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
test("published metric export is labeled and has required research rows", async () => {
  const d = JSON.parse(
    await readFile(
      new URL("../public/assets/published_metrics.json", import.meta.url),
    ),
  );
  assert.match(d.status, /published precomputed/);
  assert.ok(
    d.rows.some(
      (x) => x.environment === "Pendulum-v1" && x.model === "Original DMDc",
    ),
  );
  assert.ok(d.rows.some((x) => x.environment === "InvertedPendulum-v5"));
});
test("experiment data and figures are present for each catalog entry", async () => {
  const { experiments } = await import("./researchData.js");
  for (const item of experiments) {
    const p = new URL(`../public/assets/${item.figure}`, import.meta.url);
    const b = await readFile(p);
    assert.ok(b.byteLength > 1000, item.figure);
  }
});
test("drag pilot exports contain empirical and uncertainty columns", async () => {
  const d = JSON.parse(
    await readFile(
      new URL(
        "../public/assets/coverage_0_0.5_refit_Corrected_physics_validation.json",
        import.meta.url,
      ),
    ),
  );
  assert.equal(d.status, "published pilot");
  assert.ok(
    d.rows.every(
      (x) => "prefix_coverage" in x && "pointwise_wilson_lower" in x,
    ),
  );
});
test("published export distinguishes precomputed output from new browser results", async () => {
  const d = JSON.parse(
    await readFile(
      new URL("../public/assets/published_metrics.json", import.meta.url),
    ),
  );
  assert.match(d.status, /published precomputed/);
  assert.ok(d.source.includes("clean_prediction_metrics.json"));
});
test("native feasibility fixture contains source comparison targets", async () => {
  const d = JSON.parse(
    await readFile(
      new URL("../test-fixtures/feasibility_reference.json", import.meta.url),
    ),
  );
  assert.equal(d.seed, 20261201);
  assert.equal(d.dmdc.A.length, 2);
  assert.ok(d.lqr.stable);
  assert.equal(d.pendulum.expected.length, 2);
});

test("Pages bundle only contains the curated live-demo and published-viewer assets", async () => {
  const { readdir } = await import("node:fs/promises");
  const names = (
    await readdir(new URL("../public/assets/", import.meta.url))
  ).sort();
  assert.equal(names.length, 22);
  assert.ok(names.includes("cartpole_lqr.png"));
  assert.ok(names.includes("paper_eigenvalues.png"));
  assert.ok(names.includes("dmdc_final_paper.pdf"));
  assert.ok(names.includes("final_reproduction.ipynb"));
  assert.ok(names.includes("mismatch_prediction.png"));
  assert.ok(names.includes("research_reproduction.ipynb"));
  assert.ok(names.includes("model_suitability.png"));
  assert.ok(names.includes("drag_factorial_v1.json"));
  assert.ok(
    !names.some(
      (name) =>
        name.startsWith("coverage_") &&
        !name.includes("0_0.5_refit_Corrected_physics_validation"),
    ),
  );
});
