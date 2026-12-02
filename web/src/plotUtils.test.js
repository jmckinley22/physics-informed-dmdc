import test from "node:test";
import assert from "node:assert/strict";
import { extent, finitePoints } from "./lib/plotUtils.js";

test("plot preparation drops nonfinite values and retains actual x coordinates", () => {
  assert.deepEqual(finitePoints([1, NaN, 3, Infinity], [0, 1, 2, 3]), [
    { x: 0, y: 1 },
    { x: 2, y: 3 },
  ]);
});
test("plot domains handle empty and constant data", () => {
  assert.equal(extent([]), null);
  assert.deepEqual(extent([2, 2]), [1.9, 2.1]);
});
test("nonfinite x values are excluded", () =>
  assert.deepEqual(finitePoints([1, 2], [0, Infinity]), [{ x: 0, y: 1 }]));
