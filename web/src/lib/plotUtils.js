export function finitePoints(values = [], xValues) {
  return values
    .map((value, index) => ({
      x: Number(xValues?.[index] ?? index),
      y: Number(value),
    }))
    .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
}
export function extent(values) {
  if (!values.length) return null;
  let min = Math.min(...values),
    max = Math.max(...values);
  if (min === max) {
    const pad = Math.max(Math.abs(min) * 0.05, 0.001);
    min -= pad;
    max += pad;
  }
  return [min, max];
}
