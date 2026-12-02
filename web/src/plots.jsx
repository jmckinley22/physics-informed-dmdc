import React from "react";
import { finitePoints, extent } from "./lib/plotUtils";

export function LinePlot({
  values = [],
  xValues,
  yLabel = "state",
  xLabel = "step",
  width = 640,
  height = 245,
  color = "#357462",
}) {
  const data = finitePoints(values, xValues);
  if (!data.length)
    return (
      <p className="plot-empty" role="status">
        No finite data available.
      </p>
    );
  const [xmin, xmax] = extent(data.map((p) => p.x)),
    [ymin, ymax] = extent(data.map((p) => p.y));
  const pad = { l: 58, r: 14, t: 14, b: 38 },
    pw = width - pad.l - pad.r,
    ph = height - pad.t - pad.b;
  const X = (x) =>
      pad.l + (xmax === xmin ? 0.5 : (x - xmin) / (xmax - xmin)) * pw,
    Y = (y) => height - pad.b - ((y - ymin) / (ymax - ymin)) * ph;
  const tick = (a, b, q) => a + (b - a) * q,
    format = (n) => Number(n.toPrecision(3)).toString();
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`${yLabel} over ${xLabel}`}
      className="line-plot"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((q) => (
        <g key={`y${q}`}>
          <line
            x1={pad.l}
            x2={width - pad.r}
            y1={pad.t + q * ph}
            y2={pad.t + q * ph}
          />
          <text x={pad.l - 8} y={pad.t + q * ph + 4} textAnchor="end">
            {format(tick(ymax, ymin, q))}
          </text>
        </g>
      ))}
      {[0, 0.5, 1].map((q) => (
        <text
          key={`x${q}`}
          x={pad.l + q * pw}
          y={height - 18}
          textAnchor="middle"
        >
          {format(tick(xmin, xmax, q))}
        </text>
      ))}
      {data.length > 1 && (
        <polyline
          fill="none"
          stroke={color}
          strokeWidth="2"
          points={data.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")}
        />
      )}
      <text x={width / 2} y={height - 3} textAnchor="middle">
        {xLabel}
      </text>
      <text
        transform={`translate(13 ${height / 2}) rotate(-90)`}
        textAnchor="middle"
      >
        {yLabel}
      </text>
    </svg>
  );
}

export function HorizontalBars({
  items,
  valueKey,
  labelKey,
  format = (x) =>
    Number.isFinite(Number(x)) ? Number(x).toPrecision(3) : "Unavailable",
}) {
  const vals = items.map((x) => Number(x[valueKey])).filter(Number.isFinite),
    max = Math.max(...vals, 1e-12);
  return (
    <div className="hbars">
      {items.map((x) => {
        const v = Number(x[valueKey]),
          ok = Number.isFinite(v);
        return (
          <div className="hbar" key={x[labelKey]}>
            <span>{x[labelKey]}</span>
            <div>
              <i style={{ width: ok ? `${(100 * v) / max}%` : "0%" }} />
            </div>
            <b>{ok ? format(v) : "Unavailable"}</b>
          </div>
        );
      })}
    </div>
  );
}
