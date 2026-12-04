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

export function ComparisonPlot({ actual = [], predicted = [], label = "state" }) {
  const all = [...actual, ...predicted].filter(Number.isFinite);
  if (!all.length) return <p className="plot-empty">No finite trajectory data.</p>;
  const lo = Math.min(...all), hi = Math.max(...all), span = hi - lo || 1;
  const point = (v, i) => `${48 + i * 560 / Math.max(actual.length - 1, 1)},${12 + 180 * (hi - v) / span}`;
  return <svg viewBox="0 0 640 220" className="line-plot" role="img" aria-label={`${label}: actual and DMDc prediction`}>
    <line x1="48" x2="608" y1="192" y2="192"/><line x1="48" x2="48" y1="12" y2="192"/>
    <polyline fill="none" stroke="#87999a" strokeWidth="2" points={actual.map(point).join(" ")}/>
    <polyline fill="none" stroke="#357462" strokeWidth="2" points={predicted.map(point).join(" ")}/>
    <text x="52" y="212">step</text><text x="52" y="10">{label}</text>
    <text x="465" y="20" fill="#87999a">actual · green: DMDc</text>
  </svg>;
}

export const MODEL_COLORS = { "Ground truth":"#202a30", DMD: "#1764ab", DMDc: "#1764ab", "Original DMDc":"#1764ab", "DMDc-derived LQR":"#1764ab", "Ordinary DMD":"#6554a0", "Known-B DMDc": "#6554a0", "Joint fixed feedback": "#b35c1e", "Joint excited DMDc": "#22814b", "Expanded nonlinear":"#d35d12", "Expanded nonlinear regression":"#d35d12", "Incomplete physics":"#b33b48", "Corrected physics":"#22814b", "Five-step refined LQR":"#6554a0", "Nonlinear features": "#d35d12", "Nonlinear regression":"#d35d12", "Nonlinear-regression LQR":"#d35d12", "Physics-structured":"#22814b", "Physics-structured regression":"#22814b", "Physics-structured LQR":"#22814b", "Reference":"#59666d", "Reference LQR":"#59666d", "No controller":"#a86616" };
export function MultiSeriesTrajectoryPlot({ series = [], xLabel = "Step", yLabel = "State", thresholds = [], cursor = null }) {
  const rows = series.flatMap((item) => (item.values || []).map((value, i) => ({
    name: item.name, color: item.color || MODEL_COLORS[item.name] || "#357462",
    x: item.xValues?.[i] ?? i, y: Number(value),
  }))).filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
  if (!rows.length) return <p className="plot-empty">No finite trajectory data.</p>;
  const [xmin,xmax]=extent(rows.map(p=>p.x)), [ymin0,ymax0]=extent([...rows.map(p=>p.y), ...thresholds]);
  const pad={l:100,r:18,t:18,b:42}, width=900,height=310,pw=width-pad.l-pad.r,ph=height-pad.t-pad.b;
  const span=ymax0-ymin0||1, ymin=ymin0-span*.08, ymax=ymax0+span*.08;
  const X=x=>pad.l+(xmax===xmin ? .5 : (x-xmin)/(xmax-xmin))*pw, Y=y=>height-pad.b-(y-ymin)/(ymax-ymin)*ph;
  const ticks=(a,b,n)=>Array.from({length:n+1},(_,i)=>a+(b-a)*i/n), fmt=x=>Number(x.toPrecision(3)).toString();
  return <div className="multiseries-plot"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${yLabel} trajectory comparison over ${xLabel}`} className="line-plot">
    {ticks(ymin,ymax,4).map((v,i)=><g key={i}><line x1={pad.l} x2={width-pad.r} y1={Y(v)} y2={Y(v)}/><text x={pad.l-8} y={Y(v)+4} textAnchor="end">{fmt(v)}</text></g>)}
    {ticks(xmin,xmax,4).map((v,i)=><text key={i} x={X(v)} y={height-18} textAnchor="middle">{fmt(v)}</text>)}
    {thresholds.map((value) => <line key={value} x1={pad.l} x2={width-pad.r} y1={Y(value)} y2={Y(value)} style={{ stroke: "#a6472b", strokeDasharray: "5 4" }}><title>CartPole task boundary: {value} rad</title></line>)}
    {series.map((item,i)=>{const points=(item.values||[]).map((y,j)=>({x:item.xValues?.[j]??j,y:Number(y)})).filter(p=>Number.isFinite(p.y));return points.length>1?<polyline key={`${item.name}-${i}`} fill="none" stroke={item.color||MODEL_COLORS[item.name]||"#357462"} strokeWidth={item.name==="Ground truth"?3:2} strokeDasharray={item.name==="Ground truth"?undefined:"6 3"} points={points.map(p=>`${X(p.x)},${Y(p.y)}`).join(" ")}/>:null})}
    {Number.isFinite(cursor) && <line x1={X(cursor)} x2={X(cursor)} y1={pad.t} y2={height-pad.b} style={{ stroke: "#475d75", strokeDasharray: "3 4" }}><title>Playback step {cursor}</title></line>}
    <text x={width/2} y={height-2} textAnchor="middle">{xLabel}</text><text transform={`translate(14 ${height/2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
  </svg><ul className="plot-legend">{series.map((item,i)=><li key={`${item.name}-${i}`} style={{"--model-color":item.color||MODEL_COLORS[item.name]||"#357462"}}>{item.name}</li>)}</ul></div>;
}
export function EigenvaluePlot({ series = [], closedLoop = false }) {
  const size = 280, center = size / 2, unit = 82;
  const vals = series.flatMap((s) => s.values || []);
  if (!vals.length) return <p className="plot-empty">Eigenvalues unavailable.</p>;
  const maxAbs = Math.max(1.25, ...vals.map((v) => Math.hypot(v.real, v.imag))) * 1.08;
  const factor = unit / maxAbs;
  return <div className="eigen-panel"><svg viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`${closedLoop ? "Closed-loop " : "Open-loop "}eigenvalues and unit circle`}>
    <line x1="20" x2={size-20} y1={center} y2={center} stroke="#aeb8bc"/><line x1={center} x2={center} y1="20" y2={size-20} stroke="#aeb8bc"/>
    <circle cx={center} cy={center} r={factor} fill="none" stroke="#87999a" strokeDasharray="4 4"/>
    {series.flatMap((s,si)=>(s.values||[]).map((v,i)=><circle key={`${si}-${i}`} cx={center+v.real*factor} cy={center-v.imag*factor} r={s.name === "Open-loop truth" ? 6 : 4} fill={s.color || MODEL_COLORS[s.name] || "#357462"}><title>{s.name}: {v.real.toFixed(5)} {v.imag>=0?"+":"−"} {Math.abs(v.imag).toFixed(5)}i · |λ|={Math.hypot(v.real,v.imag).toFixed(5)}</title></circle>))}
    <text x={center+factor+5} y={center-4}>unit circle</text><text x={size-16} y={center-6}>Re</text><text x={center+5} y="15">Im</text>
  </svg><ul>{series.map((s)=><li key={s.name} style={{"--model-color":s.color || MODEL_COLORS[s.name] || "#357462"}}>{s.name}: {(s.values||[]).map(v=>`${v.real.toFixed(3)}${v.imag<0?"−":"+"}${Math.abs(v.imag).toFixed(3)}i`).join(", ")}</li>)}</ul></div>;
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
