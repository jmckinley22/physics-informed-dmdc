import { useEffect, useState } from "react";

const ASSET = (name) => `${import.meta.env.BASE_URL}assets/${name}`;
const models = [
  ["DMDc", "Original DMDc"],
  ["Nonlinear features", "Expanded nonlinear"],
  ["Incomplete physics", "Incomplete physics"],
  ["Corrected physics", "Corrected physics"],
];
const format = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const signed = (value) => `${value > 0 ? "+" : ""}${format.format(value)}`;
const errorFormat = (value) => value === 0 ? "0" : value.toPrecision(3);
const metrics = {
  horizon: {
    name: "Reliable horizon", field: "mean_horizon_difference", interval: "horizon_ci",
    label: "Mean paired difference in reliable steps",
  },
  rollout: {
    name: "Penalized normalized rollout error", field: "mean_log_rollout_advantage", interval: "rollout_ci",
    label: "Mean paired log₁₀ rollout error ratio",
  },
};

function BudgetComparison({ low, high, ceiling }) {
  return <section className="budget-comparison" aria-labelledby="budget-heading">
    <h3 id="budget-heading">What more data changes at maximum drag</h3>
    <p>At <b>d = {high.drag}</b>, increasing training from {format.format(low.sample_count)} to {format.format(high.sample_count)} transitions gives the incomplete model little benefit despite a {format.format(high.sample_count / low.sample_count)}× budget increase. More samples can reduce estimation error, while the smaller library still limits which dynamics the model can represent.</p>
    <div className="budget-key"><span>○ {format.format(low.sample_count)} transitions</span><span>● {format.format(high.sample_count)} transitions</span></div>
    {models.slice(1).map(([key, label]) => {
      const start = low.median_horizon[key], end = high.median_horizon[key];
      return <div className="budget-row" key={key}>
        <span>{label}</span>
        <div className="budget-track" aria-hidden="true" style={{ "--start": `${start / ceiling * 100}%`, "--end": `${end / ceiling * 100}%` }}>
          <span className="budget-segment" /><span className="budget-start" /><span className="budget-end" />
        </div>
        <strong>{format.format(start)} → {format.format(end)} steps</strong>
      </div>;
    })}
    <p className="caption">Median reliable steps across paired collections. The diagnostic corrected fit reaches the {ceiling}-step ceiling at both budgets.</p>
  </section>;
}

function FactorialMap({ study, selected, select }) {
  const [mode, setMode] = useState("horizon");
  const { config, cells } = study;
  const metric = metrics[mode];
  const values = new Map(cells.map((cell) => [`${cell.drag}/${cell.sample_count}`, cell]));
  const value = selected[metric.field];
  const interval = selected[metric.interval];
  const scale = mode === "horizon" ? Math.ceil(Math.max(...cells.map((cell) => Math.abs(cell[metric.field])))) : 2;
  const favors = value > 0 ? "Incomplete physics" : "Expanded nonlinear regression";
  const interpretation = interval[0] <= 0 && interval[1] >= 0
    ? "The paired interval includes zero in this condition."
    : `${favors} has the ${mode === "horizon" ? "longer reliable horizon" : "lower penalized rollout error"} in the paired comparison.`;

  return <div className="factorial-layout">
    <section className="map-panel" aria-labelledby="map-heading">
      <h3 id="map-heading">Model suitability across training budgets</h3>
      <div className="metric-choice" role="group" aria-label="Suitability map metric">
        {Object.entries(metrics).map(([id, item]) => <button type="button" key={id} aria-pressed={mode === id} onClick={() => setMode(id)}>{item.name}</button>)}
      </div>
      <table className="suitability-map">
        <caption>{metric.label} by drag and training transitions</caption>
        <thead><tr><th scope="col">Drag <i>d</i></th>{config.sample_counts.map((budget) => <th scope="col" key={budget}>{format.format(budget)}</th>)}</tr></thead>
        <tbody>{config.drags.map((drag) => <tr key={drag}>
          <th scope="row">{drag}</th>
          {config.sample_counts.map((budget) => {
            const cell = values.get(`${drag}/${budget}`);
            const effect = cell[metric.field];
            const intensity = Math.min(Math.abs(effect) / scale, 1);
            return <td key={budget}><button type="button"
              aria-label={`Drag ${drag}, ${format.format(budget)} transitions: ${signed(effect)}`}
              aria-pressed={cell === selected}
              style={{ "--effect-color": effect >= 0 ? "#20578b" : "#a42535", "--effect-strength": `${25 + intensity * 66}%`, "--effect-ink": intensity > 0.63 ? "white" : "#172d42" }}
              onClick={() => select(cell)}>
              {signed(effect)}
            </button></td>;
          })}
        </tr>)}</tbody>
      </table>
      <div className="map-legend"><span>− Expanded nonlinear</span><span className="map-gradient" aria-hidden="true" /><span>+ Incomplete physics</span></div>
      {mode === "rollout" && <p className="caption">Log₁₀ of expanded ÷ incomplete penalized normalized RMSE. Colors saturate at ±{scale}. Cell values remain uncapped.</p>}
    </section>
    <section className="condition-panel" aria-labelledby="condition-heading">
      <p className="study-kicker">Selected condition</p>
      <h3 id="condition-heading" aria-live="polite">Drag {selected.drag} · {format.format(selected.sample_count)} transitions</h3>
      <div className="paired-summary">
        <p><b>{signed(selected.mean_horizon_difference)} steps</b> · mean paired horizon difference<br />
          <span>95% pointwise interval [{signed(selected.horizon_ci[0])}, {signed(selected.horizon_ci[1])}]</span></p>
        {mode === "rollout" && <p><b>{signed(value)}</b> · mean paired log₁₀ error ratio<br />
          <span>95% pointwise interval [{signed(interval[0])}, {signed(interval[1])}]</span></p>}
      </div>
      <p className="condition-interpretation">{interpretation}</p>
      <table className="condition-table">
        <caption className="sr-only">Model medians for the selected condition</caption>
        <thead><tr><th scope="col">Model</th><th scope="col">Reliable steps</th><th scope="col">Penalized RMSE</th></tr></thead>
        <tbody>{models.map(([key, label]) => <tr key={key}>
          <th scope="row">{label}{key === "Corrected physics" && <small>Diagnostic</small>}</th>
          <td>{format.format(selected.median_horizon[key])}</td><td>{errorFormat(selected.median_rollout_rmse[key])}</td>
        </tr>)}</tbody>
      </table>
    </section>
  </div>;
}

export default function MissingPhysics({ LiveDemonstration }) {
  const [study, setStudy] = useState(null);
  const [cell, setCell] = useState(null);
  const [error, setError] = useState("");
  const [selectionRevision, setSelectionRevision] = useState(0);
  const [attempt, retry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch(ASSET("drag_factorial_v1.json"), { signal: controller.signal });
        if (!response.ok) throw Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (controller.signal.aborted) return;
        const drag = data.config.drags.at(-1), budget = data.config.sample_counts[0];
        const first = data.cells.find((item) => item.drag === drag && item.sample_count === budget);
        if (!first) throw Error("The published grid is incomplete");
        setCell(first);
        setStudy(data);
      } catch (cause) {
        if (!controller.signal.aborted) setError(cause.message);
      }
    }
    void load();
    return () => controller.abort();
  }, [attempt]);

  const config = study?.config;
  const highestDrag = config?.drags.at(-1);
  const low = study?.cells.find((item) => item.drag === highestDrag && item.sample_count === config.sample_counts[0]);
  const high = study?.cells.find((item) => item.drag === highestDrag && item.sample_count === config.sample_counts.at(-1));
  const collections = study?.cells.reduce((total, item) => total + item.pairs, 0);
  const selectCell = (selected) => {
    setCell(selected);
    setSelectionRevision((revision) => revision + 1);
  };
  const select = (drag, budget) => {
    const selected = study.cells.find((item) => item.drag === drag && item.sample_count === budget);
    if (selected) selectCell(selected);
  };

  return <section className="paper-section missing-section" id="missing-physics" aria-labelledby="missing-heading">
    <div className="section-heading">
      <p className="study-kicker">Independent research extension</p>
      <h2 id="missing-heading">Missing Physics</h2>
      <p className="section-question">Can more training data compensate for an incorrectly specified physical model?</p>
      <p className="physics-equation" aria-label="Angular acceleration equals fifteen sine theta plus three u minus d omega times absolute omega">α = 15 sin(θ) + 3u <strong>− dω|ω|</strong></p>
      <p>The simulator includes quadratic drag. The incomplete structured model omits it. Expanded nonlinear regression receives the drag feature in advance, and the corrected structured model uses it as an informed diagnostic reference. The plant extends <a href="https://gymnasium.farama.org/v1.2.0/environments/classic_control/pendulum/">Gymnasium Pendulum-v1 (Farama Foundation, 2025)</a>.</p>
    </div>
    {error && <p role="alert">Saved study unavailable ({error}). <button className="quiet-button" onClick={() => { setError(""); retry(attempt + 1); }}>Retry loading data</button></p>}
    {!study && !error && <p role="status">Loading the saved factorial study…</p>}
    {study && <>
      <LiveDemonstration selected={cell} config={config} onSelect={select} revision={selectionRevision} />
      <h3 className="aggregate-heading">Published aggregate results <span>· native Python experiments</span></h3>
      <p className="metric-definition"><strong>Reliable horizon.</strong> The longest forecast prefix, up to {config.horizon} steps, during which at least {100 * config.minimum_coverage}% of evaluated trajectories stay within {config.epsilon_radians} rad of the reference angle at every step. It measures empirical coverage and gives no formal safety guarantee.</p>
      <FactorialMap study={study} selected={cell} select={selectCell} />
      <BudgetComparison low={low} high={high} ceiling={config.horizon} />
      <p className="study-scale">{study.cells.length} conditions · {format.format(collections)} condition-by-repeat collections · {format.format(collections * config.models.length)} fits including matched-feature ablations</p>
      <div className="study-links">
        <a href={ASSET("model_suitability.png")} download>Download Figure 5</a>
        <a href={ASSET("drag_factorial_v1.json")} download>Download aggregate data</a>
      </div>
      <details className="technical-details">
        <summary>Study design and uncertainty</summary>
        <p>Each cell compares fits on paired training records. The pointwise 95% intervals resample paired repeats. Budgets share held-out trajectories, and some conditions share random draws. The grid covers measured drag levels only. It leaves the ranking crossover between 0 and 0.1 unresolved.</p>
        <p>Rollout RMSE uses training-scaled coordinate errors. Errors are capped at {format.format(config.failure_penalty)} and receive that penalty after numerical failure. The log ratio uses the paper’s error floor of 10⁻¹². Horizons at {config.horizon} reach the evaluation ceiling. The observed pattern applies to the sampled excitation, plant, and training budgets.</p>
      </details>
    </>}
  </section>;
}
