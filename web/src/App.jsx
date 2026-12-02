import React, { useMemo, useState } from "react";
import { useMujocoSimulation } from "./hooks/useMujocoSimulation";
import { experiments, loadCoverage } from "./researchData";
import { LinePlot } from "./plots";
import "./style.css";

const ASSET = (name) => `${import.meta.env.BASE_URL}assets/${name}`;
const REPOSITORY =
  import.meta.env.VITE_REPOSITORY || "jmckinley22/physics-informed-dmdc";
function Header() {
  return (
    <header>
      <a className="brand" href="#top">
        Physics-Informed DMDc
      </a>
      <nav>
        <a href="#laboratory">Interactive lab</a>
        <a href="#results">Published results</a>
        <a href="#methods">Methods</a>
      </nav>
    </header>
  );
}
function Introduction() {
  return (
    <section className="intro">
      <p className="eyebrow">
        Johns Hopkins University · Mathematical Engineering
      </p>
      <h1>Physics-Informed DMDc for Robotic Systems</h1>
      <p className="lede">
        We compare data driven and physics-structured models for prediction and
        control in two pendulum systems, including where added structure helps
        and where it does not.
      </p>
      <p className="authors">
        Jackson McKinley and Grant Lawley · Johns Hopkins University
      </p>
      <div className="resource-links">
        <a href={ASSET("dmdc_final_paper.pdf")}>Read the paper (PDF)</a>
        <a href={ASSET("final_reproduction.ipynb")}>Reproduction notebook</a>
        <a
          href={`https://github.com/${REPOSITORY}`}
          target="_blank"
          rel="noreferrer"
        >
          GitHub repository
        </a>
      </div>
    </section>
  );
}
function Laboratory() {
  const sim = useMujocoSimulation(),
    [variable, setVariable] = useState(1);
  const safeState = sim.state?.every(Number.isFinite) ? sim.state : null;
  const names = [
    "Cart position (m)",
    "Pole angle (rad)",
    "Cart velocity (m/s)",
    "Pole angular velocity (rad/s)",
  ];
  return (
    <section id="laboratory" className="lab-layout">
      <div className="panel controls">
        <h2>Interactive laboratory</h2>
        <p>
          The original MuJoCo environment executes directly in your browser.
          Stabilized mode applies the reference LQR to the live physics;
          identification and learned-controller comparisons remain published
          results below.
        </p>
        <label>
          Actuator command (u) <output>{sim.action.toFixed(2)}</output>
          <input
            aria-label="Actuator command (u)"
            type="range"
            min="-3"
            max="3"
            step=".05"
            value={sim.action}
            disabled={
              sim.mode === "stabilized" && sim.controller === "reference"
            }
            onChange={(e) => sim.setAction(+e.target.value)}
          />
          <input
            aria-label="Actuator command (u) numeric value"
            type="number"
            min="-3"
            max="3"
            step=".05"
            value={sim.action}
            disabled={
              sim.mode === "stabilized" && sim.controller === "reference"
            }
            onChange={(e) =>
              sim.setAction(Math.max(-3, Math.min(3, +e.target.value)))
            }
          />
          <small>
            MuJoCo control input: −3 to +3. The XML actuator gear is 100, so
            this command is transmission-scaled and is not labeled in newtons.
          </small>
        </label>
        <label>
          Simulation mode
          <select
            aria-label="Simulation mode"
            value={sim.mode}
            disabled={
              sim.status === "running" ||
              sim.status === "initializing" ||
              sim.status === "resetting"
            }
            onChange={(e) => sim.setMode(e.target.value)}
          >
            <option value="stabilized">Stabilized</option>
            <option value="free">Free · exploratory</option>
            <option value="research">Research · Gymnasium protocol</option>
          </select>
        </label>
        <label>
          Controller
          <select
            aria-label="Controller"
            value={sim.controller}
            disabled={
              sim.mode !== "stabilized" ||
              sim.status === "running" ||
              sim.status === "initializing"
            }
            onChange={(e) => sim.setController(e.target.value)}
          >
            <option value="reference">Physics-reference LQR</option>
            <option value="off">Off · open-loop comparison</option>
          </select>
        </label>
        <label>
          Simulation speed
          <select
            aria-label="Simulation speed"
            value={sim.speed}
            onChange={(e) => sim.setSpeed(+e.target.value)}
          >
            <option value="0.25">0.25×</option>
            <option value="0.5">0.5×</option>
            <option value="1">1×</option>
            <option value="2">2×</option>
          </select>
        </label>
        <div className="control-group">
          <label>
            External disturbance
            <select
              aria-label="Disturbance magnitude"
              value={sim.disturbanceMagnitude}
              onChange={(e) => sim.setDisturbanceMagnitude(+e.target.value)}
            >
              <option value="10">10 N</option>
              <option value="25">25 N</option>
              <option value="50">50 N</option>
              <option value="100">100 N</option>
              <option value="250">250 N</option>
              <option value="500">500 N</option>
              <option value="1000">1,000 N</option>
            </select>
          </label>
          <span className="disturbance-buttons">
            <button
              className="secondary"
              disabled={sim.mode === "research"}
              onClick={() => sim.disturb(-sim.disturbanceMagnitude)}
            >
              Pulse left
            </button>
            <button
              className="secondary"
              disabled={sim.mode === "research"}
              onClick={() => sim.disturb(sim.disturbanceMagnitude)}
            >
              Pulse right
            </button>
          </span>
          <small>
            Each pulse applies an external cart force for one 0.04 s control
            interval.
          </small>
        </div>
        <details>
          <summary>Advanced settings</summary>
          <label>
            Visible trajectory window
            <select
              aria-label="Visible trajectory duration"
              value={sim.traceSeconds}
              onChange={(e) => sim.setTraceSeconds(+e.target.value)}
            >
              <option value="10">10 seconds</option>
              <option value="30">30 seconds</option>
              <option value="60">60 seconds</option>
              <option value="120">120 seconds</option>
            </select>
          </label>
        </details>
        <div className="actions">
          <button
            data-testid="simulation-toggle"
            onClick={sim.toggle}
            disabled={["terminated", "error", "resetting"].includes(sim.status)}
          >
            {sim.status === "running" ||
            sim.status === "initializing" ||
            sim.status === "resetting"
              ? "Pause"
              : "Start"}
          </button>
          <button
            data-testid="simulation-reset"
            className="secondary"
            onClick={sim.reset}
          >
            Reset
          </button>
        </div>
        <p
          data-testid="simulation-status"
          className="sim-status"
          role="status"
          aria-live="polite"
        >
          {sim.message}
        </p>
      </div>
      <div className="panel output">
        <h2>
          Live simulator state{" "}
          <small>
            {sim.mode === "stabilized" && sim.controller === "reference"
              ? "Reference LQR"
              : sim.mode === "research"
                ? "Gymnasium evaluation"
                : "Open loop"}
          </small>
        </h2>
        <div className="performance-readout" aria-live="polite">
          <span>
            Simulated time <b>{sim.time.toFixed(2)} s</b>
          </span>
          <span>
            Peak |angle| <b>{sim.metrics.maxAbsAngle.toFixed(3)} rad</b>
          </span>
          <span>
            Angle RMS <b>{sim.metrics.rmsAngle.toFixed(3)} rad</b>
          </span>
          <span>
            Disturbances <b>{sim.metrics.disturbanceCount}</b>
          </span>
          <span>
            Recoveries <b>{sim.metrics.recoveries}</b>
          </span>
          {sim.metrics.recoveryTimes.length > 0 && (
            <span>
              Last recovery{" "}
              <b>{sim.metrics.recoveryTimes.at(-1).toFixed(2)} s</b>
            </span>
          )}
        </div>
        {sim.thresholdCrossings > 0 && (
          <p className="threshold-note" role="status">
            {sim.mode === "research"
              ? `Research mode stopped at the pole-angle threshold (${sim.thresholdCrossings} crossing).`
              : sim.mode === "stabilized" && sim.controller === "reference"
                ? sim.metrics.recoveries < sim.thresholdCrossings
                  ? `LQR recovery pending: the pole crossed the ±0.2 rad task threshold ${sim.thresholdCrossings} time${sim.thresholdCrossings === 1 ? "" : "s"}. Simulation continues.`
                  : `Pole crossed the task threshold and returned to the recovery tolerance ${sim.metrics.recoveries} time${sim.metrics.recoveries === 1 ? "" : "s"}.`
                : sim.mode === "free"
                  ? `Pole-angle threshold crossed ${sim.thresholdCrossings} time${sim.thresholdCrossings === 1 ? "" : "s"}; free simulation continues.`
                  : `Open-loop comparison crossed the pole-angle threshold ${sim.thresholdCrossings} time${sim.thresholdCrossings === 1 ? "" : "s"}; simulation continues.`}
          </p>
        )}
        <div
          className="sim-stage"
          role="img"
          aria-label={`Cart position ${safeState?.[0]?.toFixed(3) ?? "Unavailable"} meters; pole angle ${safeState?.[1]?.toFixed(3) ?? "Unavailable"} radians`}
        >
          <svg viewBox="0 0 500 250" aria-hidden="true">
            <path d="M35 205H465" stroke="#9aa5a8" />
            <rect
              x={250 + (safeState?.[0] || 0) * 110 - 32}
              y="170"
              width="64"
              height="30"
              rx="3"
              fill="#87999a"
            />
            <line
              x1={250 + (safeState?.[0] || 0) * 110}
              y1="170"
              x2={
                250 +
                (safeState?.[0] || 0) * 110 +
                Math.sin(safeState?.[1] || 0) * 105
              }
              y2={170 - Math.cos(safeState?.[1] || 0) * 105}
              stroke="#357462"
              strokeWidth="6"
            />
            <circle
              cx={
                250 +
                (safeState?.[0] || 0) * 110 +
                Math.sin(safeState?.[1] || 0) * 105
              }
              cy={170 - Math.cos(safeState?.[1] || 0) * 105}
              r="11"
              fill="#357462"
            />
          </svg>
        </div>
        <p className="caption">
          Recovery tolerance: |cart position| &lt; 0.05 m, |pole angle| &lt;
          0.01 rad, cart speed &lt; 0.1 m/s, and pole speed &lt; 0.1 rad/s.
        </p>
        <div className="readout" data-testid="state-readout">
          {names.map((name, i) => (
            <div key={name}>
              <span>{name}</span>
              <b>
                {Number.isFinite(safeState?.[i])
                  ? safeState[i].toFixed(4)
                  : "Unavailable"}
              </b>
            </div>
          ))}
        </div>
        <label className="plot-select">
          Plot variable{" "}
          <select
            value={variable}
            onChange={(e) => setVariable(+e.target.value)}
          >
            {names.map((name, i) => (
              <option value={i} key={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <LinePlot
          values={sim.history.map((point) => point.state[variable])}
          xValues={sim.history.map((point) => point.time)}
          xLabel="Simulation time (s)"
          yLabel={names[variable]}
        />
      </div>
    </section>
  );
}

function Results() {
  const [coverage, setCoverage] = useState(null),
    [active, setActive] = useState(experiments[0]),
    [filter, setFilter] = useState("All"),
    [error, setError] = useState("");
  const visible = useMemo(
    () =>
      filter === "All"
        ? experiments
        : experiments.filter((e) => e.group === filter.toLowerCase()),
    [filter],
  );
  return (
    <section id="results" className="results">
      <h2>
        Published experimental results{" "}
        <small>Precomputed from the paper experiments</small>
      </h2>
      {error && <p role="alert">Published metrics unavailable: {error}</p>}
      <div className="selector-row">
        <label>
          Experiment
          <select
            aria-label="Select experiment"
            value={active.id}
            onChange={(e) =>
              setActive(experiments.find((item) => item.id === e.target.value))
            }
          >
            {experiments.map((item) => (
              <option value={item.id} key={item.id}>
                {item.title}
              </option>
            ))}
          </select>
        </label>
        <label>
          Topic
          <select
            aria-label="Filter experiments"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          >
            {[
              "All",
              "Prediction",
              "Noise",
              "Control",
              "Drag",
              "Disturbance",
            ].map((x) => (
              <option key={x}>{x}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="experiment-list">
        {visible.map((item) => (
          <button
            className={active.id === item.id ? "chosen" : ""}
            key={item.id}
            onClick={() => setActive(item)}
          >
            {item.title}
          </button>
        ))}
      </div>
      <article className="selected-result">
        <div>
          <h3>{active.title}</h3>
          <p>{active.question || active.description}</p>
          <p>
            <strong>Principal finding:</strong> {active.finding}
          </p>
          <p>
            <strong>Limitation:</strong> {active.limitation}
          </p>
          <p className="source-note">
            {active.system} · {active.regime}. Figure and values are published
            experiment exports.
          </p>
        </div>
        <figure>
          <img
            loading="lazy"
            src={ASSET(active.figure)}
            alt={`Published figure: ${active.title}`}
          />
          <figcaption>{active.title} · precomputed research result</figcaption>
        </figure>
      </article>
      {active.group === "drag" && (
        <button
          className="text-button"
          onClick={() =>
            loadCoverage()
              .then(setCoverage)
              .catch((e) => setError(e.message))
          }
        >
          Show validation coverage data
        </button>
      )}
      {coverage && active.group === "drag" && (
        <>
          <LinePlot
            values={coverage.rows.map((x) => Number(x.prefix_coverage))}
            xValues={coverage.rows.map((x) => Number(x.horizon))}
            xLabel="Forecast horizon (steps)"
            yLabel="Prefix coverage"
          />
          <p className="caption">
            Pilot result; pointwise Wilson lower bound is a diagnostic, not a
            simultaneous guarantee.
          </p>
        </>
      )}
    </section>
  );
}
function Methods() {
  return (
    <details id="methods" className="methods">
      <summary>Methodology and reproducibility</summary>
      <div className="methods-grid">
        <article>
          <h3>Live browser simulation</h3>
          <p>
            The lab executes original InvertedPendulum-v5 MuJoCo XML through
            MuJoCo 3.17.0 WebAssembly: RK4, 0.02 s physics step, two substeps
            per 0.04 s control interval, state order [cart position, pole angle,
            cart velocity, pole angular velocity], and the source actuator
            bounds. Stabilized mode computes the original physics-reference LQR
            from a central-difference upright linearization (epsilon 1e-5), Q =
            diag(1, 100, 1, 10), R = 0.1. It controls the live simulator, not a
            learned dynamics model.
          </p>
        </article>
        <article>
          <h3>Published model comparisons</h3>
          <p>
            DMDc, nonlinear-feature regression, physics-structured acceleration
            regression, and five-step refinement were fitted offline. This page
            does not run live identification, prediction, or learned feedback
            control.
          </p>
        </article>
        <article>
          <h3>Results and limitations</h3>
          <p>
            Pendulum-v1 and InvertedPendulum-v5 results are distinct. Structure
            greatly improves Pendulum prediction in the tested regimes, while
            for CartPole it improves one-step error but not 50-step prediction
            over nonlinear regression. Local controller cost differences are
            small and do not establish a control advantage for structure. Severe
            disturbances and refitted models can still diverge.
          </p>
        </article>
        <article>
          <h3>Reproduce</h3>
          <p>
            Use the paper, notebook, and source repository links above.
            Published plots and metric summaries are static exports; the
            original Python experiment scripts and notebooks remain in the
            repository.
          </p>
        </article>
      </div>
    </details>
  );
}
export default function App() {
  return (
    <>
      <Header />
      <main id="top">
        <Introduction />
        <Laboratory />
        <Results />
        <Methods />
      </main>
      <footer>
        Physics-Informed DMDc for Robotic Systems · Johns Hopkins University
      </footer>
    </>
  );
}
