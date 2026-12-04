import React, { useEffect, useMemo, useState } from "react";
import { useMujocoSimulation } from "./hooks/useMujocoSimulation";
import { runCompute } from "./computeClient";
import { learnedModelInterface } from "./modelInterfaces";
import { environmentIds, getEnvironment } from "./environments/catalog";
import { experiments, loadCoverage } from "./researchData";
import { ComparisonPlot, EigenvaluePlot, LinePlot, MultiSeriesTrajectoryPlot } from "./plots";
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
        <a href="#results" onClick={() => { const archive = document.getElementById("results"); if (archive) archive.open = true; }}>Published results</a>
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
function CartPoleFrame({ state, label }) {
  const x = Math.max(30, Math.min(130, 80 + (state?.[0] || 0) * 40));
  const theta = state?.[1] || 0;
  const tipX = x + Math.sin(theta) * 38;
  const tipY = 65 - Math.cos(theta) * 38;
  return <figure className="prediction-frame"><svg viewBox="0 0 160 90" role="img" aria-label={`${label}, cart position ${(state?.[0] || 0).toFixed(3)} meters, pole angle ${theta.toFixed(3)} radians`}><line x1="12" x2="148" y1="67" y2="67" stroke="#9aa5a8"/><rect x={x-13} y="62" width="26" height="12" fill="#87999a"/><line x1={x} y1="62" x2={tipX} y2={tipY} stroke="#357462" strokeWidth="4"/><circle cx={tipX} cy={tipY} r="3" fill="#a86616"/></svg><figcaption>{label}</figcaption></figure>;
}
function PhysicsFrame({ environmentId, state, label }) {
  if (state && !state.every(Number.isFinite)) return <figure className="prediction-frame diverged-frame" role="img" aria-label={`${label}: numerical divergence`}><figcaption>{label} · non-finite state divergence</figcaption></figure>;
  if (environmentId !== "Pendulum-v1") return <CartPoleFrame state={state} label={label} />;
  const theta = Number(state?.[0]) || 0;
  const pivot = { x: 80, y: 40 }, length = 29;
  const tip = { x: pivot.x + Math.sin(theta) * length, y: pivot.y + Math.cos(theta) * length };
  return <figure className="prediction-frame"><svg viewBox="0 0 160 90" role="img" aria-label={`${label}, pendulum angle ${theta.toFixed(3)} radians, angular velocity ${(state?.[1] || 0).toFixed(3)} radians per second`}><circle cx={pivot.x} cy={pivot.y} r="4" fill="#87999a"/><line x1={pivot.x} y1={pivot.y} x2={tip.x} y2={tip.y} stroke="#357462" strokeWidth="4"/><circle cx={tip.x} cy={tip.y} r="7" fill="#357462"/><text x="7" y="84">θ = {(Number(state?.[0]) || 0).toFixed(2)} rad</text></svg><figcaption>{label}</figcaption></figure>;
}
function TrajectoryPlayback({ step, setStep, maxStep, playback, setPlayback, speed, setSpeed, label = "Trajectory" }) {
  const maximum = Math.max(0, Math.min(maxStep, 200));
  return <div className="trajectory-playback"><label>{label} · step {Math.min(step, maximum)} / {maximum}<input aria-label={`${label} step`} type="range" min="0" max={maximum} step="1" value={Math.min(step, maximum)} onChange={e=>{setPlayback(false);setStep(+e.target.value);}} /></label><div className="actions"><button onClick={()=>{if(step>=maximum)setStep(0);setPlayback(true);}}>Start</button><button className="secondary" onClick={()=>setPlayback(false)}>Pause</button><button className="secondary" onClick={()=>{setPlayback(false);setStep(0);}}>Reset</button><button className="secondary" onClick={()=>{setStep(0);setPlayback(true);}}>Replay</button><label>Speed<select aria-label={`${label} playback speed`} value={speed} onChange={e=>setSpeed(+e.target.value)}><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option></select></label></div></div>;
}
function SimulationWorkspace({ sim, workflow, names, variable, setVariable, safeState, disturbanceType = "process" }) {
  const [low, high] = sim.actionBounds;
  const [disturbanceLow, disturbanceHigh] = disturbanceType === "actuator" ? sim.actionBounds : sim.environment.disturbanceBounds;
  const angleIndex = sim.environmentId === "Pendulum-v1" ? 0 : 1;
  const replay = async () => { await sim.reset(); setTimeout(() => sim.start(), 0); };
  return (
    <div className="simulation-workspace">
      <aside className="panel simulation-controls">
        <label>
          {sim.environment.actionUnits} (u) <output>{sim.action.toFixed(2)}</output>
          <input
            aria-label="Actuator command (u)"
            type="range"
            min={low}
            max={high}
            step=".05"
            value={sim.action}
            disabled={
              sim.mode === "stabilized" && sim.controller !== "off"
            }
            onChange={(e) => sim.setAction(+e.target.value)}
          />
          <input
            aria-label="Actuator command (u) numeric value"
            type="number"
            min={low}
            max={high}
            step=".05"
            value={sim.action}
            disabled={
              sim.mode === "stabilized" && sim.controller !== "off"
            }
            onChange={(e) =>
              sim.setAction(Math.max(low, Math.min(high, +e.target.value)))
            }
          />
          <small>
            {sim.environmentId === "InvertedPendulum-v5"
              ? "Official MuJoCo actuator command, clipped to the XML bounds ±3; the actuator gear is 100."
              : "Gymnasium Pendulum-v1 torque, clipped to its original ±2 N·m bounds."}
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
            <option value="reference">Reference LQR</option>
            <option value="learned" disabled={!workflow}>DMDc-derived LQR</option>
            <option value="nonlinear" disabled={!workflow}>Nonlinear-regression-derived LQR</option>
            <option value="structured" disabled={!workflow}>Physics-structured-derived LQR</option>
            <option value="refined" disabled={!workflow?.refinement}>Five-step-refined physics LQR</option>
            <option value="zero">Zero action</option>
            <option value="random">Random action</option>
            <option value="off">Manual open loop</option>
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
            <input aria-label="Disturbance magnitude" type="number" value={sim.disturbanceMagnitude}
              min={disturbanceLow} max={disturbanceHigh}
              step={sim.environmentId === "Pendulum-v1" || disturbanceType === "actuator" ? ".1" : "10"}
              onChange={(e) => sim.setDisturbanceMagnitude(Math.max(disturbanceLow, Math.min(disturbanceHigh, +e.target.value || 0)))} />
          </label>
          <span className="disturbance-buttons">
            <button
              className="secondary"
              disabled={sim.mode === "research"}
              onClick={() => sim.disturb(-sim.disturbanceMagnitude, disturbanceType)}
            >
              Pulse left
            </button>
            <button
              className="secondary"
              disabled={sim.mode === "research"}
              onClick={() => sim.disturb(sim.disturbanceMagnitude, disturbanceType)}
            >
              Pulse right
            </button>
          </span>
          <small>{disturbanceType === "impulse" ? "rad/s velocity impulse" : disturbanceType === "actuator" ? `${sim.environment.actionUnits} perturbation` : `${sim.environment.disturbanceUnits} applied for one ${sim.timestep.toFixed(3)} s interval`}.</small>
        </div>
        <details>
          <summary>Advanced settings</summary>
          <label>Controller observation noise (SD)<output>{sim.sensorNoise.toFixed(3)}</output><input aria-label="Controller observation noise" type="range" min="0" max="0.1" step="0.005" value={sim.sensorNoise} onChange={(e)=>sim.setSensorNoise(+e.target.value)} /></label>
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
          <button className="secondary" onClick={replay}>Replay</button>
        </div>
        <p
          data-testid="simulation-status"
          className="sim-status"
          role="status"
          aria-live="polite"
        >
          {sim.message}
        </p>
      </aside>
      <div className="panel simulation-output">
        <h2>
          Live simulator state{" "}
          <small>
            {sim.mode === "stabilized" && sim.controller === "reference"
              ? "Reference LQR"
              : sim.mode === "stabilized" && sim.controller === "learned"
                ? "DMDc-derived LQR"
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
          <span>State cost <b>{sim.metrics.stateCost.toFixed(2)}</b></span>
          <span>Control effort <b>{sim.metrics.controlEffort.toFixed(2)}</b></span>
          <span>Actions at limit <b>{sim.metrics.saturationCount}</b></span>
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
          aria-label={sim.environmentId === "Pendulum-v1"
            ? `Pendulum angle ${safeState?.[0]?.toFixed(3) ?? "Unavailable"} radians; angular velocity ${safeState?.[1]?.toFixed(3) ?? "Unavailable"} radians per second`
            : `Cart position ${safeState?.[0]?.toFixed(3) ?? "Unavailable"} meters; pole angle ${safeState?.[1]?.toFixed(3) ?? "Unavailable"} radians`}
        >
          {sim.environmentId === "Pendulum-v1" ? <svg viewBox="0 0 500 250" aria-hidden="true">
            <line x1="250" y1="18" x2="250" y2="230" stroke="#d9dfe2" strokeDasharray="4 5" />
            <circle cx="250" cy="112" r="9" fill="#87999a" />
            <line x1="250" y1="112" x2={250 + Math.sin(safeState?.[0] || 0) * 86} y2={112 + Math.cos(safeState?.[0] || 0) * 86} stroke="#357462" strokeWidth="7" />
            <circle cx={250 + Math.sin(safeState?.[0] || 0) * 86} cy={112 + Math.cos(safeState?.[0] || 0) * 86} r="18" fill="#357462" />
            <text x="265" y="225" fill="#5b6870">Gymnasium reference angle θ = 0</text>
          </svg> : <svg viewBox="0 0 500 250" aria-hidden="true">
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
          </svg>}
        </div>
        {sim.environmentId === "InvertedPendulum-v5" && <p className="caption">Recovery tolerance: |cart position| &lt; 0.05 m, |pole angle| &lt; 0.01 rad, cart speed &lt; 0.1 m/s, and pole speed &lt; 0.1 rad/s.</p>}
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
    </div>
  );
}

function MultiControllerWorkspace({ environmentId, workflow, initialState, names, disturbanceType }) {
  const reference = useMujocoSimulation(environmentId);
  const dmdc = useMujocoSimulation(environmentId);
  const nonlinear = useMujocoSimulation(environmentId);
  const structured = useMujocoSimulation(environmentId);
  const uncontrolled = useMujocoSimulation(environmentId);
  const sims = [reference, dmdc, nonlinear, structured, uncontrolled];
  const labels = ["Reference LQR", "DMDc-derived LQR", "Nonlinear-regression LQR", "Physics-structured LQR", "No controller"];
  const [speed, setSpeed] = useState(1);
  const [disturbance, setDisturbance] = useState(environmentId === "Pendulum-v1" ? .5 : 25);
  useEffect(() => {
    for (const sim of sims) {
      sim.setInitialState(initialState);
      sim.setDisturbanceMagnitude(disturbance);
    }
    dmdc.setLearnedGain("learned", workflow.controller.K[0], environmentId === "Pendulum-v1" ? [0,0] : [0,0,0,0]);
    nonlinear.setLearnedGain("nonlinear", workflow.nonlinear_controller.K[0], workflow.nonlinear_equilibrium);
    structured.setLearnedGain("structured", workflow.structured_controller.K[0], workflow.structured_equilibrium);
    if (environmentId === "Pendulum-v1") reference.setLearnedGain("reference", workflow.reference.K[0], [0,0]);
    reference.setMode("stabilized"); reference.setController("reference");
    dmdc.setMode("stabilized"); dmdc.setController("learned");
    nonlinear.setMode("stabilized"); nonlinear.setController("nonlinear");
    structured.setMode("stabilized"); structured.setController("structured");
    uncontrolled.setMode("free"); uncontrolled.setController("off");
  }, [environmentId, initialState, workflow]);
  const startAll = async () => {
    if (sims.some((sim) => sim.status === "idle")) {
      await Promise.all(sims.map((sim) => sim.initialize()));
      await Promise.all(sims.map((sim) => sim.reset()));
    }
    sims.forEach((sim) => void sim.start());
  };
  const pauseAll = () => sims.forEach((sim) => sim.pause());
  const resetAll = async () => { await Promise.all(sims.map((sim) => sim.reset())); };
  const replayAll = async () => { await Promise.all(sims.map((sim) => sim.reset())); startAll(); };
  const pulseAll = (value) => sims.forEach((sim) => sim.disturb(value, disturbanceType));
  const angleIndex = environmentId === "Pendulum-v1" ? 0 : 1;
  return <section className="multi-controller-workspace"><h3>Matched physical-plant controller comparison</h3><p>Each controller advances an independent copy of {environmentId}; initial states and one-shot disturbances are matched. All transitions use the actual physics worker.</p><div className="actions"><button onClick={startAll}>Start all</button><button className="secondary" onClick={pauseAll}>Pause all</button><button className="secondary" onClick={resetAll}>Reset all</button><button className="secondary" onClick={replayAll}>Replay all</button><label>Speed<select aria-label="Controller comparison speed" value={speed} onChange={(e)=>{const next=+e.target.value;setSpeed(next);sims.forEach((sim)=>sim.setSpeed(next));}}><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1">1×</option><option value="2">2×</option></select></label></div><div className="control-disturbance"><label>Matched disturbance magnitude<input aria-label="Matched disturbance magnitude" type="number" value={disturbance} onChange={(e)=>{const next=+e.target.value||0;setDisturbance(next);sims.forEach((sim)=>sim.setDisturbanceMagnitude(next));}} /></label><button className="secondary" onClick={()=>pulseAll(-disturbance)}>Disturb all left</button><button className="secondary" onClick={()=>pulseAll(disturbance)}>Disturb all right</button></div><div className="controller-copies">{sims.map((sim,i)=><article className="controller-copy" key={labels[i]}><h4>{labels[i]}</h4><PhysicsFrame environmentId={environmentId} state={sim.state||initialState} label={labels[i]} /><p className="caption">{sim.message}</p></article>)}</div><MultiSeriesTrajectoryPlot xLabel="Simulation time (s)" yLabel={names[angleIndex]} series={sims.map((sim,i)=>({name:labels[i],values:sim.history.map(point=>point.state[angleIndex]),xValues:sim.history.map(point=>point.time)}))}/><table className="research-table"><thead><tr><th>Controller</th><th>State cost</th><th>Control effort</th><th>Saturated steps</th><th>Recovery events</th></tr></thead><tbody>{sims.map((sim,i)=><tr key={labels[i]}><td>{labels[i]}</td><td>{sim.metrics.stateCost.toFixed(2)}</td><td>{sim.metrics.controlEffort.toFixed(2)}</td><td>{sim.metrics.saturationCount}</td><td>{sim.metrics.recoveries}</td></tr>)}</tbody></table></section>;
}

function Laboratory() {
  const [environmentId, setEnvironmentId] = useState("InvertedPendulum-v5");
  const sim = useMujocoSimulation(environmentId);
  const [variable, setVariable] = useState(1);
  const environment = getEnvironment(environmentId);
  const [experiment, setExperiment] = useState(() => {
    const requested = window.location.hash.replace(/^#experiment-/, "");
    return ["dmd", "prediction", "eigen", "control", "noise", "disturbance", "mismatch"].includes(requested) ? requested : "dmd";
  });
  const [sampleCount, setSampleCount] = useState(600);
  const [seed, setSeed] = useState(17);
  const [workflow, setWorkflow] = useState(null);
  const [dmdResult, setDmdResult] = useState(null);
  const [predictionStep, setPredictionStep] = useState(0);
  const [forecastHorizon, setForecastHorizon] = useState(50);
  const [playback, setPlayback] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [selectedModels, setSelectedModels] = useState(["dmdc","nonlinear","structured"]);
  const [workflowStatus, setWorkflowStatus] = useState("");
  const [stabilityMode, setStabilityMode] = useState("open");
  const [noiseView, setNoiseView] = useState("measurement");
  const [disturbanceView, setDisturbanceView] = useState("actuator");
  const [coverage, setCoverage] = useState(null);
  const [coverageError, setCoverageError] = useState("");
  const [originalDemo, setOriginalDemo] = useState(null);
  const [demoSettings, setDemoSettings] = useState({ snapshots: 8, feedback_gain: 1, excitation: 0.35, seed: 0, x1: 4, x2: 7 });
  const [excitation, setExcitation] = useState(environmentId === "Pendulum-v1" ? 1.5 : 0.65);
  const [feedbackGain, setFeedbackGain] = useState(1);
  const [measurementNoise, setMeasurementNoise] = useState(0);
  const [regime, setRegime] = useState("local");
  const [drag, setDrag] = useState(0);
  const [mismatchFit, setMismatchFit] = useState("refit");
  const [dmdMode, setDmdMode] = useState("recursive");
  const [eigenMode, setEigenMode] = useState(0);
  const [eigenAmplitude, setEigenAmplitude] = useState(0.05);
  const [eigenPhase, setEigenPhase] = useState(0);
  const [comparisonMode, setComparisonMode] = useState("research");
  const applyEigenPerturbation = () => {
    const vector = workflow?.model?.eigenvectors?.[eigenMode];
    if (!vector) return;
    const real = vector.real.map(Number), imaginary = vector.imag.map(Number);
    const norm = Math.hypot(...real, ...imaginary) || 1;
    const phase = eigenPhase;
    const equilibrium = environmentId === "Pendulum-v1" ? [0, 0] : [0, 0, 0, 0];
    const next = equilibrium.map((value, i) => value + eigenAmplitude * (real[i] * Math.cos(phase) - imaginary[i] * Math.sin(phase)) / norm);
    sim.setInitialState(next);
    void sim.reset();
  };
  const runOriginalDemo = async () => {
    setOriginalDemo(null);
    setWorkflowStatus("Computing the original 2D DMD/DMDc reproduction in Pyodide…");
    try {
      const result = await runCompute("original_2d", { snapshots: demoSettings.snapshots, feedback_gain: demoSettings.feedback_gain, excitation: demoSettings.excitation, seed: demoSettings.seed, initial_state: [demoSettings.x1, demoSettings.x2] });
      setOriginalDemo(result);
      setWorkflowStatus("2D experiment computed from the selected initial condition and seed.");
    } catch (error) { setWorkflowStatus(`2D experiment failed: ${error.message}`); }
  };
  const runPhysicalDmd = async () => {
    setDmdResult(null);
    setWorkflowStatus(`Collecting one controlled ${environmentId} trajectory with independent excitation…`);
    try {
      const data = await sim.collect({ samples: sampleCount, seed, excitation, feedback_gain: feedbackGain, regime, drag, initial_condition: sim.initialState });
      setWorkflowStatus("Fitting ordinary DMD and original DMDc to the same controlled snapshots…");
      const result = await runCompute("physical_dmd", { ...data, environment: environmentId, forecast_horizon: forecastHorizon });
      setDmdResult(result);
      setPredictionStep(0);
      setForecastHorizon(result.truth.length - 1);
      setWorkflowStatus("Physical DMD and DMDc comparison computed from browser-generated trajectories.");
    } catch (error) {
      setWorkflowStatus(`Physical comparison failed: ${error.message}`);
    }
  };
  const runIdentification = async () => {
    setWorkflow(null);
    if (experiment === "mismatch" && environmentId !== "Pendulum-v1") {
      setWorkflowStatus("Select Pendulum-v1 to run the physical nonlinear-drag mismatch experiment.");
      return;
    }
    setWorkflowStatus(`Collecting training and held-out trajectories in ${environmentId}…`);
    try {
      const trainDrag = experiment === "mismatch" && mismatchFit === "frozen" ? 0 : drag;
      const data = await sim.collect({ samples: sampleCount, seed, excitation, feedback_gain: feedbackGain, regime, drag, train_drag: trainDrag, initial_condition: sim.initialState });
      setWorkflowStatus("Fitting source models and evaluating the held-out physical rollout in Pyodide…");
      const result = await learnedModelInterface.fitExperiment(environmentId, {
        ...data, seed, measurement_noise: experiment === "noise" && noiseView === "measurement" ? measurementNoise : 0, forecast_horizon: forecastHorizon,
      });
      if (experiment === "mismatch") {
        setWorkflowStatus("Fitting original DMDc, expanded nonlinear features, incomplete physics, and corrected physics from the same physical snapshots…");
        result.structural_mismatch = await runCompute("structural_mismatch", { ...data, forecast_horizon: forecastHorizon, training_drag: trainDrag, drag });
      }
      if (experiment === "disturbance" && disturbanceView === "refinement") {
        setWorkflowStatus("Fitting the source five-step trajectory objective from episode-safe training windows…");
        result.refinement = await runCompute("five_step_refinement", {
          ...data, seed, kind: environmentId === "Pendulum-v1" ? "pendulum" : "cartpole",
          measurement_noise: measurementNoise, forecast_horizon: forecastHorizon,
        });
      }
      sim.setLearnedGain("learned", result.controller.K[0], environmentId === "Pendulum-v1" ? [0,0] : [0,0,0,0]);
      sim.setLearnedGain("nonlinear", result.nonlinear_controller.K[0], result.nonlinear_equilibrium);
      sim.setLearnedGain("structured", result.structured_controller.K[0], result.structured_equilibrium);
      if (result.refinement?.controller) sim.setLearnedGain("refined", result.refinement.controller.K[0], result.refinement.controller.equilibrium);
      if (environmentId === "Pendulum-v1") sim.setLearnedGain("reference", result.reference.K[0], [0, 0]);
      setWorkflow(result);
      setPredictionStep(0);
      setWorkflowStatus(`Fit completed · ${data.train_samples} training and ${data.test_samples} held-out transitions${measurementNoise ? ` · training noise σ=${result.noise_sigma.toPrecision(3)}` : ""}.`);
    } catch (error) {
      setWorkflowStatus(`Identification failed: ${error.message}`);
    }
  };
  useEffect(() => {
    if (!playback) return undefined;
    const timer = setInterval(() => setPredictionStep((step) => {
      if (step + 1 >= forecastHorizon) { setPlayback(false); return forecastHorizon; }
      return step + 1;
    }), 700 / playbackSpeed);
    return () => clearInterval(timer);
  }, [playback, playbackSpeed, forecastHorizon]);
  useEffect(() => {
    const selectFromHash = () => {
      const requested = window.location.hash.replace(/^#experiment-/, "");
      if (["dmd", "prediction", "eigen", "control", "noise", "disturbance", "mismatch"].includes(requested)) setExperiment(requested);
    };
    window.addEventListener("hashchange", selectFromHash);
    return () => window.removeEventListener("hashchange", selectFromHash);
  }, []);
  useEffect(() => {
    setWorkflow(null); setDmdResult(null); setOriginalDemo(null); setWorkflowStatus(""); setPredictionStep(0); setPlayback(false);
  }, [experiment]);
  useEffect(() => {
    setWorkflow(null); setDmdResult(null); setOriginalDemo(null); setWorkflowStatus("");
    setExcitation(environmentId === "Pendulum-v1" ? 1.5 : 0.65);
    setVariable(environmentId === "Pendulum-v1" ? 0 : 1);
    setDrag(0); setMeasurementNoise(0); setRegime("local");
    sim.setDisturbanceMagnitude(environmentId === "Pendulum-v1" ? 0.5 : 25);
    sim.setSensorNoise(0);
  }, [environmentId]);
  useEffect(() => {
    if (experiment === "mismatch" && environmentId !== "Pendulum-v1") {
      setEnvironmentId("Pendulum-v1");
      return;
    }
    if (experiment === "mismatch" && environmentId === "Pendulum-v1") {
      setDrag(0.5);
      sim.setEnvironmentParameters({ drag: 0.5 });
    }
  }, [experiment, environmentId]);
  const safeState = sim.state?.every(Number.isFinite) ? sim.state : sim.initialState;
  const names = sim.environment.stateNames;
  const angleIndex = environmentId === "Pendulum-v1" ? 0 : 1;
  const publishedId = experiment === "noise" ? (noiseView === "sample" ? "sample-efficiency" : "noise") : ({ dmd: "cartpole-local", prediction: "cartpole-local", control: "control", disturbance: "disturbance", mismatch: "drag" })[experiment];
  const publishedExperiment = experiments.find((item) => item.id === publishedId);
  return (
    <section id="laboratory" className="lab-shell">
      <nav className="experiment-navigation" aria-label="Research experiment">
        {[['dmd', 'DMD / DMDc'], ['prediction', 'Prediction'], ['eigen', 'Stability'], ['control', 'Feedback control'], ['noise', 'Noise & data'], ['disturbance', 'Disturbances'], ['mismatch', 'Model mismatch']].map(([id, label]) =>
          <button id={`experiment-${id}`} key={id} className={experiment === id ? "chosen" : ""} aria-current={experiment === id ? "page" : undefined} onClick={() => { setExperiment(id); history.replaceState(null, "", `#experiment-${id}`); }}>{label}</button>)}
        <span className="experiment-nav-step"><button className="secondary" onClick={()=>{const ids=["dmd","prediction","eigen","control","noise","disturbance","mismatch"];const id=ids[(ids.indexOf(experiment)+6)%7];setExperiment(id);history.replaceState(null,"",`#experiment-${id}`);}}>Previous</button><button className="secondary" onClick={()=>{const ids=["dmd","prediction","eigen","control","noise","disturbance","mismatch"];const id=ids[(ids.indexOf(experiment)+1)%7];setExperiment(id);history.replaceState(null,"",`#experiment-${id}`);}}>Next</button></span>
      </nav>
      <div className="lab-heading">
        <h2>{({dmd:"DMD / DMDc",prediction:"Prediction",eigen:"Stability",control:"Feedback control",noise:"Noise & data",disturbance:"Disturbances",mismatch:"Model mismatch"})[experiment]}</h2>
        <p>{({dmd:"Does explicitly modeling the control input improve physical trajectory predictions?",prediction:"How well do fitted models predict held-out physical motion?",eigen:"Which learned modes decay, oscillate, or diverge near equilibrium?",control:"Which feedback model stabilizes and recovers the physical system?",noise:"How do training noise and sample count affect held-out prediction?",disturbance:"How do physical disturbances change prediction and recovery?",mismatch:"How reliable are models when nonlinear drag is missing?"})[experiment]}</p>
      </div>
      <div className={`lab-layout lab-${experiment}`}>
        <aside className="panel controls experiment-controls">
          <p className="caption">{environment.label} · browser-computed experiment</p>
          <details className="settings-panel"><summary>Experiment settings</summary>
          <label>Environment<select aria-label="Physics environment" value={environmentId} onChange={(e) => setEnvironmentId(e.target.value)}>{environmentIds.map((id) => <option key={id} value={id}>{id}</option>)}</select></label>
          {experiment === "mismatch" && environmentId !== "Pendulum-v1" && <p className="warning">Structural mismatch uses Pendulum-v1. Select that physical environment to vary drag.</p>}
          <details><summary>Initial physical state</summary>{sim.initialState.map((value, index) => <label key={`${environmentId}-${index}`}>{names[index]}<input aria-label={`Initial ${names[index]}`} type="number" step=".01" value={value} onChange={(e) => { const next = [...sim.initialState]; next[index] = Number(e.target.value) || 0; sim.setInitialState(next); }} /></label>)}</details>
          <label>Training transitions<input aria-label="Training transitions" type="number" min="20" max="5000" step="20" value={sampleCount} onChange={(e) => setSampleCount(Math.max(20, Math.min(5000, +e.target.value || 20)))} /></label>
          <label>Random seed<input aria-label="Training random seed" type="number" value={seed} onChange={(e) => setSeed(+e.target.value || 0)} /></label>
          <label>Collection feedback gain<output>{feedbackGain.toFixed(2)}×</output><input aria-label="Collection feedback gain" type="range" min="0" max="2" step=".05" value={feedbackGain} onChange={(e) => setFeedbackGain(+e.target.value)} /></label>
          <label>Independent action excitation<output>{excitation.toFixed(2)} {environment.actionUnits === "torque (N·m)" ? "N·m" : "command"}</output><input aria-label="Training excitation" type="range" min="0" max={environmentId === "Pendulum-v1" ? 2 : 1.5} step=".05" value={excitation} onChange={(e) => setExcitation(+e.target.value)} /></label>
          {experiment === "prediction" && <>
            <label>Forecast horizon<select aria-label="Forecast horizon" value={forecastHorizon} onChange={(e) => { setForecastHorizon(+e.target.value); setPredictionStep(0); }}><option value="5">5 steps</option><option value="10">10 steps</option><option value="20">20 steps</option><option value="50">50 steps · research evaluation</option><option value="100">100 steps · exploratory</option><option value="200">200 steps · exploratory</option></select></label>
            <label>Prediction mode<select aria-label="Prediction mode" value={dmdMode} onChange={(e) => setDmdMode(e.target.value)}><option value="recursive">Continuous recursive rollout</option><option value="one-step">One-step prediction</option></select></label>
            <fieldset className="model-checks"><legend>Models to display</legend>{[["dmdc","Original DMDc"],["nonlinear","Nonlinear regression"],["structured","Physics-structured regression"]].map(([id,label]) => <label key={id}><input type="checkbox" checked={selectedModels.includes(id)} onChange={(e) => setSelectedModels((current) => e.target.checked ? [...current,id] : current.filter((x) => x !== id))} />{label}</label>)}</fieldset>
          </>}
          {experiment === "noise" && <>
            <label>{noiseView === "feedback" ? "Feedback observation-noise SD" : "Training observation noise"}<output>{noiseView === "feedback" ? sim.sensorNoise.toFixed(3) : `${(100 * measurementNoise).toFixed(1)}% RMS`}</output><input aria-label={noiseView === "feedback" ? "Feedback observation noise" : "Training observation noise"} type="range" min="0" max={noiseView === "feedback" ? ".1" : ".2"} step=".005" value={noiseView === "feedback" ? sim.sensorNoise : measurementNoise} onChange={(e) => noiseView === "feedback" ? sim.setSensorNoise(+e.target.value) : setMeasurementNoise(+e.target.value)} /></label>
            <div className="experiment-list"><button className={noiseView === "measurement" ? "chosen" : ""} onClick={() => {setNoiseView("measurement");sim.setSensorNoise(0);}}>Training noise</button><button className={noiseView === "feedback" ? "chosen" : ""} onClick={() => setNoiseView("feedback")}>Feedback observation noise</button><button className={noiseView === "sample" ? "chosen" : ""} onClick={() => { setNoiseView("sample"); sim.setSensorNoise(0); setSampleCount(100); }}>Smaller sample</button></div>
          </>}
          {experiment === "mismatch" && <><label>Nonlinear drag in physical plant<output>{drag.toFixed(2)}</output><input aria-label="Nonlinear drag" type="range" min="0" max="2" step=".05" value={drag} onChange={(e) => { setDrag(+e.target.value); sim.setEnvironmentParameters({ drag: +e.target.value }); }} /></label><label>Coefficient protocol<select aria-label="Mismatch coefficient protocol" value={mismatchFit} onChange={(e)=>setMismatchFit(e.target.value)}><option value="refit">Refit at selected drag</option><option value="frozen">Freeze nominal zero-drag training</option></select></label></>}
          {experiment === "eigen" && <>
            <label>Open- or closed-loop<select aria-label="Linearization mode" value={stabilityMode} onChange={(e) => setStabilityMode(e.target.value)}><option value="open">Open loop</option><option value="closed">Closed loop</option></select></label>
            {workflow?.model?.eigenvectors && <><label>Eigenmode<select aria-label="Eigenmode" value={eigenMode} onChange={(e) => setEigenMode(+e.target.value)}>{workflow.model.eigenvectors.map((_, i) => <option key={i} value={i}>Mode {i + 1}: λ={workflow.model.eigenvalues[i].real.toFixed(3)} {workflow.model.eigenvalues[i].imag < 0 ? "−" : "+"} {Math.abs(workflow.model.eigenvalues[i].imag).toFixed(3)}i</option>)}</select></label><label>Initial perturbation<output>{eigenAmplitude.toFixed(3)}</output><input aria-label="Eigenmode amplitude" type="range" min=".005" max=".2" step=".005" value={eigenAmplitude} onChange={(e) => setEigenAmplitude(+e.target.value)} /></label>{Math.abs(workflow.model.eigenvalues[eigenMode]?.imag || 0) > 1e-8 && <label>Complex-mode phase<output>{eigenPhase.toFixed(2)} rad</output><input aria-label="Eigenmode phase" type="range" min="0" max="6.283" step=".05" value={eigenPhase} onChange={(e) => setEigenPhase(+e.target.value)} /></label>}<button className="secondary" onClick={applyEigenPerturbation}>Set physical initial state from this eigenmode</button></>}
          </>}
          {experiment === "disturbance" && <label>Disturbance protocol<select aria-label="Disturbance protocol" value={disturbanceView} onChange={(e) => {const next=e.target.value;setDisturbanceView(next);sim.setDisturbanceMagnitude(next === "actuator" || next === "impulse" ? 0.5 : environmentId === "Pendulum-v1" ? 0.5 : 25);}}><option value="actuator">Actuator pulse</option><option value="process">Process force pulse</option><option value="combined">Combined actuator and process pulse</option><option value="impulse">Isolated angular-velocity impulse</option><option value="refinement">Five-step refinement fit</option></select></label>}
          {experiment === "dmd" && <>
            <p className="caption">Physical comparison: DMD absorbs the collection feedback map; DMDc models the recorded actuator input explicitly.</p>
            <details><summary>Synthetic 2D mathematical verification</summary>
              <label>Snapshots<input type="number" min="3" max="12" value={demoSettings.snapshots} onChange={(e) => setDemoSettings({...demoSettings,snapshots:Math.max(3,Math.min(12,+e.target.value||3))})} /></label>
              <label>Initial x₁<input type="number" step=".1" value={demoSettings.x1} onChange={(e) => setDemoSettings({...demoSettings,x1:+e.target.value||0})} /></label>
              <label>Initial x₂<input type="number" step=".1" value={demoSettings.x2} onChange={(e) => setDemoSettings({...demoSettings,x2:+e.target.value||0})} /></label>
              <label>Feedback gain k<output>{demoSettings.feedback_gain.toFixed(2)}</output><input type="range" min="0" max="1.4" step=".05" value={demoSettings.feedback_gain} onChange={(e) => setDemoSettings({...demoSettings,feedback_gain:+e.target.value})} /></label>
              <label>Independent input excitation<output>{demoSettings.excitation.toFixed(2)}</output><input type="range" min="0" max="1" step=".05" value={demoSettings.excitation} onChange={(e) => setDemoSettings({...demoSettings,excitation:+e.target.value})} /></label>
              <label>Random seed<input type="number" value={demoSettings.seed} onChange={(e) => setDemoSettings({...demoSettings,seed:+e.target.value||0})} /></label>
              <button className="secondary" onClick={runOriginalDemo}>Run synthetic 2D verification</button>
            </details>
          </>}
          </details>
          <button className="text-button run-experiment" onClick={experiment === "dmd" ? runPhysicalDmd : runIdentification} disabled={["running","initializing","resetting"].includes(sim.status)}>{experiment === "dmd" ? "Run physical comparison" : experiment === "prediction" ? "Run model comparison" : experiment === "eigen" ? "Analyze stability" : experiment === "control" ? "Fit models and design controllers" : experiment === "noise" ? "Fit and evaluate models" : experiment === "disturbance" ? "Run disturbance experiment" : "Fit mismatched models"}</button>
        </aside>
        <section className="panel lab-output" aria-label={`${experiment} experiment results`}>
          {workflowStatus && <p className="output-status" role="status">{workflowStatus}</p>}
          {workflowStatus && !workflow && !dmdResult && <div className="experiment-live-stage"><PhysicsFrame environmentId={environmentId} state={sim.state || sim.initialState} label="Physical system · experiment running" /></div>}
          {!workflow && !dmdResult && !workflowStatus && <div className="lab-prompt"><p>Ready to run · {environment.label} · {environment.timestep}s timestep</p><PhysicsFrame environmentId={environmentId} state={sim.state || sim.initialState} label="Physical system · initial state" /></div>}
          {workflow && experiment === "eigen" && <section className="primary-motion"><h3>Physical perturbation · {stabilityMode === "open" ? "open loop" : "closed loop"}</h3><div className="prediction-frames">{[["Ground truth",workflow.truth],["DMDc",workflow.trajectory]].map(([label,path])=><PhysicsFrame key={label} environmentId={environmentId} label={label} state={path[Math.min(predictionStep,path.length-1)]||path.at(-1)} />)}</div><TrajectoryPlayback step={predictionStep} setStep={setPredictionStep} maxStep={workflow.truth.length-1} playback={playback} setPlayback={setPlayback} speed={playbackSpeed} setSpeed={setPlaybackSpeed} label="Stability trajectory" /></section>}
          {dmdResult && experiment === "dmd" && <div className="dmdc-output">
            <h3>Additional interactive physical DMD versus DMDc demonstration</h3>
            <p>This browser-generated trajectory comparison is an interactive demonstration, not a published paper experiment. Both models fit the same controlled training snapshots; the held-out simulator receives a separate recorded input sequence.</p>
            <p>Ordinary DMD: rank {dmdResult.dmd.rank}, training RMSE {dmdResult.dmd.training_rmse.toExponential(3)}, recursive holdout RMSE {dmdResult.dmd_metrics.rollout_rmse.toExponential(3)}. DMDc: augmented rank {dmdResult.model.numerical_rank}/{dmdResult.model.required_rank}, condition {dmdResult.model.condition_number.toPrecision(4)}, held-out one-step RMSE {dmdResult.dmdc_metrics.one_step_rmse.toExponential(3)}, recursive holdout RMSE {dmdResult.dmdc_metrics.rollout_rmse.toExponential(3)}.</p>
            <div className="prediction-frames">{[
              ["Ground truth", dmdResult.truth], ["Ordinary DMD", dmdResult.dmd_trajectory], ["Original DMDc", dmdResult.trajectory],
            ].map(([label, path]) => <PhysicsFrame key={label} environmentId={environmentId} label={label} state={path[Math.min(predictionStep, path.length - 1)] || path.at(-1)} />)}</div>
            <TrajectoryPlayback step={predictionStep} setStep={setPredictionStep} maxStep={dmdResult.truth.length-1} playback={playback} setPlayback={setPlayback} speed={playbackSpeed} setSpeed={setPlaybackSpeed} label="DMD comparison" />
            <section className="primary-trajectory"><h4>Pole angle · changed held-out control sequence</h4><MultiSeriesTrajectoryPlot xLabel="Evaluation step" yLabel={environment.stateNames[angleIndex]} series={[{name:"Ground truth",values:dmdResult.truth.map(x=>x[angleIndex])},{name:"Ordinary DMD",values:dmdResult.dmd_trajectory.map(x=>x[angleIndex])},{name:"Original DMDc",values:dmdResult.trajectory.map(x=>x[angleIndex])}]}/><details><summary>Held-out actuator input and eigenvalues</summary><LinePlot values={dmdResult.test_actions.map((action) => action[0])} xLabel="Evaluation step" yLabel={environment.actionUnits} /><EigenvaluePlot series={[{name:"Ordinary DMD",values:dmdResult.dmd.eigenvalues},{name:"Original DMDc",values:dmdResult.model.eigenvalues}]} /></details></section>
            <details className="technical-details"><summary>Identified matrices, singular values, and fit details</summary><h4>Ordinary DMD · learned closed-loop A</h4><pre>{dmdResult.dmd.A.map((row) => row.map((v) => v.toPrecision(5)).join("  ")).join("\n")}</pre><p>rank {dmdResult.dmd.rank}; condition {dmdResult.dmd.condition_number.toPrecision(4)}.</p><h4>Original DMDc · A and B</h4><pre>A = {dmdResult.model.A.map((row) => row.map((v) => v.toPrecision(5)).join("  ")).join("\n")}</pre><pre>B = {dmdResult.model.B.map((row) => row.map((v) => v.toPrecision(5)).join("  ")).join("\n")}</pre><p>Augmented numerical rank {dmdResult.model.numerical_rank}/{dmdResult.model.required_rank}; singular values {dmdResult.model.singular_values.map((x) => x.toPrecision(4)).join(", ")}.</p></details>
          </div>}
          {originalDemo && experiment === "dmd" && <details className="technical-details"><summary>Computed synthetic 2D mathematical verification</summary><div className="dmdc-output">
            <h3>Original 2D system</h3>
            <p>True A = diag(1.5, 0.1), B = [1, 0]ᵀ, and u = −k x₁ + independent excitation. At k = 1, ordinary DMD identifies the closed-loop eigenvalues 0.5 and 0.1.</p>
            <p>Open-loop A<pre>{originalDemo.true_A.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre>B<pre>{originalDemo.true_B.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre></p>
            <p>Closed-loop matrix A − BK: <code>diag({(1.5-demoSettings.feedback_gain).toPrecision(3)}, 0.1)</code>. Ordinary DMD rank {originalDemo.ordinary.rank}, condition number {originalDemo.ordinary.condition_number.toPrecision(4)}; its eigenvalues are shown below.</p>
            <p>Known-B DMDc open-loop A error: {originalDemo.known_B.matrix_error.toExponential(2)} (state snapshot condition number {originalDemo.known_B.condition_number.toPrecision(4)}).</p>
            <p>Joint A/B with fixed feedback: augmented numerical rank {originalDemo.joint_fixed.rank}/{originalDemo.joint_fixed.required_rank}; condition number {originalDemo.joint_fixed.condition_number.toPrecision(4)}; matrix error {originalDemo.joint_fixed.matrix_error.toPrecision(3)}. The input row is a linear combination of the state rows, so A and B are not separately identifiable.</p>
            <p>Independent excitation: rank {originalDemo.joint_excited.rank}/{originalDemo.joint_excited.required_rank}; condition number {originalDemo.joint_excited.condition_number.toPrecision(4)}; A/B matrix error {originalDemo.joint_excited.matrix_error.toExponential(2)}.</p>
            <details><summary>Identified A and B matrices</summary>
              <h4>Ordinary DMD · closed-loop map</h4><pre>{originalDemo.ordinary.A.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre>
              <h4>Known-B DMDc · recovered A</h4><pre>{originalDemo.known_B.A.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre>
              <h4>Joint fit · fixed feedback</h4><pre>{originalDemo.joint_fixed.A.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre><pre>{originalDemo.joint_fixed.B.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre>
              <h4>Joint fit · independent excitation</h4><pre>{originalDemo.joint_excited.A.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre><pre>{originalDemo.joint_excited.B.map(row=>row.map(v=>v.toPrecision(5)).join("  ")).join("\n")}</pre>
            </details>
            <EigenvaluePlot series={[
              {name:"Open-loop truth",values:[{real:1.5,imag:0},{real:.1,imag:0}]},
              {name:"Ordinary DMD",values:originalDemo.ordinary.eigenvalues},
              {name:"Known-B DMDc",values:originalDemo.known_B.eigenvalues},
              {name:"Joint fixed feedback",values:originalDemo.joint_fixed.eigenvalues},
              {name:"Joint excited DMDc",values:originalDemo.joint_excited.eigenvalues},
            ]}/>
            <h4>True open-loop system · zero input</h4><ComparisonPlot actual={originalDemo.open_loop_states.map(x=>x[0])} predicted={originalDemo.known_B_open_loop_trajectory.map(x=>x[0])} label="x₁"/>
            <h4>Fixed feedback · ordinary DMD</h4><ComparisonPlot actual={originalDemo.fixed_states.map(x=>x[0])} predicted={originalDemo.ordinary_trajectory.map(x=>x[0])} label="x₁"/>
            <h4>Fixed feedback · known-B DMDc</h4><ComparisonPlot actual={originalDemo.fixed_states.map(x=>x[0])} predicted={originalDemo.known_B_trajectory.map(x=>x[0])} label="x₁"/>
            <h4>Fixed feedback · joint A/B (rank deficient)</h4><ComparisonPlot actual={originalDemo.fixed_states.map(x=>x[0])} predicted={originalDemo.joint_fixed_trajectory.map(x=>x[0])} label="x₁"/>
            <h4>Independent excitation · joint DMDc</h4><ComparisonPlot actual={originalDemo.excited_states.map(x=>x[0])} predicted={originalDemo.joint_excited_trajectory.map(x=>x[0])} label="x₁"/>
          </div></details>}
          {workflow && ["prediction","eigen","control","noise","disturbance","mismatch"].includes(experiment) && <div className="dmdc-output">
            <h3>{experiment === "eigen" ? "Physical eigenvalue and stability analysis" : experiment === "control" ? "Learned-model feedback control" : experiment === "noise" ? "Live noise / sample-size identification" : experiment === "disturbance" ? "Live physical disturbance response" : experiment === "mismatch" ? "Live structural mismatch comparison" : "Live model identification and prediction"}</h3>
            <p>Original DMDc · training RMSE {workflow.model.rmse.toExponential(3)} · held-out one-step RMSE {workflow.held_out.prediction_rmse.toExponential(3)} · normalized one-step RMSE {workflow.dmdc_metrics.normalized_one_step_rmse.toExponential(3)} · recursive held-out RMSE {workflow.rollout_rmse.toExponential(3)} · parameters {workflow.model.parameters} · fit {workflow.model.fit_seconds.toFixed(4)} s</p>
            <p>Snapshot rank {workflow.model.numerical_rank}/{workflow.model.required_rank} · {workflow.model.identifiable ? "A and B identifiable" : "rank deficient; A/B not separately identifiable"} · held-out RMSE {workflow.held_out.prediction_rmse.toExponential(3)}</p>
            <p className={workflow.model.identifiable ? "caption" : "warning"}>{workflow.model.identifiable ? `Augmented rank supports separate A/B recovery (${workflow.model.numerical_rank}/${workflow.model.required_rank}).` : `Rank-deficient snapshots: separate A/B recovery is not identifiable (${workflow.model.numerical_rank}/${workflow.model.required_rank}); displayed coefficients are a truncated-SVD least-squares solution.`}</p>
            {(["noise","disturbance"].includes(experiment)) && <section className="primary-motion"><h4>{experiment === "noise" ? "Clean held-out trajectory · fitted models" : "Physical disturbance forecast"}</h4><div className="prediction-frames">{[["Ground truth",workflow.truth],["Original DMDc",workflow.trajectory],["Nonlinear regression",workflow.nonlinear_trajectory],["Physics-structured regression",workflow.structured_trajectory]].map(([label,path])=><PhysicsFrame key={label} environmentId={environmentId} label={label} state={path[Math.min(predictionStep,path.length-1)]||path.at(-1)} />)}</div><TrajectoryPlayback step={predictionStep} setStep={setPredictionStep} maxStep={workflow.truth.length-1} playback={playback} setPlayback={setPlayback} speed={playbackSpeed} setSpeed={setPlaybackSpeed} label={experiment === "noise" ? "Clean holdout" : "Disturbance forecast"}/><MultiSeriesTrajectoryPlot xLabel="Evaluation step" yLabel={names[angleIndex]} series={[["Ground truth",workflow.truth],["Original DMDc",workflow.trajectory],["Nonlinear regression",workflow.nonlinear_trajectory],["Physics-structured regression",workflow.structured_trajectory]].map(([name,path])=>({name,values:path.map(state=>state[angleIndex])}))}/></section>}
            {experiment === "eigen" && <>
              <label>Linearization<select aria-label="Eigenvalue mode" value={stabilityMode} disabled={sim.status === "running"} onChange={(e)=>{const mode=e.target.value;setStabilityMode(mode);sim.setMode(mode==="open"?"free":"stabilized");sim.setController(mode==="open"?"off":"reference");}}><option value="open">Open loop</option><option value="closed">Closed loop · A − BK</option></select></label>
              <EigenvaluePlot series={[
                {name:"DMDc",values:stabilityMode==="open"?workflow.model.eigenvalues:workflow.controller.closed_loop_eigenvalues},
                {name:"Nonlinear features",values:stabilityMode==="open"?workflow.nonlinear.eigenvalues:workflow.nonlinear_controller.closed_loop_eigenvalues},
                {name:"Physics-structured",values:stabilityMode==="open"?workflow.structured.eigenvalues:workflow.structured_controller.closed_loop_eigenvalues},
                {name:"Reference",values:stabilityMode==="open"?workflow.reference.eigenvalues:workflow.reference.controller.closed_loop_eigenvalues},
              ]} closedLoop={stabilityMode==="closed"}/>
              <p className="caption">Equilibrium eigenvalues classify local linear behavior. They do not establish global prediction accuracy.</p>
            </>}
            {experiment === "control" && <p>DMDc LQR · linear closed-loop stable: <b>{workflow.controller.stable ? "yes" : "no"}</b>. Select the learned controller below to apply it to the MuJoCo plant (actions clipped to ±3).</p>}
            {experiment === "disturbance" && disturbanceView === "refinement" && workflow.refinement && <section><h4>Live five-step physics refinement</h4><p>Source objective fit · {workflow.refinement.windows} episode-safe windows · {workflow.refinement.parameters} parameters · {workflow.refinement.fit_seconds.toFixed(3)} s · rollout RMSE {workflow.refinement.metrics.rollout_rmse.toExponential(3)} · optimizer {workflow.refinement.optimization_success ? "converged" : "stopped before convergence"}.</p><div className="prediction-frames">{[["Ground truth",workflow.refinement.truth],["Five-step refined model",workflow.refinement.trajectory]].map(([label,path])=><PhysicsFrame key={label} environmentId={environmentId} label={label} state={path.at(-1)} />)}</div><ComparisonPlot actual={workflow.refinement.truth.map((x)=>x[angleIndex])} predicted={workflow.refinement.trajectory.map((x)=>x[angleIndex])} label={names[angleIndex]} /><p className="caption">The fit uses the repository’s MultiStepPhysicsInformed.fit_records objective; windows remain within collected episodes. This model’s LQR gain is available in the simulator controller selector.</p></section>}
            {experiment === "mismatch" && workflow.structural_mismatch && <section className="mismatch-live"><h4>Physical Pendulum-v1 nonlinear-drag comparison</h4><p>Training drag {workflow.structural_mismatch.training_drag.toFixed(2)} · held-out physical drag {workflow.structural_mismatch.evaluation_drag.toFixed(2)} · {mismatchFit === "frozen" ? "nominal coefficients frozen across the changed plant" : "models refit at the selected plant drag"}. All model rollouts use the same held-out initial state and recorded torques.</p><div className="prediction-frames">{[["Ground truth",workflow.structural_mismatch.truth],...Object.entries(workflow.structural_mismatch.trajectories)].map(([label,path])=><PhysicsFrame key={label} environmentId="Pendulum-v1" label={label} state={path[Math.min(predictionStep,path.length-1)]||path.at(-1)} />)}</div><TrajectoryPlayback step={predictionStep} setStep={setPredictionStep} maxStep={workflow.structural_mismatch.forecast_horizon} playback={playback} setPlayback={setPlayback} speed={playbackSpeed} setSpeed={setPlaybackSpeed} label="Mismatch forecast"/><MultiSeriesTrajectoryPlot xLabel="Forecast step" yLabel="Angle (rad)" series={[["Ground truth",workflow.structural_mismatch.truth],...Object.entries(workflow.structural_mismatch.trajectories)].map(([name,path])=>({name,values:path.map(x=>x[0])}))}/><p className="caption">{workflow.structural_mismatch.reliability}. Published multi-seed reliability figures remain below.</p><details><summary>Model error and coefficients</summary>{Object.entries(workflow.structural_mismatch.trajectories).map(([label,path])=><p key={label}>{label}{label==="Corrected physics"?" · diagnostic only":""}: RMSE {workflow.structural_mismatch.metrics[label].rollout_rmse.toExponential(3)} · normalized {workflow.structural_mismatch.metrics[label].normalized_rollout_rmse.toExponential(3)}<pre>{JSON.stringify(workflow.structural_mismatch.models[label],null,2)}</pre></p>)}</details></section>}
            <details className="technical-details"><summary>Model matrices, coefficients, and fit diagnostics</summary>
              <p>DMDc augmented rank {workflow.model.numerical_rank}; fitted rank p {workflow.model.p}; output rank r {workflow.model.r}; condition number {workflow.model.condition_number.toPrecision(4)}; fit {workflow.model.fit_seconds.toFixed(4)} s.</p>
              <h4>Eigenvalues</h4><p>{workflow.model.eigenvalues.map((z) => `${z.real.toFixed(4)} ${z.imag < 0 ? "−" : "+"} ${Math.abs(z.imag).toFixed(4)}i`).join(" · ")}</p>
              <h4>DMDc A</h4><pre>{workflow.model.A.map((row) => row.map((v) => v.toPrecision(5)).join("  ")).join("\n")}</pre>
              <h4>DMDc B</h4><pre>{workflow.model.B.map((row) => row.map((v) => v.toPrecision(5)).join("  ")).join("\n")}</pre>
              <h4>Nonlinear regression</h4><p>Fit residual {workflow.nonlinear.training_rmse.toExponential(3)} · one-step RMSE {workflow.nonlinear_metrics.one_step_rmse.toExponential(3)} · rollout RMSE {workflow.nonlinear_metrics.rollout_rmse.toExponential(3)} · parameters {workflow.nonlinear.parameters} · condition {workflow.nonlinear.condition_number.toPrecision(4)} · fit {workflow.nonlinear.fit_seconds.toFixed(4)} s · LQR stable {workflow.nonlinear_controller.stable ? "yes" : "no"}.</p>
              <h4>Physics-structured regression</h4><p>Acceleration fit residual {workflow.structured.training_rmse.toExponential(3)} · one-step RMSE {workflow.structured_metrics.one_step_rmse.toExponential(3)} · rollout RMSE {workflow.structured_metrics.rollout_rmse.toExponential(3)} · parameters {workflow.structured.parameters} · condition {workflow.structured.condition_number.toPrecision(4)} · fit {workflow.structured.fit_seconds.toFixed(4)} s · LQR stable {workflow.structured_controller.stable ? "yes" : "no"}.</p>
              {experiment === "control" && <p>DMDc LQR gain K: [{workflow.controller.K[0].map((v) => v.toPrecision(5)).join(", ")}]</p>}
            </details>
            {experiment === "prediction" && <>
            <h4>{dmdMode === "one-step" ? "Independent one-step evaluation" : "Recursive held-out trajectory prediction"}</h4>
            <TrajectoryPlayback step={predictionStep} setStep={setPredictionStep} maxStep={forecastHorizon} playback={playback} setPlayback={setPlayback} speed={playbackSpeed} setSpeed={setPlaybackSpeed} label="Prediction" />
            <label className="plot-select">Trajectory state<select aria-label="Prediction state variable" value={variable} onChange={(e) => setVariable(+e.target.value)}>{names.map((name, i) => <option value={i} key={name}>{name}</option>)}</select></label>
            {(() => {
              const paths = {
                dmdc: dmdMode === "one-step" ? workflow.one_step_trajectory || workflow.trajectory : workflow.trajectory,
                nonlinear: dmdMode === "one-step" ? workflow.nonlinear_one_step_trajectory || workflow.nonlinear_trajectory : workflow.nonlinear_trajectory,
                structured: dmdMode === "one-step" ? workflow.structured_one_step_trajectory || workflow.structured_trajectory : workflow.structured_trajectory,
              };
              const series = [["Ground truth", workflow.truth], ...(selectedModels.includes("dmdc") ? [["Original DMDc", paths.dmdc]] : []), ...(selectedModels.includes("nonlinear") ? [["Nonlinear regression", paths.nonlinear]] : []), ...(selectedModels.includes("structured") ? [["Physics-structured regression", paths.structured]] : [])];
              return <>
            <div className="prediction-frames">{[
              ["Ground truth", workflow.truth],
              ...(selectedModels.includes("dmdc") ? [["Original DMDc", paths.dmdc]] : []),
              ...(selectedModels.includes("nonlinear") ? [["Nonlinear regression", paths.nonlinear]] : []),
              ...(selectedModels.includes("structured") ? [["Physics-structured regression", paths.structured]] : []),
            ].map(([label, path]) => <PhysicsFrame key={label} environmentId={environmentId} label={label} state={path[Math.min(predictionStep,path.length-1)] || path.at(-1)} />)}</div>
            <section className="primary-trajectory"><h4>Shared trajectory comparison</h4><MultiSeriesTrajectoryPlot xLabel="Evaluation step" yLabel={names[variable]} series={series.map(([label,path])=>({name:label,values:path.slice(0,forecastHorizon+1).map(x=>x[variable])}))}/>{series.slice(1).map(([label])=>{const key=label==="Original DMDc"?"dmdc":label==="Nonlinear regression"?"nonlinear":"structured";const divergence=workflow[`${key}_metrics`]?.first_divergence_step;return divergence!=null?<p className="warning" key={label}>{label} diverges numerically at step {divergence}; subsequent predictions remain uncorrected.</p>:null;})}<details><summary>Prediction errors</summary>{series.slice(1).map(([label])=>{const key=label==="Original DMDc"?"dmdc":label==="Nonlinear regression"?"nonlinear":"structured";return <p key={label}>{label}: rollout RMSE {workflow[`${key}_metrics`]?.rollout_rmse?.toExponential(3) ?? "see model diagnostics"}</p>;})}</details></section>
            <p className="caption">State order: {environment.stateOrder.join(", ")}. Every recursive rollout starts from the same held-out state and receives the same recorded input sequence. Later ground-truth states never replace a model's predicted state. One-step mode evaluates each fit from the corresponding actual state.</p>
              </>;
            })()}
            <p className="caption">Fit residuals use each model’s fitted targets: DMDc/nonlinear next-state features and physics-structured acceleration. Held-out and rollout RMSE are state-space errors. No state or action normalization is applied.</p>
            <details><summary>Forecast horizons, prediction failure, and task-region exits</summary><p>Normalized endpoint RMSE · DMDc: {JSON.stringify(workflow.dmdc_metrics.normalized_endpoint_rmse)} · nonlinear: {JSON.stringify(workflow.nonlinear_metrics.normalized_endpoint_rmse)} · structured: {JSON.stringify(workflow.structured_metrics.normalized_endpoint_rmse)}</p><p>First numerical divergence step, where available · DMDc {workflow.dmdc_metrics.first_divergence_step ?? "none"}, nonlinear {workflow.nonlinear_metrics.first_divergence_step ?? "none"}, structured {workflow.structured_metrics.first_divergence_step ?? "none"}. Predictions remain uncorrected and are not clipped to hide divergence.</p></details>
            </>}
          </div>}

          {experiment === "control" && workflow && <MultiControllerWorkspace environmentId={environmentId} workflow={workflow} initialState={sim.initialState} names={names} disturbanceType="process" />}
          {experiment === "control" && !workflow && <SimulationWorkspace sim={sim} workflow={null} names={names} variable={variable} setVariable={setVariable} safeState={safeState} disturbanceType="process" />}
        </section>
      </div>
          {publishedExperiment && <details className="published-result-wide"><summary>Published finding · {publishedExperiment.title}</summary><section aria-label="Published finding for this experiment">
          <div className="dmdc-output">
          <h3>Published result · precomputed</h3>
          <p>{publishedExperiment.finding}</p>
          <p><strong>Limitation:</strong> {publishedExperiment.limitation}</p>
          <figure className="published-inline"><img loading="lazy" src={ASSET(publishedExperiment.figure)} alt={`Published precomputed result: ${publishedExperiment.title}`} /><figcaption>{publishedExperiment.title} · paper experiment export, not a newly computed browser result</figcaption></figure>
          {experiment === "mismatch" && <figure className="published-inline"><img loading="lazy" src={ASSET("mismatch_selection.png")} alt="Published validation-based structural mismatch selection comparison"/><figcaption>Validation-based selection; corrected physics is a diagnostic and is excluded from the candidate set.</figcaption></figure>}
          {experiment === "mismatch" && <figure className="published-inline"><img loading="lazy" src={ASSET("mismatch_prediction.png")} alt="Published structural mismatch prediction error comparison"/><figcaption>Refitted models across drag levels; corrected physics is an informed diagnostic reference.</figcaption></figure>}
          {experiment === "disturbance" && <figure className="published-inline"><img loading="lazy" src={ASSET(({actuator:"physical_disturbance_prediction.png",process:"physical_disturbance_prediction.png",combined:"physical_disturbance_survival.png",impulse:"impulse_recovery.png",refinement:"physical_disturbance_control_cost.png"})[disturbanceView])} alt={`Published disturbance comparison: ${disturbanceView}`}/><figcaption>{({actuator:"Published actuator-disturbance predictions",process:"Published process-disturbance predictions",combined:"Published survival under combined disturbance",impulse:"Published impulse recovery under feedback control",refinement:"Published control-cost comparison; live five-step refitting status is shown above"})[disturbanceView]}</figcaption></figure>}
          {experiment === "mismatch" && <>
            <p>Published median reliable test horizon, capped at 50 steps (ten independent training collections per drag level):</p>
            <table className="research-table"><thead><tr><th>Drag</th><th>DMDc</th><th>Incomplete physics</th><th>Expanded nonlinear</th><th>Corrected physics¹</th></tr></thead><tbody>{[[0,30,50,39.5,50],[0.1,26,27,40,50],[0.5,18,19,40.5,50],[2,12,12,42,50]].map((row)=><tr key={row[0]}>{row.map((value,i)=><td key={i}>{value}</td>)}</tr>)}</tbody></table>
            <p className="caption">¹ Diagnostic only; excluded from validation-based candidate selection. Empirical coverage is finite-sample and is not a deployment guarantee.</p>
            {coverageError && <p role="alert">Validation coverage unavailable: {coverageError}</p>}
            <button className="secondary" onClick={() => loadCoverage().then(setCoverage).catch((e) => setCoverageError(e.message))}>Load validation coverage</button>
            {coverage && <><LinePlot values={coverage.rows.map((row) => Number(row.prefix_coverage))} xValues={coverage.rows.map((row) => Number(row.horizon))} xLabel="Forecast horizon (steps)" yLabel="Prefix coverage"/><p className="caption">Pilot result. The pointwise Wilson lower diagnostic is not a simultaneous coverage guarantee.</p></>}
          </>}
          </div>
      </section></details>}
      {experiment === "eigen" && <details className="published-result-wide"><summary>Published spectral comparison</summary><figure className="published-inline"><img loading="lazy" src={ASSET("spectra_comparison.png")} alt="Published model spectral comparison"/><figcaption>Precomputed eigenvalue comparison from the paper experiments.</figcaption></figure></details>}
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
    <details id="results" className="results results-archive">
      <summary className="results-summary">Browse all published results <small>Precomputed from the paper experiments</small></summary>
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
    </details>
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
            diag(1, 100, 1, 10), R = 0.1. Reference and data-derived gains
            both control the live simulator.
          </p>
        </article>
        <article>
          <h3>Live DMDc workflow</h3>
          <p>
            The live laboratory collects independent feedback-plus-excitation
            trajectories in MuJoCo WebAssembly, fits original joint A/B DMDc by
            truncated SVD in Pyodide, evaluates one-step held-out transitions,
            recursively predicts an untouched evaluation trajectory, and
            fits nonlinear-feature and physics-structured comparators, derives
            an equilibrium LQR gain for each learned model, and applies each
            selected gain to MuJoCo with the original actuator clipping.
          </p>
        </article>
        <article>
          <h3>Current live scope</h3>
          <p>
            The live model is the four-state InvertedPendulum-v5 simulator. It
            does not include affine DMDc or five-step refinement. Rollout
            divergence remains visible in the plotted errors; no model is
            guaranteed to remain stable over long horizons. Published
            comparisons below preserve the paper results and limitations.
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
