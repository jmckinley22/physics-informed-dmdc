import React, { useEffect, useMemo, useState } from "react";
import { useMujocoSimulation } from "./hooks/useMujocoSimulation";
import { experiments, loadCoverage } from "./researchData";
import { ComparisonPlot, EigenvaluePlot, LinePlot } from "./plots";
import "./style.css";

const ASSET = (name) => `${import.meta.env.BASE_URL}assets/${name}`;
const REPOSITORY =
  import.meta.env.VITE_REPOSITORY || "jmckinley22/physics-informed-dmdc";
function runCompute(op, input) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./compute.worker.js", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }) => { worker.terminate(); data.ok ? resolve(data.result) : reject(Error(data.error)); };
    worker.onerror = (event) => { worker.terminate(); reject(Error(event.message || "Compute worker failed")); };
    worker.postMessage({ id: 1, op, input });
  });
}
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
function SimulationWorkspace({ sim, workflow, names, variable, setVariable, safeState }) {
  return (
    <div className="simulation-workspace">
      <aside className="panel simulation-controls">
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
              sim.mode === "stabilized" && sim.controller !== "off"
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
              sim.mode === "stabilized" && sim.controller !== "off"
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
            <option value="learned" disabled={!workflow}>DMDc-derived LQR</option>
            <option value="nonlinear" disabled={!workflow}>Nonlinear-regression LQR</option>
            <option value="structured" disabled={!workflow}>Physics-structured LQR</option>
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
    </div>
  );
}

function Laboratory() {
  const sim = useMujocoSimulation(),
    [variable, setVariable] = useState(1);
  const [experiment, setExperiment] = useState(() => {
    const requested = window.location.hash.replace(/^#experiment-/, "");
    return ["dmd", "prediction", "eigen", "control", "noise", "disturbance", "mismatch"].includes(requested) ? requested : "dmd";
  });
  const [sampleCount, setSampleCount] = useState(600);
  const [seed, setSeed] = useState(17);
  const [workflow, setWorkflow] = useState(null);
  const [predictionStep, setPredictionStep] = useState(0);
  const [forecastHorizon, setForecastHorizon] = useState(50);
  const [playback, setPlayback] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [selectedModels, setSelectedModels] = useState(["dmdc","nonlinear","structured"]);
  const [workflowStatus, setWorkflowStatus] = useState("");
  const [stabilityMode, setStabilityMode] = useState("open");
  const [noiseView, setNoiseView] = useState("measurement");
  const [disturbanceView, setDisturbanceView] = useState("survival");
  const [coverage, setCoverage] = useState(null);
  const [coverageError, setCoverageError] = useState("");
  const [originalDemo, setOriginalDemo] = useState(null);
  const [demoSettings, setDemoSettings] = useState({ snapshots: 8, feedback_gain: 1, excitation: 0.35, seed: 0, x1: 4, x2: 7 });
  const runOriginalDemo = async () => {
    setOriginalDemo(null);
    setWorkflowStatus("Computing the original 2D DMD/DMDc reproduction in Pyodide…");
    try {
      const result = await runCompute("original_2d", { snapshots: demoSettings.snapshots, feedback_gain: demoSettings.feedback_gain, excitation: demoSettings.excitation, seed: demoSettings.seed, initial_state: [demoSettings.x1, demoSettings.x2] });
      setOriginalDemo(result);
      setWorkflowStatus("2D experiment computed from the selected initial condition and seed.");
    } catch (error) { setWorkflowStatus(`2D experiment failed: ${error.message}`); }
  };
  const runIdentification = async () => {
    setWorkflow(null);
    setWorkflowStatus("Collecting independent training and evaluation trajectories in MuJoCo…");
    try {
      const data = await sim.collect({ samples: sampleCount, seed });
      setWorkflowStatus("Fitting SVD DMDc and evaluating recursive rollout in Pyodide…");
      const result = await runCompute("dmdc_workflow", data);
      sim.setLearnedGain("learned", result.controller.K[0]);
      sim.setLearnedGain("nonlinear", result.nonlinear_controller.K[0], result.nonlinear_equilibrium);
      sim.setLearnedGain("structured", result.structured_controller.K[0], result.structured_equilibrium);
      setWorkflow(result);
      setPredictionStep(0);
      setWorkflowStatus(`Fit completed · ${data.train_samples} training and ${data.test_samples} held-out transitions.`);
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
  const safeState = sim.state?.every(Number.isFinite) ? sim.state : null;
  const names = [
    "Cart position (m)",
    "Pole angle (rad)",
    "Cart velocity (m/s)",
    "Pole angular velocity (rad/s)",
  ];
  const publishedId = experiment === "noise" ? (noiseView === "sample" ? "sample-efficiency" : "noise") : ({ prediction: "cartpole-local", control: "control", disturbance: "disturbance", mismatch: "drag" })[experiment];
  const publishedExperiment = experiments.find((item) => item.id === publishedId);
  return (
    <section id="laboratory" className="lab-shell">
      <nav className="experiment-navigation" aria-label="Research experiment">
        {[['dmd', 'DMD / DMDc'], ['prediction', 'Identification / prediction'], ['eigen', 'Eigenvalues / stability'], ['control', 'Closed-loop LQR'], ['noise', 'Noise / sample size'], ['disturbance', 'Disturbances / refinement'], ['mismatch', 'Structural mismatch']].map(([id, label]) =>
          <button id={`experiment-${id}`} key={id} className={experiment === id ? "chosen" : ""} aria-current={experiment === id ? "page" : undefined} onClick={() => { setExperiment(id); history.replaceState(null, "", `#experiment-${id}`); }}>{label}</button>)}
      </nav>
      <div className="lab-heading">
        <h2>{({dmd:"DMD / DMDc",prediction:"Identification / prediction",eigen:"Eigenvalues / stability",control:"Closed-loop LQR",noise:"Noise / sample efficiency",disturbance:"Disturbances / refinement",mismatch:"Structural mismatch"})[experiment]}</h2>
        <p>{({dmd:"A 2D example of closed-loop aliasing, known-input recovery, and the excitation required to identify A and B.",prediction:"Collect independent training and held-out MuJoCo trajectories, then compare recursively rolled model predictions.",eigen:"Compare learned open-loop spectra and equilibrium closed-loop stability diagnostics.",control:"Apply reference and learned feedback laws to the live MuJoCo plant and inspect recovery performance.",noise:"Published observation-noise and sample-size experiments with their reported limitations.",disturbance:"Published process, actuator, and combined disturbance comparisons, including five-step refinement.",mismatch:"Published nonlinear-drag mismatch, validation reliability, and model-selection results."})[experiment]}</p>
      </div>
      <div className={`lab-layout lab-${experiment}`}>
        <aside className="panel controls experiment-controls">
        {experiment === "dmd" ? <>
          <p className="caption">The 2D reproduction separates closed-loop DMD from open-loop identification. Fixed feedback makes joint A/B regressors rank deficient; independent input excitation restores identifiability.</p>
          <label>Snapshots<input type="number" min="3" max="12" value={demoSettings.snapshots} onChange={(e) => setDemoSettings({...demoSettings,snapshots:Math.max(3,Math.min(12,+e.target.value||3))})} /></label>
          <label>Initial x₁<input type="number" step=".1" value={demoSettings.x1} onChange={(e) => setDemoSettings({...demoSettings,x1:+e.target.value||0})} /></label>
          <label>Initial x₂<input type="number" step=".1" value={demoSettings.x2} onChange={(e) => setDemoSettings({...demoSettings,x2:+e.target.value||0})} /></label>
          <label>Feedback gain k<output>{demoSettings.feedback_gain.toFixed(2)}</output><input type="range" min="0" max="1.4" step=".05" value={demoSettings.feedback_gain} onChange={(e) => setDemoSettings({...demoSettings,feedback_gain:+e.target.value})} /></label>
          <label>Independent input excitation<output>{demoSettings.excitation.toFixed(2)}</output><input type="range" min="0" max="1" step=".05" value={demoSettings.excitation} onChange={(e) => setDemoSettings({...demoSettings,excitation:+e.target.value})} /></label>
          <label>Random seed<input type="number" value={demoSettings.seed} onChange={(e) => setDemoSettings({...demoSettings,seed:+e.target.value||0})} /></label>
          <button className="text-button" onClick={runOriginalDemo}>Run 2D DMD / DMDc reproduction</button>
        </> : ["prediction","eigen","control"].includes(experiment) ? <>
          <p className="caption">Collect held-out MuJoCo data, fit the repository’s three model classes, compare recursive predictions, and synthesize learned controllers.</p>
          <label>Transitions to collect<input type="number" min="20" max="5000" step="20" value={sampleCount} onChange={(e) => setSampleCount(Math.max(20, Math.min(5000, +e.target.value || 20)))} /></label>
          <label>Random seed<input type="number" value={seed} onChange={(e) => setSeed(+e.target.value || 0)} /></label>
          {experiment === "prediction" && <>
            <label>Forecast horizon<select aria-label="Forecast horizon" value={forecastHorizon} onChange={(e)=>{setForecastHorizon(+e.target.value);setPredictionStep(0);}}>{[1,5,10,20,50].map(h=><option key={h} value={h}>{h} steps</option>)}</select></label>
            <fieldset className="model-checks"><legend>Models to display</legend>{[["dmdc","Original DMDc"],["nonlinear","Nonlinear features"],["structured","Physics-structured"]].map(([id,label])=><label key={id}><input type="checkbox" checked={selectedModels.includes(id)} onChange={(e)=>setSelectedModels(current=>e.target.checked?[...current,id]:current.filter(x=>x!==id))}/>{label}</label>)}</fieldset>
          </>}
          <button className="text-button" onClick={runIdentification} disabled={sim.status === "running" || sim.status === "initializing"}>{experiment === "prediction" ? "Collect data and compare predictions" : experiment === "eigen" ? "Fit models and analyze stability" : "Fit models and design controllers"}</button>
        </> : experiment === "noise" ? <>
          <p className="caption">Published experiments distinguish training-measurement corruption from the sample-size study. Their full repeated runs remain precomputed.</p>
          <div className="experiment-list"><button className={noiseView==="measurement"?"chosen":""} onClick={()=>setNoiseView("measurement")}>Measurement noise</button><button className={noiseView==="sample"?"chosen":""} onClick={()=>setNoiseView("sample")}>Sample efficiency</button></div>
        </> : experiment === "disturbance" ? <>
          <p className="caption">The disturbance studies are published repeated-run results. Choose a comparison below; the figure and its limitations appear beneath the experiment.</p>
          <label>Published comparison<select aria-label="Disturbance comparison" value={disturbanceView} onChange={(e) => setDisturbanceView(e.target.value)}><option value="survival">Survival and divergence</option><option value="prediction">Prediction error</option><option value="recovery">Impulse recovery</option><option value="cost">Control cost</option></select></label>
        </> : <p className="caption">This experiment uses verified published figures and tables below. Browser refitting is not available for this study.</p>}
        </aside>
        <section className="panel lab-output" aria-label={`${experiment} experiment results`}>
          {workflowStatus && <p className="output-status" role="status">{workflowStatus}</p>}
          {experiment === "dmd" && !originalDemo && !workflowStatus && <p className="lab-prompt">Set the snapshot and excitation parameters, then run the numerical reproduction.</p>}
          {["prediction","eigen"].includes(experiment) && !workflow && !workflowStatus && <p className="lab-prompt">Choose the training size and seed, then run the experiment to view fitted models and predictions.</p>}
          {experiment === "control" && !workflow && !workflowStatus && <p className="lab-prompt">Fit the learned models first. The MuJoCo controls appear here after you run identification.</p>}
          {["noise","disturbance","mismatch"].includes(experiment) && <p className="lab-prompt">Published experiment outputs and their limitations are shown below.</p>}
          {originalDemo && experiment === "dmd" && <div className="dmdc-output">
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
          </div>}
          {workflow && ["prediction","eigen","control"].includes(experiment) && <div className="dmdc-output">
            <h3>{experiment === "eigen" ? "Eigenvalue and stability analysis" : experiment === "control" ? "Learned-model feedback control" : "Live model identification and prediction"}</h3>
            <p>Original DMDc · training RMSE {workflow.model.rmse.toExponential(3)} · held-out one-step RMSE {workflow.held_out.prediction_rmse.toExponential(3)} · normalized one-step RMSE {workflow.dmdc_metrics.normalized_one_step_rmse.toExponential(3)} · recursive held-out RMSE {workflow.rollout_rmse.toExponential(3)} · parameters {workflow.model.parameters} · fit {workflow.model.fit_seconds.toFixed(4)} s</p>
            <p>Snapshot rank {workflow.model.numerical_rank}/{workflow.model.required_rank} · {workflow.model.identifiable ? "A and B identifiable" : "rank deficient; A/B not separately identifiable"} · held-out RMSE {workflow.held_out.prediction_rmse.toExponential(3)}</p>
            <p className={workflow.model.identifiable ? "caption" : "warning"}>{workflow.model.identifiable ? `Augmented rank supports separate A/B recovery (${workflow.model.numerical_rank}/${workflow.model.required_rank}).` : `Rank-deficient snapshots: separate A/B recovery is not identifiable (${workflow.model.numerical_rank}/${workflow.model.required_rank}); displayed coefficients are a truncated-SVD least-squares solution.`}</p>
            {experiment === "eigen" && <>
              <label>Linearization<select aria-label="Eigenvalue mode" value={stabilityMode} onChange={(e)=>setStabilityMode(e.target.value)}><option value="open">Open loop</option><option value="closed">Closed loop · A − BK</option></select></label>
              <EigenvaluePlot series={[
                {name:"DMDc",values:stabilityMode==="open"?workflow.model.eigenvalues:workflow.controller.closed_loop_eigenvalues},
                {name:"Nonlinear features",values:stabilityMode==="open"?workflow.nonlinear.eigenvalues:workflow.nonlinear_controller.closed_loop_eigenvalues},
                {name:"Physics-structured",values:stabilityMode==="open"?workflow.structured.eigenvalues:workflow.structured_controller.closed_loop_eigenvalues},
                {name:"Reference",values:stabilityMode==="open"?workflow.reference.eigenvalues:workflow.reference.controller.closed_loop_eigenvalues},
              ]} closedLoop={stabilityMode==="closed"}/>
              <p className="caption">Equilibrium eigenvalues classify local linear behavior. They do not establish global prediction accuracy.</p>
            </>}
            {experiment === "control" && <p>DMDc LQR · linear closed-loop stable: <b>{workflow.controller.stable ? "yes" : "no"}</b>. Select the learned controller below to apply it to the MuJoCo plant (actions clipped to ±3).</p>}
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
            <h4>Held-out trajectory prediction</h4>
            <label className="prediction-scrubber">Evaluation step {predictionStep} of {forecastHorizon}<input aria-label="Prediction evaluation step" type="range" min="0" max={forecastHorizon} step="1" value={Math.min(predictionStep, forecastHorizon)} onChange={(e) => {setPlayback(false);setPredictionStep(+e.target.value);}} /></label>
            <div className="actions"><button className="secondary" onClick={()=>{if(predictionStep>=forecastHorizon)setPredictionStep(0);setPlayback(!playback);}}>{playback?"Pause":"Play"}</button><button className="secondary" onClick={()=>{setPlayback(false);setPredictionStep(0);}}>Replay</button><label>Speed<select aria-label="Playback speed" value={playbackSpeed} onChange={(e)=>setPlaybackSpeed(+e.target.value)}><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option></select></label></div>
            <div className="prediction-frames">{[
              ["Ground truth", workflow.truth],
              ...(selectedModels.includes("dmdc")?[["Original DMDc",workflow.trajectory]]:[]),
              ...(selectedModels.includes("nonlinear")?[["Nonlinear regression",workflow.nonlinear_trajectory]]:[]),
              ...(selectedModels.includes("structured")?[["Physics-structured",workflow.structured_trajectory]]:[]),
            ].map(([label, path]) => <CartPoleFrame key={label} label={label} state={path[Math.min(predictionStep,path.length-1)] || path.at(-1)} />)}</div>
            {selectedModels.includes("dmdc") && <><ComparisonPlot actual={workflow.truth.slice(0,forecastHorizon+1).map((x) => x[1])} predicted={workflow.trajectory.slice(0,forecastHorizon+1).map((x) => x[1])} label="Pole angle (rad)" /><LinePlot values={workflow.truth.slice(0,forecastHorizon+1).map((x, i) => Math.abs(workflow.trajectory[i][1] - x[1]))} xLabel="Evaluation step" yLabel="Absolute angle error (rad)" /></>}
            {selectedModels.includes("nonlinear") && <><h4>Nonlinear-feature regression</h4><ComparisonPlot actual={workflow.truth.slice(0,forecastHorizon+1).map((x) => x[1])} predicted={workflow.nonlinear_trajectory.slice(0,forecastHorizon+1).map((x) => x[1])} label="Pole angle (rad)" /></>}
            {selectedModels.includes("structured") && <><h4>Physics-structured regression</h4><ComparisonPlot actual={workflow.truth.slice(0,forecastHorizon+1).map((x) => x[1])} predicted={workflow.structured_trajectory.slice(0,forecastHorizon+1).map((x) => x[1])} label="Pole angle (rad)" /></>}
            <p className="caption">State order: cart position, pole angle, cart velocity, pole angular velocity. Held-out trajectories use a disjoint seeded stream. Recursive model rollout starts from the held-out initial state and never receives subsequent ground-truth states.</p>
            <p className="caption">Fit residuals use each model’s fitted targets: DMDc/nonlinear next-state features and physics-structured acceleration. Held-out and rollout RMSE are state-space errors. No state or action normalization is applied.</p>
            <details><summary>Forecast horizons and divergence</summary><p>Normalized endpoint RMSE · DMDc: {JSON.stringify(workflow.dmdc_metrics.normalized_endpoint_rmse)} · nonlinear: {JSON.stringify(workflow.nonlinear_metrics.normalized_endpoint_rmse)} · structured: {JSON.stringify(workflow.structured_metrics.normalized_endpoint_rmse)}</p><p>Numerical forecast failures (threshold 1e6) · DMDc {workflow.dmdc_metrics.numerical_divergence_count}, nonlinear {workflow.nonlinear_metrics.numerical_divergence_count}, structured {workflow.structured_metrics.numerical_divergence_count}. Predicted task-region exits (|angle| &gt; 0.2 rad): {workflow.dmdc_metrics.predicted_task_region_exit ? "DMDc " : ""}{workflow.nonlinear_metrics.predicted_task_region_exit ? "nonlinear " : ""}{workflow.structured_metrics.predicted_task_region_exit ? "structured" : "none"}.</p></details>
            </>}
          </div>}

          {experiment === "control" && <SimulationWorkspace sim={sim} workflow={workflow} names={names} variable={variable} setVariable={setVariable} safeState={safeState} />}
        </section>
      </div>
          {publishedExperiment && <section className="published-result-wide" aria-label="Published finding for this experiment">
          <div className="dmdc-output">
          <h3>Published result · precomputed</h3>
          <p>{publishedExperiment.finding}</p>
          <p><strong>Limitation:</strong> {publishedExperiment.limitation}</p>
          <figure className="published-inline"><img loading="lazy" src={ASSET(publishedExperiment.figure)} alt={`Published precomputed result: ${publishedExperiment.title}`} /><figcaption>{publishedExperiment.title} · paper experiment export, not a newly computed browser result</figcaption></figure>
          {experiment === "mismatch" && <figure className="published-inline"><img loading="lazy" src={ASSET("mismatch_selection.png")} alt="Published validation-based structural mismatch selection comparison"/><figcaption>Validation-based selection; corrected physics is a diagnostic and is excluded from the candidate set.</figcaption></figure>}
          {experiment === "mismatch" && <figure className="published-inline"><img loading="lazy" src={ASSET("mismatch_prediction.png")} alt="Published structural mismatch prediction error comparison"/><figcaption>Refitted models across drag levels; corrected physics is an informed diagnostic reference.</figcaption></figure>}
          {experiment === "disturbance" && <figure className="published-inline"><img loading="lazy" src={ASSET(({survival:"physical_disturbance_survival.png",prediction:"physical_disturbance_prediction.png",recovery:"impulse_recovery.png",cost:"physical_disturbance_control_cost.png"})[disturbanceView])} alt={`Published disturbance comparison: ${disturbanceView}`}/><figcaption>{({survival:"Survival and divergence under physical disturbance",prediction:"Prediction under physical disturbance",recovery:"Impulse recovery under feedback control",cost:"Control cost under physical disturbance"})[disturbanceView]}</figcaption></figure>}
          {experiment === "mismatch" && <>
            <p>Published median reliable test horizon, capped at 50 steps (ten independent training collections per drag level):</p>
            <table className="research-table"><thead><tr><th>Drag</th><th>DMDc</th><th>Incomplete physics</th><th>Expanded nonlinear</th><th>Corrected physics¹</th></tr></thead><tbody>{[[0,30,50,39.5,50],[0.1,26,27,40,50],[0.5,18,19,40.5,50],[2,12,12,42,50]].map((row)=><tr key={row[0]}>{row.map((value,i)=><td key={i}>{value}</td>)}</tr>)}</tbody></table>
            <p className="caption">¹ Diagnostic only; excluded from validation-based candidate selection. Empirical coverage is finite-sample and is not a deployment guarantee.</p>
            {coverageError && <p role="alert">Validation coverage unavailable: {coverageError}</p>}
            <button className="secondary" onClick={() => loadCoverage().then(setCoverage).catch((e) => setCoverageError(e.message))}>Load validation coverage</button>
            {coverage && <><LinePlot values={coverage.rows.map((row) => Number(row.prefix_coverage))} xValues={coverage.rows.map((row) => Number(row.horizon))} xLabel="Forecast horizon (steps)" yLabel="Prefix coverage"/><p className="caption">Pilot result. The pointwise Wilson lower diagnostic is not a simultaneous coverage guarantee.</p></>}
          </>}
          </div>
      </section>}
      {experiment === "eigen" && <section className="published-result-wide"><h3>Published spectral comparison</h3><figure className="published-inline"><img loading="lazy" src={ASSET("spectra_comparison.png")} alt="Published model spectral comparison"/><figcaption>Precomputed eigenvalue comparison from the paper experiments.</figcaption></figure></section>}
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
