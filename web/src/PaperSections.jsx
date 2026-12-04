import { useEffect, useState } from "react";
import { runCompute } from "./computeClient";
import { EigenvaluePlot } from "./plots";
import { loadPublished } from "./researchData";
import paper from "./paperResults.json";

const ASSET = (name) => `${import.meta.env.BASE_URL}assets/${name}`;
const modelNames = {
  "Original DMDc": "Original DMDc",
  "Nonlinear features": "Direct nonlinear regression",
  "Physics-informed": "Physics-structured regression",
  "Physics-reference LQR": "Simulator-reference LQR",
};
const spectrum = (matrix) => matrix.map((row, i) => ({ real: row[i], imag: 0 }));
const nativeSpectrum = [
  { name: "Open-loop truth", values: spectrum(paper.synthetic.known_B_A), color: "#1a2e44" },
  { name: "Ordinary DMD", values: spectrum(paper.synthetic.closed_loop_A) },
  { name: "Known-B DMDc", values: spectrum(paper.synthetic.known_B_A), color: "#257959" },
];
const browserDefaults = { snapshots: 8, feedback_gain: 1, excitation: 0.35, seed: 0, x1: 4, x2: 7 };
const browserOptions = [
  ["snapshots", "Snapshot count", 3, 12, 1], ["feedback_gain", "Feedback gain", 0, 1.4, 0.05],
  ["excitation", "Input excitation", 0, 1, 0.05], ["seed", "Seed", 0, undefined, 1],
  ["x1", "Initial x₁", undefined, undefined, 0.1], ["x2", "Initial x₂", undefined, undefined, 0.1],
];
const diagonal = (matrix) => `diag(${matrix.map((row, i) => row[i]).join(", ")})`;
const scientific = (value) => value.toExponential(2).replace("e-", " × 10⁻").replace(/10⁻(\d+)$/, (_, n) => "10⁻" + [...n].map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]).join(""));

export function DmdFoundation() {
  const [selected, setSelected] = useState("Ordinary DMD");
  const [settings, setSettings] = useState(browserDefaults);
  const [live, setLive] = useState(null);
  const [status, setStatus] = useState("");
  const [running, setRunning] = useState(false);
  const validSettings = browserOptions.every(([key, , min, max, increment]) => {
    const value = Number(settings[key]);
    return settings[key] !== "" && Number.isFinite(value)
      && value >= (min ?? -Infinity) && value <= (max ?? Infinity)
      && (increment !== 1 || Number.isInteger(value));
  });
  const run = async () => {
    setRunning(true);
    setLive(null);
    setStatus("Computing the two-state example…");
    try {
      const { x1, x2, ...protocol } = Object.fromEntries(Object.entries(settings).map(([key, value]) => [key, Number(value)]));
      setLive(await runCompute("original_2d", { ...protocol, initial_state: [x1, x2] }));
      setStatus("2D experiment computed from browser-generated snapshots.");
    } catch (error) {
      setStatus(`2D experiment failed: ${error.message}`);
    } finally {
      setRunning(false);
    }
  };
  const selectedSpectrum = nativeSpectrum.find((item) => item.name === selected);
  const visible = selected === "Open-loop truth" ? [selectedSpectrum] : [nativeSpectrum[0], selectedSpectrum];

  return <div className="paper-section">
    <div className="section-heading">
      <p className="study-kicker">Paper Section 2</p>
      <h2>DMD &amp; DMDc</h2>
      <p className="section-question">How much of the dynamics can the snapshots reveal?</p>
    </div>
    <div className="formula-pair">
      <article><h3>Dynamic mode decomposition</h3><p className="physics-equation">xₖ₊₁ = Axₖ</p><p>Pair current states in <b>X</b> with their successors in <b>X′</b>. DMD fits <b>A</b> by least squares across the snapshot columns. <a href="https://doi.org/10.3934/jcd.2014.1.391">Tu et al. (2014)</a></p></article>
      <article><h3>Dynamic mode decomposition with control</h3><p className="physics-equation">xₖ₊₁ = Axₖ + Buₖ</p><p>Stack recorded inputs <b>U</b> below <b>X</b> to form <b>Ω</b>. The regression <b>[Â B̂] = X′Ω†</b> estimates the state and input effects together. <a href="https://doi.org/10.1137/15M1013857">Proctor et al. (2016)</a></p></article>
    </div>
    <details className="technical-details">
      <summary>Snapshots, SVD, and the pseudoinverse</summary>
      <p>For N transitions, X = [x₀, …, x<sub>N−1</sub>], X′ = [x₁, …, x<sub>N</sub>], U = [u₀, …, u<sub>N−1</sub>], and Ω = [X; U]. Minimizing ‖X′ − AX‖²<sub>F</sub> gives Â = X′X†. The Moore–Penrose pseudoinverse projects fitted outputs onto the row space and gives the minimum-norm fit when the solution is nonunique.</p>
      <p>With X = LΣVᵀ, invert the retained singular values to obtain VᵣΣᵣ⁻¹Lᵣᵀ. Small singular values amplify sensitivity. The mechanical fits retain numerically nonzero directions. A compressed operator evolves an approximate model in retained coordinates. Discrete eigenvalues inside the unit circle decay, and eigenvalues outside it grow.</p>
      <p>Full row rank of Ω gives unique joint least squares. Under fixed feedback U = −KX, the input rows add no independent directions. Only A − BK acts on the measured state span. With B known, fitting X′ − BU against X recovers A on that span.</p>
    </details>
    <section className="spectrum-study" aria-labelledby="proctor-heading">
      <div>
        <p className="study-kicker">Saved Python reproduction</p>
        <h3 id="proctor-heading">Proctor et al.’s two-state system</h3>
        <p>Open-loop A = {diagonal(paper.synthetic.known_B_A)} and B = [1, 0]ᵀ. With u = −x₁, ordinary DMD identifies the closed-loop spectrum 0.5 and 0.1. Known-B DMDc recovers the open-loop spectrum 1.5 and 0.1.</p>
        <dl className="matrix-display">{nativeSpectrum.map(({ name }, index) => <div key={name}><dt>{name}</dt><dd>{diagonal(index === 1 ? paper.synthetic.closed_loop_A : paper.synthetic.known_B_A)}</dd></div>)}</dl>
        <p className="caption">The fixed-feedback augmented matrix has rank 2 of 3. <a href="https://doi.org/10.1137/15M1013857">Proctor et al. (2016), §4.1</a> · <a href={ASSET("paper_eigenvalues.png")} download>Download Figure 1</a></p>
      </div>
      <div>
        <div className="metric-choice" role="group" aria-label="Eigenvalue series">
          {nativeSpectrum.map(({ name }) => <button type="button" key={name} aria-pressed={selected === name} onClick={() => setSelected(name)}>{name}</button>)}
        </div>
        <EigenvaluePlot series={visible} />
      </div>
    </section>
    <div className="two-state-browser">
      <button className="quiet-button" onClick={run} disabled={running || !validSettings}>Run browser two-state example</button>
      <details className="technical-details">
        <summary>Two-state example settings</summary>
        <div className="live-controls">
          {browserOptions.map(([key, label, min, max, step]) => <label key={key}>{label}
            <input type="number" min={min} max={max} step={step} value={settings[key]} disabled={running}
              onChange={(event) => {
                setSettings({ ...settings, [key]: event.target.value });
                setLive(null);
                setStatus("");
              }} />
          </label>)}
        </div>
      </details>
      {!validSettings && <p role="alert">Enter a valid value for each two-state setting.</p>}
      {status && <p role="status">{status}</p>}
      {live && <div className="browser-verification">
        <h4>Browser verification on the one-input Proctor system</h4>
        <p>Fixed feedback: augmented numerical rank {live.joint_fixed.rank}/{live.joint_fixed.required_rank}. Independent excitation: rank {live.joint_excited.rank}/{live.joint_excited.required_rank}.</p>
        <EigenvaluePlot series={[
          { name: "Ordinary DMD", values: live.ordinary.eigenvalues },
          { name: "Known-B DMDc", values: live.known_B.eigenvalues },
          { name: "Joint excited DMDc", values: live.joint_excited.eigenvalues },
        ]} />
      </div>}
    </div>
    <div className="separate-verification">
      <h3>Joint identification with independent excitation</h3>
      <p>A separate native Python check uses a different two-state, two-input system. Independent excitation gives full augmented rank. Saved Frobenius errors are <strong>‖Â − A‖<sub>F</sub> = {scientific(paper.synthetic.joint_A_error)}</strong> and <strong>‖B̂ − B‖<sub>F</sub> = {scientific(paper.synthetic.joint_B_error)}</strong>.</p>
    </div>
  </div>;
}

export const predictionPresets = {
  cartpole: { label: "CartPole recursive prediction", environment: "InvertedPendulum-v5", regime: "local", figure: "cartpole_local_trajectory_prediction.png", number: 3 },
  pendulum: { label: "Broad Pendulum motion", environment: "Pendulum-v1", regime: "broad", figure: "pendulum_broad_trajectory_prediction.png", number: 2 },
};

export function PredictionEvidence({ preset }) {
  const [rows, setRows] = useState([]);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    loadPublished().then(({ metrics }) => { if (active) setRows(metrics); })
      .catch((cause) => { if (active) setError(cause.message); });
    return () => { active = false; };
  }, []);
  const selected = predictionPresets[preset];
  const filtered = rows.filter((row) => row.environment === selected.environment && row.regime === selected.regime);
  const number = (value, digits) => value < 0.00001 ? value.toExponential(2) : value.toFixed(digits);

  return <section className="paper-evidence" aria-labelledby="nominal-heading">
    <div>
      <p className="study-kicker">Published nominal predictions · native Python experiments</p>
      <h3 id="nominal-heading">{selected.label}</h3>
      {preset === "pendulum"
        ? <p>The structured model matches the nonlinear acceleration and semi-implicit update. It clips torque requests to the simulator’s limit. The two direct regressions use the broad-motion requests as logged, so the comparison includes actuator clipping.</p>
        : <p>Structure gives the lowest pooled one-step error. Direct nonlinear regression gives the lowest 50-step endpoint error, yet leaves the task’s ±0.2 rad angle region in 39 of 40 forecasts. All 40 reach the evaluation horizon without numerical divergence for each model.</p>}
      <p className="caption">Open-loop forecasts advance learned models using recorded inputs. <a href={preset === "pendulum" ? "https://gymnasium.farama.org/v1.2.0/environments/classic_control/pendulum/" : "https://gymnasium.farama.org/v1.2.0/environments/mujoco/inverted_pendulum/"}>Farama Foundation (2025), Gymnasium 1.2.0</a></p>
      {error && <p role="alert">{error}</p>}
      {filtered.length > 0 && <div className="table-scroll"><table className="research-table paper-metrics">
        <thead><tr><th scope="col">Model</th><th scope="col">Raw one-step RMSE</th><th scope="col">Normalized one-step RMSE</th><th scope="col">Pooled rollout RMSE</th><th scope="col">50-step endpoint RMSE</th></tr></thead>
        <tbody>{filtered.map((row) => <tr key={row.model}><th scope="row">{modelNames[row.model]}</th><td>{number(row.one_step_rmse, 5)}</td><td>{number(row.normalized_one_step_rmse, 5)}</td><td>{number(row.multi_step_rmse, 3)}</td><td>{number(row.normalized_rmse_at_50_steps, 3)}</td></tr>)}</tbody>
      </table></div>}
      <p className="caption">One-step scores pool held-out transitions. The normalized scores scale errors by the training-state RMS. Rollout scores pool steps within the horizon; endpoint scores use only step 50.</p>
    </div>
    <figure><a href={ASSET(selected.figure)} download><img src={ASSET(selected.figure)} alt={`Paper Figure ${selected.number}: ${selected.label}`} /></a><figcaption>Figure {selected.number} · Representative saved forecast</figcaption></figure>
  </section>;
}

export function ControlEvidence() {
  return <section className="paper-evidence" aria-labelledby="control-evidence-heading">
    <div>
      <p className="study-kicker">Paper Section 4 · native Python experiments</p>
      <h2 id="control-evidence-heading">Optimal Control</h2>
      <p>LQR uses a local model to balance upright regulation against actuator effort. The stabilizing Riccati solution <i>P</i> gives the gain <i>K</i>. <a href="https://books.google.com/books/about/Optimal_Control.html?id=LgUqAQAAMAAJ">Anderson and Moore (1990)</a></p>
      <div className="lqr-equations" aria-label="LQR objective, gain, and closed-loop dynamics">
        <div><span>Objective</span><math aria-label="J equals the sum from k equals zero to infinity of x k transpose Q x k plus u k transpose R u k">
          <mi>J</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>0</mn></mrow><mo>∞</mo></munderover>
          <mo>(</mo><msup><msub><mi>x</mi><mi>k</mi></msub><mi>T</mi></msup><mi>Q</mi><msub><mi>x</mi><mi>k</mi></msub><mo>+</mo><msup><msub><mi>u</mi><mi>k</mi></msub><mi>T</mi></msup><mi>R</mi><msub><mi>u</mi><mi>k</mi></msub><mo>)</mo>
        </math></div>
        <div><span>Gain</span><math aria-label="K equals R plus B transpose P B, inverted, times B transpose P A">
          <mi>K</mi><mo>=</mo><msup><mrow><mo>(</mo><mi>R</mi><mo>+</mo><msup><mi>B</mi><mi>T</mi></msup><mi>P</mi><mi>B</mi><mo>)</mo></mrow><mrow><mo>−</mo><mn>1</mn></mrow></msup><msup><mi>B</mi><mi>T</mi></msup><mi>P</mi><mi>A</mi>
        </math></div>
        <div><span>Closed loop</span><math aria-label="Under u k equals minus K x k, x k plus one equals A minus B K times x k">
          <msub><mi>u</mi><mi>k</mi></msub><mo>=</mo><mo>−</mo><mi>K</mi><msub><mi>x</mi><mi>k</mi></msub><mo>,</mo>
          <msub><mi>x</mi><mrow><mi>k</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mo>(</mo><mi>A</mi><mo>−</mo><mi>B</mi><mi>K</mi><mo>)</mo><msub><mi>x</mi><mi>k</mi></msub>
        </math></div>
      </div>
      <p>Each live controller applies its command to a physical simulator instance and reads the next measured state. In Predict Motion, open-loop forecasts recursively advance the learned models.</p>
      <table className="condition-table control-costs">
        <caption>CartPole mean per-step quadratic cost · {paper.control.trial_count} matched trials</caption>
        <thead><tr><th scope="col">Controller</th><th scope="col">Cost</th></tr></thead>
        <tbody>{Object.entries(paper.control.mean_cost).map(([name, cost]) => <tr key={name}><th scope="row">{modelNames[name]}</th><td>{cost.toFixed(5)}</td></tr>)}</tbody>
      </table>
      <p className="caption">Costs include state and action penalties. Local stability under the tested actuator bounds gives no global guarantee.</p>
    </div>
    <figure><a href={ASSET("cartpole_lqr.png")} download><img src={ASSET("cartpole_lqr.png")} alt="CartPole pole-angle stabilization and mean quadratic cost across matched trials" /></a><figcaption>Figure 4 · Saved stabilization trajectories and controller costs</figcaption></figure>
  </section>;
}
