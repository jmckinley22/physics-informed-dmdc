import loadMujoco from "@mujoco/mujoco";
import wasmUrl from "@mujoco/mujoco/mujoco.wasm?url&no-inline";

let mujoco;
let model;
let data;
let steps = 0;
let initialized = null;
let controllerGain = null;
let aboveThreshold = false;
let randomControlState = 195911;
let sensorNoiseState = 845237;
const frameSkip = 2;
const maxSteps = 1000;
const initialState = [
  0.0027392337464290863, -0.004604265724722594, -0.009180529521276107,
  -0.009669447289429419,
];
const Q = [
  [1, 0, 0, 0],
  [0, 100, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 10],
];
const R = 0.1;
const epsilon = 1e-5;

const transpose = (a) => a[0].map((_, j) => a.map((row) => row[j]));
const multiply = (a, b) =>
  a.map((row) =>
    b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)),
  );
const subtract = (a, b) => a.map((row, i) => row.map((v, j) => v - b[i][j]));
const maxDifference = (a, b) =>
  Math.max(...a.flatMap((row, i) => row.map((v, j) => Math.abs(v - b[i][j]))));

function reset(initial = initialState) {
  data.qpos.set(initial.slice(0, 2));
  data.qvel.set(initial.slice(2, 4));
  data.ctrl[0] = 0;
  data.qfrc_applied.fill(0);
  steps = 0;
  mujoco.mj_forward(model, data);
  aboveThreshold = Number.isFinite(initial[1]) && Math.abs(initial[1]) > 0.2;
  randomControlState = 195911;
  sensorNoiseState = 845237;
  return { state: state(), steps, terminated: false };
}
function uniform(stateName) {
  if (stateName === "control") randomControlState = (1664525 * randomControlState + 1013904223) >>> 0;
  else sensorNoiseState = (1664525 * sensorNoiseState + 1013904223) >>> 0;
  return (stateName === "control" ? randomControlState : sensorNoiseState) / 4294967296;
}
function normalSensor() {
  return Math.sqrt(-2 * Math.log(Math.max(uniform("sensor"), 1e-12))) * Math.cos(2 * Math.PI * uniform("sensor"));
}
function state() {
  return [...Array.from(data.qpos), ...Array.from(data.qvel)];
}
function transition(initial, input) {
  reset(initial);
  data.ctrl[0] = input;
  for (let i = 0; i < frameSkip; i++) mujoco.mj_step(model, data);
  return state();
}
function linearizeAtUpright() {
  const equilibrium = [0, 0, 0, 0];
  const A = Array.from({ length: 4 }, () => Array(4).fill(0));
  const B = Array.from({ length: 4 }, () => [0]);
  for (let column = 0; column < 4; column++) {
    const plus = [...equilibrium];
    const minus = [...equilibrium];
    plus[column] += epsilon;
    minus[column] -= epsilon;
    const fPlus = transition(plus, 0);
    const fMinus = transition(minus, 0);
    for (let row = 0; row < 4; row++)
      A[row][column] = (fPlus[row] - fMinus[row]) / (2 * epsilon);
  }
  const fPlus = transition(equilibrium, epsilon);
  const fMinus = transition(equilibrium, -epsilon);
  for (let row = 0; row < 4; row++)
    B[row][0] = (fPlus[row] - fMinus[row]) / (2 * epsilon);
  reset();
  return { A, B };
}
function designReferenceLqr() {
  const { A, B } = linearizeAtUpright();
  const At = transpose(A);
  const Bt = transpose(B);
  let P = Q.map((row) => [...row]);
  let K;
  for (let iteration = 0; iteration < 10000; iteration++) {
    const PB = multiply(P, B);
    const denominator = R + multiply(Bt, PB)[0][0];
    K = multiply(multiply(Bt, P), A).map((row) =>
      row.map((v) => v / denominator),
    );
    const next = subtract(
      Q.map((row, i) =>
        row.map(
          (v, j) =>
            v +
            multiply(multiply(At, P), A)[i][j] -
            multiply(multiply(At, PB), K)[i][j],
        ),
      ),
      Array.from({ length: 4 }, () => Array(4).fill(0)),
    );
    if (maxDifference(next, P) < 1e-11) {
      P = next;
      break;
    }
    P = next;
  }
  if (!K?.flat().every(Number.isFinite))
    throw new Error("Reference LQR design did not converge");
  return { A, B, K: K[0] };
}
async function initialize() {
  if (initialized) return initialized;
  initialized = initializeOnce();
  try {
    return await initialized;
  } catch (error) {
    initialized = null;
    throw error;
  }
}
async function initializeOnce() {
  if (!mujoco)
    mujoco = await loadMujoco({
      locateFile: (name) => (name.endsWith(".wasm") ? wasmUrl : name),
    });
  if (!model) {
    const response = await fetch(
      `${import.meta.env.BASE_URL}assets/inverted_pendulum.xml`,
    );
    if (!response.ok)
      throw new Error(`MuJoCo model fetch failed (${response.status})`);
    model = mujoco.MjModel.from_xml_string(await response.text());
    data = new mujoco.MjData(model);
  }
  reset();
  controllerGain = designReferenceLqr();
  return {
    version: "MuJoCo 3.17.0 WASM",
    integrator: "RK4",
    timestep: model.opt.timestep,
    frame_skip: frameSkip,
    control_dt: model.opt.timestep * frameSkip,
    nq: model.nq,
    nv: model.nv,
    nu: model.nu,
    action_range: Array.from(model.actuator_ctrlrange),
    state_order: [
      "cart position",
      "pole angle",
      "cart velocity",
      "pole angular velocity",
    ],
    state: state(),
    steps,
    controller: "Physics-reference LQR",
    gain: controllerGain.K,
  };
}
function stepOnce({
  mode = "research",
  action = 0,
  controller = "reference",
  disturbance = 0,
  disturbance_type = "process",
  gain = null,
  sensor_noise = 0,
} = {}) {
  if (mode === "research" && Number(disturbance) !== 0)
    throw new Error(
      "External disturbances are unavailable in exact Research mode",
    );
  const before = state();
  const observation = sensor_noise > 0 ? before.map((v) => v + Number(sensor_noise) * normalSensor()) : before;
  const learnedControllers = ["learned", "nonlinear", "structured", "refined"];
  const controlled = mode === "stabilized" && ["reference", ...learnedControllers].includes(controller);
  const activeController = learnedControllers.includes(controller) && Array.isArray(gain?.K)
    ? gain
    : { K: controllerGain.K, x0: [0, 0, 0, 0], u0: 0 };
  const requested = controlled
    ? (activeController.u0 || 0) - activeController.K.reduce((sum, coefficient, i) => sum + coefficient * (observation[i] - (activeController.x0?.[i] || 0)), 0)
    : controller === "random" ? -3 + 6 * uniform("control") : controller === "zero" ? 0 : Number(action) || 0;
  const pulse = Number.isFinite(Number(disturbance)) ? Number(disturbance) : 0;
  const actuatorPulse = disturbance_type === "actuator" || disturbance_type === "combined" ? pulse : 0;
  const clippedAction = Math.max(-3, Math.min(3, requested + actuatorPulse));
  data.ctrl[0] = clippedAction;
  const impulse = disturbance_type === "impulse" ? pulse : 0;
  if (impulse) data.qvel[1] += impulse;
  const processPulse = disturbance_type === "process" || disturbance_type === "combined" ? pulse : 0;
  for (let i = 0; i < frameSkip; i++) {
    data.qfrc_applied[0] = processPulse;
    mujoco.mj_step(model, data);
  }
  data.qfrc_applied.fill(0);
  steps++;
  const current = state();
  const finite = current.every(Number.isFinite);
  const outsideTaskThreshold = finite && Math.abs(current[1]) > 0.2;
  const thresholdCrossed = finite && outsideTaskThreshold && !aboveThreshold;
  const thresholdRecovered = finite && !outsideTaskThreshold && aboveThreshold;
  aboveThreshold = finite && outsideTaskThreshold;
  const terminated = !finite || (mode === "research" && outsideTaskThreshold);
  const truncated = mode === "research" && steps >= maxSteps && !terminated;
  return {
    state: current,
    steps,
    action: clippedAction,
    disturbance: pulse,
    terminated,
    truncated,
    reward: mode === "research" ? (terminated ? 0 : 1) : null,
    thresholdCrossed,
    thresholdRecovered,
    terminationReason: !finite
      ? "State became nonfinite"
      : outsideTaskThreshold
        ? "Pole angle exceeded ±0.2 rad"
        : null,
  };
}

// Browser training data uses the same MuJoCo transition and feedback law as
// the live simulator. Excitation is added after feedback and clipped by the
// actuator bounds. Train/evaluation trajectories use disjoint RNG streams.
function collectTransitions({ samples = 500, seed = 0, split = 0.8, excitation = 0.7, feedback_gain = 1, initial_condition = null } = {}) {
  const count = Math.max(20, Math.min(5000, Math.floor(samples)));
  const trainCount = Math.floor(count * split);
  const rngFor = (initialSeed) => {
    let s = (initialSeed >>> 0) || 1;
    return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; };
  };
  const collect = (n, streamSeed, continuous = false) => {
    const rng = rngFor(streamSeed);
    const uniform = (lo, hi) => lo + (hi - lo) * rng();
    const X = [], Xn = [], U = [], episode_ids = [], episode_steps = [];
    let x = Array.isArray(initial_condition) && initial_condition.length === 4
      ? initial_condition.map(Number)
      : [uniform(-0.25, 0.25), uniform(-0.16, 0.16), uniform(-0.3, 0.3), uniform(-0.25, 0.25)];
    reset(x);
    for (let i = 0; i < n; i++) {
      if (!continuous && i > 0 && i % 250 === 0) {
        x = [uniform(-0.25, 0.25), uniform(-0.16, 0.16), uniform(-0.3, 0.3), uniform(-0.25, 0.25)];
        reset(x);
      }
      const before = state();
      const feedback = -Number(feedback_gain) * controllerGain.K.reduce((sum, gain, j) => sum + gain * before[j], 0);
      const input = Math.max(-3, Math.min(3, feedback + uniform(-Number(excitation), Number(excitation))));
      const after = stepOnce({ mode: "free", controller: "off", action: input }).state;
      X.push(before); U.push([input]); Xn.push(after); x = after;
      episode_ids.push(continuous ? 0 : Math.floor(i / 250));
      episode_steps.push(continuous ? i : i % 250);
    }
    const columns = (rows) => rows.length ? rows[0].map((_, j) => rows.map((row) => row[j])) : [];
    return { X: columns(X), Xn: columns(Xn), U: columns(U), episode_ids, episode_steps };
  };
  const train = collect(trainCount, Number(seed) >>> 0);
  const testCount = Math.max(200, count - trainCount);
  const test = collect(testCount, (Number(seed) + 0x9e3779b9) >>> 0, true);
  reset();
  return { train, test, samples: count, train_samples: trainCount, test_samples: testCount,
    state_order: ["cart position", "pole angle", "cart velocity", "pole angular velocity"],
    control_dt: model.opt.timestep * frameSkip, dt: model.opt.timestep * frameSkip,
    reference_A: controllerGain.A, reference_B: controllerGain.B,
    excitation: `independent uniform action perturbation ±${Number(excitation)} added to scaled reference LQR`,
    feedback_gain: Number(feedback_gain) };
}
let queue = Promise.resolve();
self.onmessage = ({ data: message }) => {
  queue = queue
    .then(() => handleMessage(message))
    .catch((error) =>
      self.postMessage({
        id: message.id,
        error: error.message || String(error),
      }),
    );
};
async function handleMessage(message) {
  try {
    if (message.op === "init")
      self.postMessage({ id: message.id, result: await initialize() });
    else if (message.op === "reset")
      self.postMessage({ id: message.id, result: reset(message.initial) });
    else if (message.op === "state")
      self.postMessage({ id: message.id, result: { state: state(), steps } });
    else if (message.op === "set-state")
      self.postMessage({ id: message.id, result: reset(message.state) });
    else if (message.op === "step")
      self.postMessage({ id: message.id, result: stepOnce(message) });
    else if (message.op === "collect")
      self.postMessage({ id: message.id, result: collectTransitions(message) });
    else if (message.op === "advance") {
      const count = Math.max(1, Math.min(100, Math.floor(message.count || 1)));
      const samples = [];
      let result;
      for (let i = 0; i < count; i++) {
        result = stepOnce({
          ...message,
          disturbance: i === 0 ? message.disturbance : 0,
        });
        samples.push(result);
        if (result.terminated || result.truncated) break;
      }
      self.postMessage({ id: message.id, result: { ...result, samples } });
    }
  } catch (error) {
    self.postMessage({ id: message.id, error: error.message || String(error) });
  }
}
