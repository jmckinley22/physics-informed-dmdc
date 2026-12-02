import loadMujoco from "@mujoco/mujoco";
import wasmUrl from "@mujoco/mujoco/mujoco.wasm?url&no-inline";

let mujoco;
let model;
let data;
let steps = 0;
let initialized = null;
let controllerGain = null;
let aboveThreshold = false;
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
  return { state: state(), steps, terminated: false };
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
} = {}) {
  if (mode === "research" && Number(disturbance) !== 0)
    throw new Error(
      "External disturbances are unavailable in exact Research mode",
    );
  const before = state();
  const controlled = mode === "stabilized" && controller === "reference";
  const requested = controlled
    ? -controllerGain.K.reduce((sum, gain, i) => sum + gain * before[i], 0)
    : Number(action) || 0;
  const clippedAction = Math.max(-3, Math.min(3, requested));
  data.ctrl[0] = clippedAction;
  const pulse = Number.isFinite(Number(disturbance)) ? Number(disturbance) : 0;
  for (let i = 0; i < frameSkip; i++) {
    data.qfrc_applied[0] = pulse;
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
    else if (message.op === "set-state")
      self.postMessage({ id: message.id, result: reset(message.state) });
    else if (message.op === "step")
      self.postMessage({ id: message.id, result: stepOnce(message) });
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
