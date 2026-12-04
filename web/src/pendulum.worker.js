// Pendulum-v1 update from Gymnasium v1.2.0 (see public/THIRD_PARTY_NOTICES.txt).
// State is unwrapped [theta, theta_dot]; the environment returns angle features,
// but the research model convention uses the locally unwrapped angle.
const DT = 0.05;
const MASS = 1;
const LENGTH = 1;
const GRAVITY = 10;
const MAX_TORQUE = 2;
const MAX_SPEED = 8;
const MAX_EPISODE_STEPS = 200;

let theta = 0;
let omega = 0;
let steps = 0;
let initialState = [0, 0];
let randomState = 1;
let sensorState = 1;
let nonlinearDrag = 0;

const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const angleNormalize = (x) => ((x + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
const state = () => [angleNormalize(theta), omega];
function nextRandom(which) {
  if (which === "sensor") sensorState = (1664525 * sensorState + 1013904223) >>> 0;
  else randomState = (1664525 * randomState + 1013904223) >>> 0;
  return (which === "sensor" ? sensorState : randomState) / 4294967296;
}
function gaussianSensor() {
  return Math.sqrt(-2 * Math.log(Math.max(nextRandom("sensor"), 1e-12))) * Math.cos(2 * Math.PI * nextRandom("sensor"));
}
function initial(seed = 0) {
  randomState = (Number(seed) >>> 0) || 1;
  sensorState = ((Number(seed) + 0x9e3779b9) >>> 0) || 1;
  theta = initialState[0]; omega = initialState[1]; steps = 0;
}
function reset(value = initialState, seed = 0) {
  if (Array.isArray(value)) initialState = [Number(value[0]) || 0, Number(value[1]) || 0];
  initial(seed);
  return { state: state(), steps, terminated: false, truncated: false };
}
function transition(x, u, drag = nonlinearDrag, processTorque = 0) {
  const angle = Number(x[0]), velocity = Number(x[1]);
  const torque = clip(Number(u) || 0, -MAX_TORQUE, MAX_TORQUE) + (Number(processTorque) || 0);
  // Gymnasium Pendulum-v1: semi-implicit Euler, then angle advances using
  // the clipped next velocity. The nominal plant has zero quadratic drag.
  const acceleration = -3 * GRAVITY / (2 * LENGTH) * Math.sin(angle + Math.PI)
    + 3 * torque / (MASS * LENGTH * LENGTH) - drag * velocity * Math.abs(velocity);
  const nextOmega = clip(velocity + acceleration * DT, -MAX_SPEED, MAX_SPEED);
  return [angle + nextOmega * DT, nextOmega];
}
function linearization() {
  const x = [0, 0], eps = 1e-6;
  const A = Array.from({ length: 2 }, () => Array(2).fill(0));
  const B = Array.from({ length: 2 }, () => [0]);
  for (let j = 0; j < 2; j++) {
    const plus = [...x], minus = [...x]; plus[j] += eps; minus[j] -= eps;
    const yp = transition(plus, 0), ym = transition(minus, 0);
    for (let i = 0; i < 2; i++) A[i][j] = (yp[i] - ym[i]) / (2 * eps);
  }
  const yp = transition(x, eps), ym = transition(x, -eps);
  for (let i = 0; i < 2; i++) B[i][0] = (yp[i] - ym[i]) / (2 * eps);
  return { A, B };
}
function initialize(drag = 0) {
  nonlinearDrag = Math.max(0, Number(drag) || 0);
  reset(initialState, 0);
  const lin = linearization();
  return {
    environment: "Pendulum-v1", version: "Gymnasium Pendulum-v1 dynamics",
    integrator: "semi-implicit Euler", timestep: DT, frame_skip: 1,
    control_dt: DT, action_range: [-MAX_TORQUE, MAX_TORQUE],
    disturbance_range: [-MAX_TORQUE, MAX_TORQUE], state_order: ["angle", "angular velocity"],
    state: state(), steps, max_episode_steps: MAX_EPISODE_STEPS, linearization: lin,
  };
}
function stepOnce({ mode = "free", action = 0, controller = "off", disturbance = 0,
  disturbance_type = "process", gain = null, sensor_noise = 0 } = {}) {
  const before = state();
  const observed = sensor_noise > 0 ? before.map((v) => v + Number(sensor_noise) * gaussianSensor()) : before;
  const gainK = Array.isArray(gain?.K) ? gain.K : null;
  const equilibrium = Array.isArray(gain?.x0) ? gain.x0 : [0, 0];
  const feedback = controller === "reference" || ["learned", "nonlinear", "structured", "refined"].includes(controller);
  const requested = feedback && gainK
    ? (gain.u0 || 0) - gainK.reduce((sum, k, i) => sum + k * (observed[i] - equilibrium[i]), 0)
    : controller === "random" ? -MAX_TORQUE + 2 * MAX_TORQUE * nextRandom("control")
      : controller === "zero" ? 0 : Number(action) || 0;
  const pulse = Number(disturbance) || 0;
  const actuatorPulse = disturbance_type === "actuator" || disturbance_type === "combined" ? pulse : 0;
  const processPulse = disturbance_type === "process" || disturbance_type === "combined" ? pulse : 0;
  const impulse = disturbance_type === "impulse" ? pulse : 0;
  const total = requested + actuatorPulse;
  const applied = clip(total, -MAX_TORQUE, MAX_TORQUE);
  [theta, omega] = transition([before[0], before[1] + impulse], applied, nonlinearDrag, processPulse);
  steps++;
  const angle = angleNormalize(theta);
  const reward = -(angle * angle + 0.1 * omega * omega + 0.001 * applied * applied);
  const truncated = mode === "research" && steps >= MAX_EPISODE_STEPS;
  return { state: state(), steps, action: applied, disturbance: pulse,
    terminated: false, truncated, reward, terminationReason: null,
    angle: angleNormalize(theta), thresholdCrossed: false, thresholdRecovered: false,
    saturated: Math.abs(applied) >= MAX_TORQUE - 1e-8 };
}

// Collection follows the source local/broad Pendulum protocol: local feedback
// plus independent torque excitation, or broad uniform actuator excitation.
function collectTransitions({ samples = 600, seed = 0, split = 0.8, regime = "local",
  excitation = 1.5, feedback_gain = 1, initial_condition = null, drag = nonlinearDrag, train_drag = null } = {}) {
  nonlinearDrag = Math.max(0, Number(drag) || 0);
  const trainingDrag = train_drag == null ? nonlinearDrag : Math.max(0, Number(train_drag) || 0);
  const count = Math.max(20, Math.min(5000, Math.floor(samples)));
  const trainCount = Math.floor(count * split);
  const rngFor = (value) => { let s = (Number(value) >>> 0) || 1; return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; }; };
  const collect = (n, streamSeed, sequential = false, episodeDrag = nonlinearDrag) => {
    const rng = rngFor(streamSeed), uniform = (a, b) => a + (b - a) * rng();
    const X = [], Xn = [], U = [], episode_ids = [], episode_steps = [];
    let x = initial_condition?.length === 2 ? [...initial_condition] : regime === "local"
      ? [uniform(-0.18, 0.18), uniform(-0.8, 0.8)]
      : [uniform(-Math.PI, Math.PI), uniform(-2, 2)];
    for (let i = 0; i < n; i++) {
      if (!sequential && i > 0 && i % MAX_EPISODE_STEPS === 0) {
        x = regime === "local" ? [uniform(-0.18, 0.18), uniform(-0.8, 0.8)]
          : [uniform(-Math.PI, Math.PI), uniform(-2, 2)];
      }
      const before = [angleNormalize(x[0]), x[1]];
      const noise = uniform(-Number(excitation), Number(excitation));
      const feedback = regime === "local"
        ? -12 * Number(feedback_gain) * before[0] - 4.5 * Number(feedback_gain) * before[1]
        : 0;
      const input = clip((regime === "broad" ? uniform(-2, 2) : feedback + noise), -MAX_TORQUE, MAX_TORQUE);
      x = transition(before, input, episodeDrag);
      X.push(before); U.push([input]); Xn.push([angleNormalize(x[0]), x[1]]);
      episode_ids.push(sequential ? 0 : Math.floor(i / MAX_EPISODE_STEPS));
      episode_steps.push(sequential ? i : i % MAX_EPISODE_STEPS);
    }
    return { X: X.length ? X[0].map((_, j) => X.map((row) => row[j])) : [[], []],
      Xn: Xn.length ? Xn[0].map((_, j) => Xn.map((row) => row[j])) : [[], []],
      U: U.length ? [[...U.map((row) => row[0])]] : [[]], episode_ids, episode_steps,
      initial_state: X[0] || [angleNormalize(x[0]), x[1]] };
  };
  const train = collect(trainCount, Number(seed) >>> 0, false, trainingDrag);
  const evalCount = Math.max(200, Math.min(500, count - trainCount || 200));
  const test = collect(evalCount, (Number(seed) + 0x9e3779b9) >>> 0, true, nonlinearDrag);
  const lin = linearization();
  reset(initialState, seed);
  return { train, test, samples: count, train_samples: trainCount, test_samples: evalCount,
    state_order: ["angle", "angular velocity"], control_dt: DT, dt: DT,
    action_range: [-MAX_TORQUE, MAX_TORQUE], reference_A: lin.A, reference_B: lin.B,
    regime, excitation: Number(excitation), feedback_gain: Number(feedback_gain), training_drag: trainingDrag, evaluation_drag: nonlinearDrag,
    training_policy: regime === "local" ? "source local protocol: feedback plus independent torque excitation" : "source broad protocol: uniform torque excitation" };
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => { queue = queue.then(() => handle(data)).catch(() => {}); };
async function handle(message) {
  try {
    let result;
    switch (message.op) {
      case "init": result = initialize(message.drag); break;
      case "reset": result = reset(message.initial ?? initialState, message.seed ?? 0); break;
      case "set-state": result = reset(message.state, message.seed ?? 0); break;
      case "state": result = { state: state(), steps }; break;
      case "configure": nonlinearDrag = Math.max(0, Number(message.drag) || 0); result = { drag: nonlinearDrag }; break;
      case "step": result = stepOnce(message); break;
      case "advance": {
        const count = Math.max(1, Math.min(100, Math.floor(message.count || 1)));
        const samples = []; let last;
        for (let i = 0; i < count; i++) {
          last = stepOnce({ ...message, disturbance: i === 0 ? message.disturbance : 0 });
          samples.push(last); if (last.truncated || last.terminated) break;
        }
        result = { ...last, samples }; break;
      }
      case "collect": result = collectTransitions(message); break;
      default: throw new Error(`Unknown Pendulum-v1 operation: ${message.op}`);
    }
    self.postMessage({ id: message.id, result });
  } catch (error) { self.postMessage({ id: message.id, error: error.message || String(error) }); }
}
