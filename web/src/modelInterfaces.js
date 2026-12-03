import { runCompute } from "./computeClient";

const pythonKind = (environmentId) => environmentId === "Pendulum-v1" ? "pendulum" : "cartpole";

/** Source-backed model operations shared by the seven physical experiment views. */
export const learnedModelInterface = {
  async fit(name, environmentId, data, options = {}) {
    const kind = pythonKind(environmentId);
    const training = data.train || data;
    if (name === "dmdc") return runCompute("dmdc", { X: training.X, Xn: training.Xn, U: training.U, affine: options.affine || false });
    if (name === "dmd") return runCompute("fit_ordinary_dmd", { X: training.X, Xn: training.Xn });
    if (name === "nonlinear") return runCompute("nonlinear", { kind, dt: data.dt || options.dt, X: training.X, Xn: training.Xn, U: training.U });
    if (name === "structured") return runCompute("structured", { kind, dt: data.dt || options.dt, X: training.X, Xn: training.Xn, U: training.U });
    throw new RangeError(`Unknown learned model: ${name}`);
  },
  async predict(models, states, action, environmentId, dt) {
    const result = await runCompute("predict_models", { models, states, action, kind: pythonKind(environmentId), dt });
    return result;
  },
  async rollout(models, initialState, actions, environmentId, dt) {
    return runCompute("rollout_models", { models, initial_state: initialState, actions, kind: pythonKind(environmentId), dt });
  },
  async linearize(name, model, equilibrium, environmentId, dt, inputEquilibrium = 0) {
    return runCompute("linearize_models", { name, model, equilibrium, input_equilibrium: inputEquilibrium, kind: pythonKind(environmentId), dt });
  },
  async synthesizeController(A, B, Q, R) {
    return runCompute("lqr", { A, B, Q, R });
  },
  async fitExperiment(environmentId, data) {
    return environmentId === "Pendulum-v1"
      ? runCompute("pendulum_workflow", data)
      : runCompute("dmdc_workflow", data);
  },
};
