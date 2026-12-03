const environmentDefinitions = {
  "InvertedPendulum-v5": {
    id: "InvertedPendulum-v5",
    label: "InvertedPendulum-v5 · MuJoCo",
    stateNames: ["Cart position (m)", "Pole angle (rad)", "Cart velocity (m/s)", "Pole angular velocity (rad/s)"],
    stateOrder: ["cart position", "pole angle", "cart velocity", "pole angular velocity"],
    actionBounds: [-3, 3],
    disturbanceBounds: [-1000, 1000],
    actionUnits: "actuator command",
    disturbanceUnits: "N generalized cart force",
    timestep: 0.04,
    researchSteps: 1000,
    initialState: [0.0027392337464290863, -0.004604265724722594, -0.009180529521276107, -0.009669447289429419],
    worker: () => new Worker(new URL("../mujoco.worker.js", import.meta.url), { type: "module" }),
  },
  "Pendulum-v1": {
    id: "Pendulum-v1",
    label: "Pendulum-v1 · Gymnasium dynamics",
    stateNames: ["Angle (rad)", "Angular velocity (rad/s)"],
    stateOrder: ["angle", "angular velocity"],
    actionBounds: [-2, 2],
    disturbanceBounds: [-2, 2],
    actionUnits: "torque (N·m)",
    disturbanceUnits: "N·m disturbance torque",
    timestep: 0.05,
    researchSteps: 200,
    initialState: [0, 0],
    worker: () => new Worker(new URL("../pendulum.worker.js", import.meta.url), { type: "module" }),
  },
};

export const environments = environmentDefinitions;
export const environmentIds = Object.keys(environmentDefinitions);
export function getEnvironment(id = "InvertedPendulum-v5") {
  const environment = environmentDefinitions[id];
  if (!environment) throw new RangeError(`Unsupported environment: ${id}`);
  return environment;
}

// Worker protocol shared by the physical environments:
// init/reset/set-state/step/advance/collect return state, applied action,
// timestep and episode status using each environment's native state ordering.
