export const experiments = [
  {
    id: "pendulum-local",
    title: "Pendulum · local prediction",
    system: "Pendulum-v1",
    regime: "Local",
    description:
      "Small-angle identification and prediction around the controlled operating region.",
    finding:
      "Physics-structured regression reaches near numerical-exact one-step predictions in this clean local setting.",
    limitation:
      "This clean, local result does not establish the same advantage under noise or other environments.",
    figure: "pendulum_local_trajectory_prediction.png",
    group: "prediction",
  },
  {
    id: "pendulum-broad",
    title: "Pendulum · broad prediction",
    system: "Pendulum-v1",
    regime: "Broad",
    description:
      "Generalization when training trajectories span a wider nonlinear state range.",
    finding:
      "The structured model remains highly accurate in the tested broad regime; linear DMDc and feature regression have much larger errors.",
    limitation:
      "The structured fit clips torque to the simulator limit. The direct fits use the logged broad-motion torque requests.",
    figure: "pendulum_broad_trajectory_prediction.png",
    group: "prediction",
  },
  {
    id: "cartpole-local",
    title: "InvertedPendulum · local prediction",
    system: "InvertedPendulum-v5",
    regime: "Local",
    description: "Original Gymnasium MuJoCo benchmark results.",
    finding:
      "Structure has the lowest one-step RMSE; nonlinear features produce the best 50-step prediction among the compared one-step fits.",
    limitation:
      "All models show substantial long-horizon error; a one-step advantage does not imply stable rollout.",
    figure: "cartpole_local_trajectory_prediction.png",
    group: "prediction",
  },
  {
    id: "noise",
    title: "Measurement noise",
    system: "Pendulum-v1 and InvertedPendulum-v5",
    regime: "Robustness",
    description: "Observation noise effects on prediction and sample size.",
    finding:
      "At 10% training measurement noise, the structured estimates retain a small one-step advantage in the reported medians.",
    limitation:
      "The near-exact clean Pendulum result does not survive measurement corruption; CartPole refined rollouts can diverge.",
    figure: "physics_noise_rmse.png",
    group: "noise",
  },
  {
    id: "sample-efficiency",
    title: "Sample efficiency",
    system: "Pendulum-v1 and InvertedPendulum-v5",
    regime: "100–2,500 transitions",
    description: "Published prediction error across episode-order training subsets.",
    finding: "The saved medians do not show a consistent sample-efficiency advantage for the structured model; more transitions do not guarantee more independent information.",
    limitation: "Subsets reorder portions of one fixed collection and do not represent independent training datasets.",
    figure: "physics_sample_efficiency.png",
    group: "noise",
  },
  {
    id: "control",
    title: "Closed-loop stabilization",
    system: "Pendulum-v1 and InvertedPendulum-v5",
    regime: "Control",
    description: "Offline learned-model and reference controller comparisons.",
    finding: "Learned-model controllers stabilize the tested local tasks.",
    limitation:
      "Cost differences between estimator families are small and do not support a general control advantage from structure.",
    figure: "Pendulum-v1_control_costs.png",
    group: "control",
  },
  {
    id: "drag",
    title: "Unmodeled nonlinear drag",
    system: "Pendulum-v1",
    regime: "Structural mismatch",
    description:
      "Forecast reliability as quadratic drag changes between training and deployment.",
    finding:
      "Validation coverage and model selection vary with mismatch and forecast horizon.",
    limitation:
      "Pilot coverage is finite-sample and pointwise; its Wilson lower diagnostic is not a simultaneous guarantee.",
    figure: "mismatch_reliability.png",
    group: "drag",
  },
  {
    id: "disturbance",
    title: "Physical disturbances",
    system: "Pendulum-v1 and InvertedPendulum-v5",
    regime: "Robustness",
    description: "Impulse and sustained process or actuator disturbances.",
    finding:
      "Five-step refinement reduces severe structured CartPole forecast divergence under process noise in the reported comparison.",
    limitation:
      "At 20% process noise, ordinary structured forecasts all diverged in one 30-forecast comparison; combined noise also retained frequent divergence.",
    figure: "physical_disturbance_survival.png",
    group: "disturbance",
  },
  {
    id: "selection",
    title: "Model selection under mismatch",
    system: "Pendulum-v1",
    regime: "Structural mismatch",
    description:
      "Refitting at each drag level versus freezing nominal coefficients.",
    finding:
      "Refitting can help under changed drag, but selection depends on validation behavior.",
    limitation:
      "Validation selection is not a guarantee of test or deployment performance.",
    figure: "mismatch_selection.png",
    group: "drag",
  },
];
export const publishedStatus = "Published precomputed experiment exports";
export async function loadPublished() {
  const response = await fetch(
    `${import.meta.env.BASE_URL}assets/published_metrics.json`,
  );
  if (!response.ok)
    throw Error(`Published metrics unavailable (${response.status})`);
  const metrics = await response.json();
  return { metrics: metrics.rows };
}
export async function loadCoverage() {
  const response = await fetch(
    `${import.meta.env.BASE_URL}assets/coverage_0_0.5_refit_Corrected_physics_validation.json`,
  );
  if (!response.ok)
    throw Error(`Published reliability data unavailable (${response.status})`);
  return response.json();
}
