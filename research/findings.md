# Original and refined findings

## Learning Motion

The native rerun reproduces the original clean prediction ranking. Physics-structured Pendulum-v1 follows the same clipped semi-implicit step used by the simulator and improves broad-rollout forecasts. The InvertedPendulum-v5 model fits approximate acceleration and position updates between simulator observations. Its one-step improvement coexists with lower 50-step error from direct nonlinear regression. These nominal comparisons use fixed training collections. Episode bootstrap, noise realizations, and shuffled subsets answer separate questions from independent refitting.

## Breaking the Assumptions

All 320 original model-by-protocol rows reproduce the horizons, penalized test error and cumulative state cost to numerical tolerance. At drag 2 with 2,500 transitions, their median refit horizons are 12 steps for DMDc, 12 for incomplete physics, 42 for expanded nonlinear features and 50 for corrected physics. All four frozen nominal fits have median horizon 9 at that drag.

The separate factorial study uses 250 training collections and 1,500 fits. Incomplete physics leads at every zero-drag budget. Expanded nonlinear regression leads at every positive tested drag and improves with training budget. At drag 2, its median rises from 31 to 42 while the incomplete model moves from 11 to 12. The experiment allows a statement about the observed grid and this excitation policy. Data between zero and 0.1 drag are needed to locate the crossing more closely.

The matched-feature angle ablation fits 36 versus 18 coefficients. Both variants reach 50 reliable steps on all held-out fits. This controls the library for the kinematic restriction, while permitting parameter count to differ. The unrestricted angle residual is approximately zero on this simulator. Extending the horizon or changing measurement quality could reveal different results. The expanded library reaches a scaled condition number near 199,381, even though all fits have full numerical rank.

Selection based on validation error or horizon gives identical choices in this clean grid. Across cells, the selected test horizon has median 38. Test coverage at the validation-advertised horizon reaches 90% in 164 of 250 cases. The 50-step cap is right-censoring, and coverage comparisons are empirical for the given held-out distribution.

## Controlling Motion

In the original matched LQR trials, state costs are close for learned and reference models despite different prediction errors. The largest omitted term in the forecast study has zero direct derivative at the upright equilibrium. This explains why the true equilibrium Jacobian is invariant to drag. Structural mismatch can still bias other fitted coefficients and influence recovery far from the equilibrium or under saturation. The tested controller, cost and excitation limits define the scope of this result.

## Analysis decisions

The pilot used the endpoints and center of each axis with two repeats and smaller holdouts. Its summary reproduced byte-for-byte, all designs had full rank, and all 108 fits were finite. The full grid was retained. We chose 20 median steps as a descriptive usefulness marker, not a deployment requirement. None of the cells had both medians below that threshold. The paired bootstrap resamples collection-and-holdout repeats and gives descriptive pointwise intervals. No interpolation or simultaneous significance claims are made. The corrected model has advance knowledge of the omitted term and is excluded from validation selection. The clean study does not establish the joint effect of noise, sample budget and mismatch.
