# Research audit and implementation plan

The project asks when known mechanical structure improves identification and when it becomes a liability. The contribution is a controlled empirical comparison of prior accuracy, available training data, forecast reliability, and local LQR. The estimators use established regression and control methods.

## Starting evidence

- **Learning Motion.** The clean comparison, robustness scripts, saved predictions and spectra, and final reproduction notebook cover local and broad Pendulum-v1 and local InvertedPendulum-v5. The broad Pendulum kinematic rule matches the simulator closely. CartPole uses approximate updates between simulator observations, and the ranking changes between one-step and 50-step errors.
- **Breaking the Assumptions.** The original four-level omitted-drag study has independent collections, held-out splits, and both refit and frozen-coefficient protocols. Its original feature dictionaries and archived outputs are the comparison point for the new experiment.
- **Controlling Motion.** The native comparison evaluates saturated LQRs on independent plant instances with matched starts. Disturbance and sensing-noise outputs provide supporting evidence. The original study measures several distinct outcomes, including termination region, numerical failure and regulation costs.
- **Verification and presentation.** Synthetic DMDc is mathematical verification. The previous site exposes seven workflows, loaded results and multiple views of the plant. No presentation deck was found in the workspace or tracked history. The manuscript, PDF, notebooks and original site assets provide the available narrative baseline.

## Scientific and implementation limitations at the baseline

- Model comparisons change feature libraries, output representations and restrictions together. A shared-feature delta regression can control the representation while testing a kinematic coefficient restriction.
- Noise repetitions and shuffled subsets of the same dataset do not estimate variability across independent training collections. The original clean bootstrap resamples held-out episodes for one fit.
- The original clean pooled rollout error omits failed forecasts and uses variable-length observed episodes. Its denominator and units differ from the fixed-horizon penalized mismatch error.
- An angle threshold in the simulator, a numerical cutoff, empirical prefix coverage, and closed-loop eigenvalues answer distinct questions. A capped horizon contains no information about ranks beyond the cap.
- The drag fit excludes transitions touching speed saturation, so collected and fitted transition counts can differ. Matched actions refer to actions across estimators on each evaluation episode. Feedback-driven collection can produce different realized actions across drag conditions despite matched random excitation.
- Deployment uses the existing GitHub Pages action. Local changes must first pass native and browser checks.

## Sequence

1. Verify original mismatch tables and study definitions. Preserve the starting source and PDF and retain the original study outputs.
2. Pilot both ends and the middle of the sample/drag grid. Check excitation, conditioning, seed separation, metrics and rerun reproducibility. Run the full grid with independent collections and paired estimators.
3. Export a discrete map with paired collection uncertainty and an explicit reliability criterion. Compare validation-selected models on independent test data.
4. Organize the paper, notebook and site around the three investigations. Preserve secondary workflows and existing links. Build and verify artifacts, then verify the published build if access permits.
