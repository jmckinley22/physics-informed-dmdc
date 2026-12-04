# Joint author study guide

Use this for a closed-notes rehearsal. Each author should work through every question and explain a section led by the other speaker.

| Question | What to explain |
|---|---|
| How does DMD turn snapshots into a transition matrix? | Write paired columns of \(X\) and \(X'\). Minimize squared errors row by row. Show that \(\widehat A X=X'V_rV_r^T\) for the full nonzero SVD. Identify the measured column space and explain why the minimum-norm estimate vanishes on its orthogonal complement. |
| What does truncation change? | It removes weak directions and their large inverse singular values at the cost of discarding some data directions. Compress the operator into the retained basis. Identify decay, growth, and phase from its spectrum, and explain how nonorthogonal modes can amplify transient errors. The mechanical DMDc fits keep the numerically nonzero singular values. |
| Why does DMDc require independent input information? | Stack \(X\) above \(U\); give \(\Omega\) and \([A\ B]\) dimensions. Full row rank gives uniqueness. Under \(U=-KX\), only \(A-BK\) acts on the sampled states. Show how subtracting known \(BU\) permits the ordinary projection to recover \(A\), then explain why the separate excited joint fit works. |
| Why do the mechanical regressions predict differently? | Describe the shared state coordinates, angle encoding and decoding, feature classes, acceleration target, speed clipping, and new-velocity Pendulum angle update. Explain why the exact nominal shape helps on broad Pendulum motion and why the CartPole structure is approximate. Distinguish broad Pendulum torque requests from the applied clipped torques and explain how the model classes use the logs. |
| Why can one-step and recursive errors disagree? | Write \(e_{k+1}=\widehat A e_k+\epsilon_k\) and expand it for three steps. One-step scores reset to measured states. Pooled rollout and endpoint scores have different time samples and can have different episode denominators. The 0.2 rad task boundary and numerical failure are separate counts. |
| What is optimal about LQR? | State the assumed linear dynamics, quadratic state and input weights, and the stabilizing Riccati solution. Explain how saturation and approximation limit the linear stability argument. Give the CartPole costs as state-plus-action per-step averages over the measured trials. |
| Can data compensate for omitted physics? | Draw the 5-by-5 grid, explain pairing and disjoint train/validation/test streams, and define the 90% prefix score. At maximum drag recall incomplete 11→12, expanded 31→42, corrected 50→50. Distinguish parameter estimation from the residual left by the model class. The expanded library and corrected diagnostic already include the drag feature. The crossover between sampled drag values and reliability beyond 50 steps remain unresolved. |
| What did the ablation and drag derivative establish? | Matched models use the same velocity features. Fixing the angle residual at zero gives 18 coefficients instead of 36, with both horizons capped at 50. The true zero-velocity Jacobian is invariant to quadratic drag; a misspecified fitted Jacobian can still shift. |

## Passages for both authors to review

- **Paper Section 2.** Re-derive the projection and the residual input rank condition. Verify the distinction between the published one-input example, the separate two-input Python check, and the live one-input browser demonstration.
- **Sections 3–4.** Trace one sampled Pendulum transition and one CartPole forecast to the metrics. Check equilibrium linearization, saturation, state-plus-action costs, and the exact bounds on any stability statement.
- **Section 5.** Explain the unit of pairing, the empirical horizon denominator, the evaluation ceiling, and the difference between a useful diagnostic and a candidate that would have been available without knowing the missing term.
- **Submission.** Confirm the intended format with the professor and rehearse both author handoffs. [Presentation revision notes](presentation_outline.md)
