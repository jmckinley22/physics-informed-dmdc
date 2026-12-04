# Presentation revision and speaker notes

Use the existing Johns Hopkins blue-and-white theme. Keep dark blue text on white, with color and line styles distinguishing model curves. The timing below totals 15 minutes. The split between Jackson and Grant is a proposed rehearsal assignment. Use the five paper figures with their original axis labels. The editable presentation was unavailable in the project and attachment files.

| Slide | Time | Proposed speaker | On slide |
|---|---:|---|---|
| 1. From Data to Dynamics | 1:00 | Jackson | Full approved title, both authors, Johns Hopkins University, Mathematical Methods for Engineers, and the project question. |
| 2. DMD from sequential snapshots | 1:00 | Jackson | Show the one-column shift from \(X\) to \(X'\), the Frobenius least-squares objective, and \(\widehat A=X'X^\dagger\). Cite Tu et al. (2014) and Schmid (2010). |
| 3. SVD and eigenvalues | 1:00 | Jackson | Show orthonormal singular vectors, the retained inverse singular values, and \(\widetilde A=L_r^TX'V_r\Sigma_r^{-1}\). Annotate the unit circle. |
| 4. DMDc and the input rows | 1:30 | Jackson | Stack \(X\) and \(U\), show the matrix dimensions and \([\widehat A\ \widehat B]=X'\Omega^\dagger\). Cite Proctor et al. (2016). |
| 5. Closed-loop and open-loop identification | 1:30 | Jackson | Paper Figure 1, \(A=\operatorname{diag}(1.5,0.1)\), \(B=(1,0)^T\), \(u=-x_1\), and the augmented rank comparison. Label the separate Python verification as a two-input system. Cite Proctor et al. (2016, Section 4.1). |
| 6. Mechanical systems | 0:45 | Grant | State vectors, control channels, step periods, and a compact train/validation/test count line. Cite Farama Foundation (2025a, 2025b) and Todorov et al. (2012). |
| 7. Three prediction models | 0:55 | Grant | Linear DMDc, fixed nonlinear features, and an acceleration fit with kinematic updates. Show the Pendulum velocity and angle updates and coefficient counts 6, 15, 3. |
| 8. Nominal prediction results | 1:20 | Grant | Paper Figures 2 and 3. Place CartPole raw one-step and 50-step endpoint results beside their respective plots. |
| 9. Learned-model LQR | 2:00 | Grant | Paper Figure 4, the quadratic objective and the gain from the Riccati solution, plus \(A-BK\). Cite Anderson and Moore (1990). |
| 10. Independent missing-physics study | 2:00 | Grant | Paper Figure 5, the assigned drag feature in the expanded library, 25 cells and 10 collections per cell, the prefix definition, and the two extreme-budget horizon comparisons. |
| 11. Interactive demonstration | 1:00 | Jackson | Open the DMD and DMDc tab and display the two-state example. Keep paper Figure 1 on the slide as backup. |
| 12. Findings and references | 1:00 | Jackson and Grant | Separate takeaways on identification, prediction, and feedback. Give visible compact references with author–date labels keyed to the earlier slides. |

## Speaker notes

**1.** Start with the distinction between seeing an unstable plant under stabilizing feedback and identifying the open-loop dynamics needed to redesign that controller. Use the two mechanical systems to introduce the forecast and regulation questions. Save the drag question for the independent extension.

**2.** Read one column as a measured state and its paired successor. The norm collects all coordinate residuals. Describe how each output row is projected onto the row space of the snapshot matrix. A rank-deficient fit describes what the data reveal on the sampled state subspace.

**3.** Interpret the columns of \(L\) as orthogonal state directions and \(V\) as directions across observations. Point out the reciprocal of a small singular value. Explain that the compressed operator advances an approximate model in retained coordinates. Modulus and phase describe discrete growth, decay, and oscillation. The mechanical regressions keep numerically nonzero directions and use full state coordinates.

**4.** With \(N\) transitions, \(n\) states, and \(m\) inputs, the regression needs rank \(n+m\) across its augmented rows. Show why known \(B\) allows subtraction of \(BU\). If the input is an exact linear function of state, it supplies no new row directions. Energy in an input signal is insufficient if all that variation lies in the state rows.

**5.** Work through the first coordinate under feedback to obtain \(1.5-1=0.5\). Change the example question from forecasting under the same gain to learning the open-loop matrix. Orient the audience to the unit circle. Identify the known-\(B\) result as the local reproduction of the published setup and the joint fit as a separate Python check on a different two-input plant with independently excited channels. The saved Frobenius errors are approximately 1.40 × 10⁻¹⁵ for A and 1.10 × 10⁻¹⁵ for B.

**6.** Describe \(\theta\) as measured from upright and both \(\omega\) values as angular velocities. Pendulum-v1 reports cosine and sine, decoded with atan2. InvertedPendulum-v5 is the MuJoCo cart-and-pole plant. CartPole reference LQR and near-upright Pendulum feedback both use independent input perturbations. Broad Pendulum uses random torque requests. Train/validation/test counts are 10,000/4,000/4,000 per Pendulum regime and 178,879/17,542/17,557 for CartPole, with 40 CartPole test episodes. All nominal augmented matrices have full row rank.

**7.** Explain that all three regressions estimate coefficients by least squares. The nonlinear model uses a fixed library. The structured model first estimates acceleration from velocity differences, then advances angle with the updated clipped velocity. CartPole uses the average endpoint velocities for displacement as an approximation. Compare the parameter counts without inferring conditioning from the count.

**8.** On the broad Pendulum plot, point to the structured trajectory overlapping the plant. It clips the logged torque requests to match the simulator, while the two direct fits use requests as logged. In CartPole, structured raw one-step RMSE is 0.00298 versus 0.00392 for DMDc. Normalized endpoint RMSE at 50 steps is lowest for direct nonlinear regression (12.581 versus 36.594 for structure). Explain that recursive composition amplifies residuals and that even the lowest endpoint error comes with 39 of 40 angle-region crossings.

**9.** A quadratic state penalty values upright position and velocity, and an action penalty prices control effort. Describe the Riccati equation as minimizing current cost plus quadratic future cost. The four measured mean per-step costs are 0.03649, 0.03654, 0.03658, and 0.03656 for DMDc, nonlinear, structured, and reference, respectively. The pole-angle trajectory shows local stabilization on the same simulator. Mention that saturated nonlinear feedback can behave differently away from upright.

**10.** Explain that quadratic drag enters the plant before integration. Cite Yin et al. (2021), Yang et al. (2020), and Ebers et al. (2024) as prior work on missing dynamics. The expanded model gets the quadratic drag feature in advance, and the corrected structured fit uses it as an informed reference. Refer to the top map for the comparison by training budget. At maximum drag the incomplete fit goes from 11 to 12 steps, the expanded fit from 31 to 42, and the informed corrected fit reaches 50 both times. A reliable prefix requires at least 90% of test trajectories to stay within 0.05 rad through every step of the prefix. The ablation reaches the same capped horizon with 18 rather than 36 coefficients. Quadratic drag has zero linear derivative at upright, while model estimates can still be biased by off-equilibrium training.

**11.** Preload the site and compute the synthetic verification before presenting. Point out rank 2 of 3 under fixed feedback and rank 3 of 3 with independent excitation in the browser's one-input demo. The browser computes a fresh demonstration. The saved chart records the Python reproduction. If the site is unavailable, use Figure 1 and explain the rank argument on the slide.

**12.** Jackson summarizes why input excitation matters. Grant summarizes the distinct objectives of open-loop forecasting and local feedback, and the range of the drag conclusion. Keep the full APA bibliography in the course paper and show the key entries for DMD, DMDc, structure, LQR, and the simulators. [APA source bibliography](../report/references.bib)
