# Single-shot T1

**Readers:** operator, agent. Set up and interpret a single-shot T1 sweep.

Measure relaxation from the g- and e-prepared population curves versus free evolution time.

## Sequence and key settings

Optional **Reset** → omit or apply the **g↔e π pulse** → swept free evolution → **Readout**.

Preparation index 0 omits the π pulse and index 1 applies it. Neither index identifies the measured initial state.

- Before Run, use Pulse **Readout** (not Mux) with a classifier under **Advanced**. Linear sorts shots into g/e, circle into g/e/Other, and centroid3 into g/e/f. Without a classifier, or with a circle that has no radius, Run stops before acquisition; obtain a missing radius from [GE Post-Analysis](../ge/guide.md). Calibrate the π pulse before comparing preparations.
- Set **Free evolution time** to capture the early drop and the late plateau. Its Stop and **Relax delay** start at 5 × stored ordinary T1 (150 µs if absent; blank if invalid). Reset does not shorten the relaxation wait automatically.
- **Sampling** `decay` (default) concentrates points early; `linear` spaces them evenly. The window and point count stay fixed. Enter a sweep, not a list of delays.

## Read the figures

Live shows the raw fraction of each class the readout distinguishes. Analyze corrects them with the misread table saved next to the counts, so it works even if the saved cfg cannot be read; without a table, it shows classified fractions. Other includes shots outside both circles or tied and is not an identified energy level. Compare the g- and e-prepared traces against the rate-model fit. Reduced χ² compares residual size with the assumed errors; check for systematic residuals before using the fitted times. Bars show one shot SEM from the retained counts at each delay, estimating the sampling uncertainty of the class probabilities. Analyze plots and fits the linear estimates without clipping them to [0, 1]. It propagates shot-count covariance with the saved table treated as known. Fewer than two retained shots give no bar. The bars do not show fit errors or round-to-round variation.

The title names the model. Linear readout gives a two-level fit with one time, **T1**. Circle and centroid3 give a three-level fit with **T1** and **T1b**. Do not expect T1 from the two models to agree when shots leave g and e: the two-level fit has no third class to put them in.

In the three-level fit, **T1** is the decay time of the mode with the larger absolute amplitude in the fitted e population for an ideal e preparation. **T1b** is the other mode's decay time. If the amplitudes are equal, Analyze uses the longer time for T1 and logs the tie. The times are not separate lifetimes for the two preparations. A complex-conjugate pair gives the same envelope decay time for both modes.

If the saved table is missing, cannot be inverted, or gives a nonfinite value at a valid point, Analyze uses classified populations for the whole scan and the title omits **Readout corrected**. The last two cases log one warning. Analyze still fits both preparations. An unavailable shot SEM bar does not by itself disable correction.

## Next step

Check the last points of both preparations. If either trace is still changing, extend Stop and keep enough points near the early drop. Writeback proposes T1 in µs at `$qubit.t1`. Use Apply to store it.

Save writes [Native major 4](../../../../docs/storage-format-history/2026-12-29-singleshot-rabi-t1-native-v4.md). Load also accepts major 3 files that record their class labels. Load refuses files without these labels and leaves them unchanged.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
