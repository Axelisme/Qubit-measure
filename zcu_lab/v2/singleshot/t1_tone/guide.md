# Single-shot T1 under a probe tone

**Readers:** operator, agent. Set up and interpret a single-shot T1 sweep under a probe tone.

Measure relaxation while a fixed-frequency, fixed-gain tone is on.

## Sequence and key settings

Optional **Reset** → optional **Initial preparation pulse** → omit or apply the **g↔e π pulse** → **Probe tone** for the swept exposure time → **Readout**.

Preparation index 0 omits the π pulse and index 1 applies it. Neither index identifies the measured initial state.

- Before Run, use Pulse **Readout** (not Mux) with a classifier under **Advanced**. Linear sorts shots into g/e, circle into g/e/Other, and centroid3 into g/e/f. Without a classifier, or with a circle that has no radius, Run stops before acquisition; obtain a missing radius from [GE Post-Analysis](../ge/guide.md). Calibrate the π pulse before comparing preparations.
- Check **Probe tone** frequency and gain. **Probe exposure time** is the tone length, not an idle delay. Stop starts at 5 × the stored tone T1, falling back to ordinary T1 and then 30 µs as the time scale. An invalid stored value leaves the required Stop blank. **Relax delay** is separate: it starts at 5 × ordinary T1 (150 µs if absent; blank if invalid) and is not shortened automatically by reset.
- **Sampling** `decay` (default) concentrates points early; `linear` spaces them evenly without changing the window or point count. Enter a sweep, not a list of durations.

## Read the figures

Live shows the raw fraction of each class the readout distinguishes versus exposure. Analyze corrects them with the misread table saved next to the counts, so it works even if the saved cfg cannot be read; without a table, it shows classified fractions. Other includes shots outside both circles or tied and is not an identified energy level. Compare the g- and e-prepared traces against the rate-model fit. Reduced χ² compares residual size with the assumed errors; check for systematic residuals before using the fitted times. Analyze plots and fits the linear estimates without clipping them to [0, 1]. Bars show one shot SEM from the retained counts (at least two shots), propagated with the saved table treated as known. They do not show fit errors or round-to-round variation.

The title names the model. Linear readout gives a two-level fit with one time, **T1**. Circle and centroid3 give a three-level fit with **T1** and **T1b**. Do not expect T1 from the two models to agree when shots leave g and e: the two-level fit has no third class to put them in.

In the three-level fit, **T1** is the decay time of the mode with the larger absolute amplitude in the fitted e population for an ideal e preparation. **T1b** is the other mode's decay time. If the amplitudes are equal, Analyze uses the longer time for T1 and logs the tie. The times are not separate lifetimes for the two preparations. A complex-conjugate pair gives the same envelope decay time for both modes.

If the saved table is missing, cannot be inverted, or gives a nonfinite value at a valid point, Analyze uses classified populations for the whole scan and the title omits **Readout corrected**. The last two cases log one warning. Analyze still fits both preparations and can propose writeback. An unavailable shot SEM bar does not by itself disable correction.

## Next step

Writeback proposes T1 under the probe tone in µs at `$qubit.ext.t1_with_tone`. After Apply, the fixed-tone, tone gain, and tone frequency forms use five times the saved value as their [initial exposure Stop](../../measure-authoring.md#t1-與等待). This starting window may miss the tail. Check the last points of both preparations and extend Stop if either trace is still changing. Ordinary `$qubit.t1` is not updated.

Save writes [Native major 4](../../../../docs/storage-format-history/2026-12-29-singleshot-rabi-t1-native-v4.md). Load also accepts major 3 files that record their class labels. Load refuses files without these labels and leaves them unchanged.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
