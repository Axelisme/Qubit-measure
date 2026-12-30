**Readers:** operator, agent. Calibrate per-tone g/e single-shot readout for a mux group.

# Mux single-shot GE

Measure raw IQ clouds with and without a calibrated qubit probe. The fitted centers locate g/e response; the reported prepared-label fidelity includes thermal mixing and pulse errors and is not pure-state readout fidelity.

## Sequence and key settings

**Sequence:** common reset → simultaneous tone branches (optional **Preparation pulse** in both acquisitions; π probe only in probe-on) → mux readout after the longest branch. The off and on acquisitions are separate; within each one the shot indices align across active tones.

Bind the `mux` alias to a `group/mux` with matching qubits and resonators in readout order. Check the full **Readout** module, including frequencies and ADCs for inactive tones. If there is no readout slot, the inline starting values use group wiring and resonator calibrations; verify gain and timing before Run.

**Tones** chooses what to edit. **Participants** takes a nonempty list of unique zero-based positions in run order, e.g. `[2, 0]`. It selects both drives and emitted readout tones. The `participants` alias seeds those positions; if absent, unbound, or empty, the form starts with all tones. Editing the selection preserves tone values. Fill required pulse and sweep fields for any newly selected tone, using distinct drive generators separate from readout.

Set **Shots** per preparation; there is one round and no averaging into mean-IQ points. For classifier writeback, bind a mux readout to the group's readout slot before Run.

**Initial state** labels probe-off as predominantly g or e, not a guaranteed pure state. **Length ratio** is integration length / T1; leave blank to fit it from the decay tail. Mux **Post-Analysis** chooses the radius automatically.

In `mux_singleshot_ge`, omission retains settings. Null `participants` leaves a missing selection before Run unless an override fills it. Null `initial_state`, `backend`, `logscale` or `align_t1` is rejected by Primary Analyze after acquisition; null `length_ratio` requests estimation. See the [mux recipe inputs](../../../recipes/mux-guide.md#mux_singleshot_ge).

## Read the figures

**Live** shows raw, equal-scale I/Q with **Probe off** in blue and **Probe on** in red. **Analyze Fit** shows the same shots in prep colors: blue for g, red for e. The legend names each prep's probe row, as mapped by **Initial state**. Fit overlays the fitted centers and the threshold perpendicular to the projection. Prep colors label how the shots were prepared, not their true states or classifications. Each IQ bin mixes blue and red using the sixth powers of the two shot fractions, normalized to sum to one. A 60:40 split gives about 92:8 in color; equal counts give purple. Opacity rises with the log of the total shot count, and empty bins are transparent. These are shot distributions, not means with error bars.

**Diagnostic** shows raw, equal-scale I/Q (a.u.) and the fitted centers at top left. It also shows the fitted readout length ± its standard error, or `unavailable` when that error cannot be computed. A missing ratio in the numeric summary does not invalidate the centers, fidelity or Post result. The three histograms use `Projected I (a.u.)`, the I coordinate after rotation. The bottom-left legend pairs each preparation's measured bars with its total fit line. `Fraction per bin` is normalized separately for each preparation. The text between the rows gives the prepared-label and ideal-model assignment scores. On the right, compare the `Measured` bars with the `Total fit` and its components for g preparation above and e preparation below. When shown, `Ideal total` is the sum of the g and e components without the decay tail. `Positive residual` is the measured fraction minus the total fit in each bin, clipped at zero. The title's `remainder` is one minus the fitted g and e fractions, clipped at zero. It is not the sum of the positive residuals. **Fitted SNR** is the projected center separation divided by the fitted common width; ± is the standard error from the same joint fit. `unavailable` marks an estimate the fit cannot report. Diagnostic IQ uses the same prep colors as Fit. R² measures explained histogram variation. Normalized residual RMS measures mismatch relative to the histogram range. Relative width and center errors compare standard errors with the magnitudes of the estimates.

**Post-Analysis** uses the selected source's Primary fit and classifies by nearest center inside its radius, not by the Primary threshold. The left column shows raw I/Q for g preparation above and e preparation below. In both panels, shots classified as g contribute blue, shots classified as e contribute red, and Other contributes gray. A blue bin in the e-preparation panel shows where shots were classified as g. Each bin mixes the three colors using the sixth powers of the class fractions, normalized to sum to one. Opacity follows the log of the total shot count in the bin. The panels share I and Q limits and keep equal I/Q scale. Both panels mark the fitted centers, radius boundaries and the boundary midway between the centers where the disks overlap. Read the observed g/e/Other fractions above each panel before comparing the matrices: **Initial Populations** estimates the mixture for each preparation, and **Classifier confusion** estimates measured outcomes by state after removing that mixture. The condition number measures how sensitive the correction is to input errors. Other does not identify a leakage state, and the matrix is not a joint two-qubit assignment calibration.

## Next step

Primary preselection checks joint-fit quality for every included tone. If it is unchecked, read the **Writeback** note. Post must also have a finite condition number ≤ 10 to be preselected.

Writeback proposes the readout settings this Run used, including any frequency, gain or ADC change made in the form, for the group's readout module: Primary adds fitted g/e centers to each successful tone's classifier; Post includes the Primary result and adds radius and confusion matrix. You can apply Primary on its own. A tone that failed only in Post keeps its new Primary centers without radius and matrix. A tone that failed in Primary keeps the classifier the Run used. Each Apply writes the whole module, so applying Primary after Post removes radius and matrix.

Both proposals replace `metadata.fidelity` with one entry per readout tone, in module order rather than Participants order. Each updated tone gets its Primary prepared-label assignment fidelity. Tones that failed in Primary get `null`, not their previous scores. Other metadata keys stay as the Run used them.

Changing readout settings does not invalidate stored classifiers automatically; run GE and Post again before trusting them. For shared controls see [zcu_lab/v2/operator-workflow.md](../../operator-workflow.md).
