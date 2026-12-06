# Heralded Local Z

**Readers:** operator, agent. Measure each qubit's local phase per CZ.

The main estimate fixes the spectator at g. The analysis also reports the phase difference per CZ with the spectator at e.

## Sequence and key settings

Each shot runs **optional Reset → mux herald → target Xπ/2 → n two-line CZs → X or Y projection → terminal mux readout**. The spectator gets no preparation pulse. X and Y use separate shots, with projection phases of 0° and 90° relative to preparation. Herald neither filters shots nor controls the pulses. Each readout classifies Qubit1 and Qubit2 as g, e or Other. The run saves all 81 joint count bins.

- Bind `$qubit1`, `$qubit2`, `$mux` and `$coupler`. Readout tone positions follow `$mux.qubits`, not ADC numbers. Both qubits' tones need calibrated GE circles and GE Post radii.
- Check both Xπ/2 pulses and the **Gate** from `$coupler.module.cz`. When the form opens, check the two component names in the gate against the bound positions. Each Xπ/2 and its corresponding CZ pulse use the same generator. Set CZ amplitude, frequency and relative phase before measuring local Z. The gate's corrections may be blank. This experiment does not apply them.
- Set **CZ gates per shot** to at least three consecutive increasing nonnegative integers. The default runs from 0 to 4. At n=0, no CZ plays, providing a baseline.
- Leaving **Reset** blank still runs herald. To reset before herald, choose a pulse reset, not a herald reset that filters shots. The Mux readout post-delay also applies after herald.

## Read the figures

Each target has one figure. The top row uses spectator g for local Z calibration. The bottom row uses spectator e for comparison only. The left column shows X and the right column shows Y. Herald labels are in Qubit1, Qubit2 order.

- For Qubit1, the top row uses gg and eg, and the bottom row uses ge and ee. For Qubit2, the top row uses gg and ge, and the bottom row uses eg and ee. Negate both X and Y for the group whose target starts in e. Each group has its own contrast and phase offset. The two groups in a row share a slope.
- Points show aligned `(N_e − N_g) / N_total`, not a pure-state Bloch vector. Terminal Other stays in the denominator and contributes zero to the numerator. Herald Other stays in the file and does not enter any fit.
- The bars are shot SEM for each point in the group, the sample SD divided by the square root of the retained shot count. With fewer than two shots, the figure keeps the point if it has data but omits the bar. The ± next to the slope is the fit SE, not shot SEM. Reduced χ² uses count variance to measure the difference between the curve and the data. It is not an acceptance threshold.
- If a required group is missing or cannot support a slope, that row plots only the measured points and gives the reason. The main estimate does not fall back to gg-only. The analysis reports e minus g only if both rows have slopes. It gives degrees per CZ and wraps the result to [−180°, 180°).

## Next step

The top-row correction is the opposite of the main slope, in degrees, with no further wrapping. Use it to evaluate the logical-frame correction at the same CZ operating point. Do not substitute the bottom row's conditional phase. This entry does not write back. Remeasure after changing the CZ pulses or operating point. See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.
