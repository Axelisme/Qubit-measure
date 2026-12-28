# CZ amplitude

**Readers:** operator, agent. Find the factor on both CZ gains at which the drives turn your chosen state through exactly one full turn, and save the new gains in the CZ gate.

The frequency, length and relative phase of the two drives stay fixed. A stronger drive turns the state further in the same time. At one full turn, the state is back where it started.

## Sequence and key settings

Each shot runs **optional Reset → prepare the target state with I/Xπ → both CZ drives together → Xπ on both qubits together → terminal mux readout**. States name Qubit1, then Qubit2. If the drives leave the target alone, gg reads ee, ge reads eg, eg reads ge and ee reads gg. The figure shows the probability of reading that pair in the same shot. It is a return signal, not a gate fidelity, a leakage measurement or evidence of a π conditional phase.

### Prepare the form

- **Calibrations come from the library.** Run uses both qubits' `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. The two qubits can use different classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, only the shots that start in gg prepare the target state, which lowers the contrast. To keep only those shots, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Target state** starts at ee. Use the same state as in [Chevron](../chevron/guide.md).
- **Gate** starts at `$coupler.module.cz`. Set its frequency and length with [Chevron](../chevron/guide.md) first. Without a saved gate, the form starts an inline cosine template with each gain at that qubit's Xπ gain ÷ √2. These gains are only a starting point and do not mean that both lines drive equally hard. Fill in each pulse's frequency, NQZ and length.
- **Common CZ gain multiplier** runs from 0 to 1.5 in 101 points. At 0 there is no drive; at 1 the gate plays as entered. Both gains get the same factor, so their ratio stays the same. If a gain would exceed full scale, the scan ends earlier: a gain of 0.8 stops at 1.25. Without a saved gate, both endpoints are blank. Start at 0 and go past one full turn.

The generator plays whole gain steps of about 1/32766 of full scale. Each point is rounded on its own, so the played multiplier is off by at most one step: 0.0013 for a gain of 0.024, and less for larger gains.

The whole scan runs in hardware, so every point gains shots after each round.

## Read the figures

**Run** shows the return probability against the multiplier, with neighboring points connected. Bars are ±1 shot SEM. That is not the spread of single shots, the variation between rounds or the fit error.

The Run saves each qubit's class labels and confusion matrix, if present. The figure says **Readout corrected** when both saved matrices can be used. Otherwise it shows the measured fractions. In **Analyze**, turn off **Readout correction** to use those fractions even when both matrices are usable. Shots classified as Other or f count in the denominator either way. Corrected values can fall outside 0–1.

**Analyze** adds the fitted curve to the same points. The red dashed line marks one full turn. The title gives its multiplier with the fit standard error and R².

### Find one full turn

A cosine is fitted that starts at multiplier 0, where nothing turns. One full turn is the multiplier at which its phase reaches 360°.

**Fit decay envelope** starts on and lets the oscillation shrink as the multiplier grows. Use it when the second peak is lower than the first; without it, the curve misses the points. Turn it off only if the scan is too short to show the decay and the fit is unstable. With decay, the return peaks slightly before the turn is full.

Loss during the pulse makes the multiplier slightly high, with or without the envelope. If the pulse lasts a tenth of T1 or T2, the error is at most 0.3%, about 1° of turn. At half of T1 or T2 it reaches 1.5%, about 5°. The standard error does not include this.

A drive away from the resonance also shifts the multiplier, because the return is then no longer a cosine. Multiply the distance between the gate's frequency and the resonance that Chevron found by the gate length. At 0.2, for example 0.4 MHz for a 0.5 µs gate, the multiplier can be off by about 1% in either direction. At 0.3 it can be off by about 2%, and the conditional phase then ended 1.8° away from 180° in a synthetic calibration. The error depends on where the scan ends, and the standard error does not include it.

Points after the first one without counts are left out. If no full turn can be given, the title says why and the points stay. A turn beyond the scan is not reported; extend the scan, or raise the gate's gains if they allow it. No limit is set on the standard error or R². Even a flat, noisy scan can give a multiplier, usually near 0 with a low R². Before you use the value, check that the points follow the curve through a whole turn and that the swing is much larger than the error bars.

## Next step

If a full turn was found, two rows are proposed. One saves this Run's gate to `$coupler.cz` with both gains multiplied by the result. For example, gains of 0.212 and 0.141 with a multiplier of 0.9725 become 0.206 and 0.137. The other points `$coupler.module.cz` to that gate. Frequencies, lengths, phases and every other setting are those of this Run's gate. Otherwise nothing is proposed. Select both rows and click **Apply Selected**.

The gate keeps its two local Z corrections, but they belong to the old gains. **Remeasure [Local Z](../local_z/guide.md) after changing the gate.**

To see whether another state is also driven, run the same range with that state as **Target state**. Its curve should stay high around the multiplier you chose.

Then set the frequency with [Conditional phase](../conditional_phase/guide.md). Changing the frequency changes the full turn, so alternate the two until neither value changes much. In Ding's thesis, three rounds were enough.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). Files from before **Target state** existed open as ee. Their multipliers can read too high; see the [file change note](../../../../docs/storage-format-history/2026-12-21-cz-amplitude.md). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
