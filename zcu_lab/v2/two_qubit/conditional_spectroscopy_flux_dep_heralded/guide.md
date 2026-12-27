# Heralded conditional spectroscopy versus coupler bias

**Readers:** operator, agent. Follow the transitions from gg, ge, eg and ee over the coupler's DC bias like [Conditional spectroscopy versus coupler bias](../conditional_spectroscopy_flux_dep/guide.md), but name each shot's state by a herald readout and an X mask instead of assuming that it started in gg.

[Heralded conditional spectroscopy](../conditional_spectroscopy_heralded/guide.md) explains the herald, the mask and the grouping. Use this entry if thermal population lowers the contrast of the standard maps.

## Sequence and key settings

Run sets one bias and then takes the whole RF scan there: **optional ordinary Reset → mux herald → wait → X mask (II, IX, XI or XX) → two-line probe at a common RF → Xπ on both qubits together → terminal mux readout**.

- **The coupler source stays where the Run leaves it**, at the end and after **Stop**. **DC source value** in the form shows where it was when last read, so note it before the Run. Because of hysteresis, setting the old value again may not restore the old operating point.
- **Coupler bias, Common probe RF frequency, Gate, Gain scale and the saved pulses** work as in the [standard entry](../conditional_spectroscopy_flux_dep/guide.md#sequence-and-key-settings). Far from the bias where the Xπ pulses were calibrated, the masks also fail and the lines fade.
- **Reset** starts at `$mux.module.reset` and accepts only an ordinary reset, because the sequence has its own herald.
- **The wait after the herald** is `post_delay` of `$mux.module.readout`. See [how to calibrate the wait](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Time.** The defaults (101 biases × 1001 RFs, Reps 100 × Rounds 10) take about **90 minutes** with the pulses and readout of the simulated FTF, whose wait is 2 µs. Every extra 1 µs per shot adds about 7 minutes.
- **To collect more shots, raise Rounds, not Reps.** The program holds one whole round in memory while it sorts the shots. At 1001 RFs that takes about 0.3 GB with Reps 100 and 3 GB with Reps 1000.

## Read the figures

**Run** and **Analyze** look the same as in the [standard entry](../conditional_spectroscopy_flux_dep/guide.md#read-the-figures): four maps with one color scale, then the integer and half flux with the same guesses, search and failure text. Check both lines by eye for the same reasons. Here a preparation is the herald result after the mask.

Each probability divides the expected terminal pair by all terminal shots of that group, including terminal Other or f. Linear keeps every shot. Circle drops herald Other and centroid3 drops herald f. If both qubits have usable confusion matrices, both readouts are corrected and the color bar says **Readout corrected**.

## Next step

Analyze makes the same two proposals as the [standard entry](../conditional_spectroscopy_flux_dep/guide.md#next-step): the coupler's flux offset and the period of the scanned source. Then choose a bias, recalibrate both qubits there, and measure the four frequencies with [Heralded conditional spectroscopy](../conditional_spectroscopy_heralded/guide.md).

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
