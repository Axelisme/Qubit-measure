# Readout-chain length Rabi

**Readers:** operator, agent. Calibrate π and π/2 pulse lengths. This experiment
sweeps drive duration and fits the transition probabilities between consecutive
read pairs, without waiting for the qubit to return to thermal equilibrium.

## Sequence and key settings

One segment plays the Rabi pulse, then reads twice with identical settings.
Eight segments form one cycle. The drive phase offsets are 0°, 0°, 180°, 180°,
repeated twice. The next segment starts from the previous readout; there is no reset.

- Set **Rabi Pulse** to a calibrated drive at fixed carrier and gain. Use
  `const` or `flat_top`; use ordinary length Rabi for other waveforms.
- **Pulse length** sweeps the total duration, including both ramps on a
  `flat_top` pulse. Keep Start longer than the two ramps combined. Stop
  defaults to four times the saved X180 length (1 µs if unavailable).
  Cover at least the first inversion and sample the oscillation across several points.
- Use a calibrated single-tone **Readout**. Leave at least ten cavity decay
  times in its post-delay so residual photons decay before the next operation.
  **Reps** counts cycles at each length per round.

## Read the figures

**Run** updates read-pair correlation after each round. It can dip where the
drive makes little net rotation; it is not an excited-state population.

**Analyze** plots the probabilities to end in g, e, or (if detected) f when
starting in g. Points are per-length inversion estimates with one standard
error at fixed readout parameters. Lines show the fitted oscillation. The two
driven states may be named in the opposite order without changing the lengths.
The fit lets the flip-probability limits vary to absorb pulse imperfections;
those limits are not pulse fidelity.

The fit reports **π length**, **π/2 length**, and **Rabi frequency**. A
fixed phase accounts for the smaller rotation during the ramps, so both
lengths include the correction. Read both lengths in the result box and check the
[π and π/2 markers](../../README.md#脈衝讀出鏈的分析圖) against the measured points. `J/dof` compares model disagreement with
statistical uncertainty; values much above one suggest a poor fit. In a
three-state fit, `f visibility V` is the distance from f to the g–e segment
in noise standard deviations.

## Next step

Check that the scan covers the reported lengths before accepting the calibration.
Writeback proposes the frequency, the two pulses and their `x180` and `x90`
slots, and the π length times the fixed gain. See
[`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared workflow.
