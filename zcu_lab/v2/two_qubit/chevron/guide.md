# Rabi chevron

**Readers:** operator, agent. Find the frequency and the pulse length at which the two CZ drives turn your chosen state through one full turn, and save both in the CZ gate.

Both lines drive the same transition at one shared frequency. On resonance, the population leaves the target state most completely and takes longest to come back. Off resonance, less of it leaves and it returns sooner. This entry finds the resonance and how long one full turn takes there.

## Sequence and key settings

Each shot runs **optional Reset → prepare the target state with I/Xπ → both CZ drives together → Xπ on both qubits together → terminal mux readout**. States name Qubit1, then Qubit2. If the drives leave the target alone, gg reads ee, ge reads eg, eg reads ge and ee reads gg. The figure shows the probability of reading that pair in the same shot. It is a return signal, not the coupler excitation probability or a gate fidelity.

### Prepare the form

- **Calibrations come from the library.** Run uses both qubits' `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. The two qubits can use different classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, only the shots that start in gg prepare the target state, which lowers the contrast. To keep only those shots, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Target state** starts at ee. Choose the state whose transition you picked in [Conditional spectroscopy](../conditional_spectroscopy/guide.md).
- **Gate** starts at `$coupler.module.cz`. The scan replaces the frequency and length of both pulses; gains, phases and the other settings stay as they are. Set the Qubit2 phase with [Constructive phase](../constructive_phase/guide.md) first. Without a saved gate, the form starts an inline cosine template with each gain at that qubit's Xπ gain ÷ √2. These gains are only a starting point and do not mean that both lines drive equally hard. Fill in each pulse's NQZ and length.
- **Common CZ drive frequency** has 31 points and reaches 3 ÷ gate length to each side of the saved gate frequency. A gate at 5800 MHz that lasts 0.5 µs starts at 5794 to 5806 MHz.
- **Common waveform envelope duration** has 101 points from 0.03 µs to three times the saved gate length, about three full turns. With flat-top pulses it starts at least 10 ns above the rise and fall together.

Without a saved gate, or with an Arb waveform, the endpoints of both sweeps are blank. Arb pulses cannot be scanned; select another waveform.

The generator rounds the duration step down to whole clock cycles, about 1.7 ns at 600 MHz. A short scan with many points therefore ends early: 101 points from 0.03 to 0.30 µs stop at 0.197 µs. The figure and the file use the lengths actually played. If the scan ends too soon, or **Run** reports a step smaller than the available resolution, lower **Expts**. Keep the step below `1/(2 × fastest expected rate)`.

Constant and flat-top drives scan the durations in hardware, so the whole map appears after each round. Other waveforms are measured one duration at a time, and the map fills from the bottom.

## Read the figures

**Run** shows the return probability over frequency and duration. The dark bands are the times when the state is away. They are darkest and farthest apart at the resonance and bend down on both sides.

The Run saves each qubit's class labels and confusion matrix, if present. The figure says **Readout corrected** when both saved matrices can be used. Otherwise it shows the measured fractions. In **Analyze**, turn off **Readout correction** to use those fractions even when both matrices are usable. Shots classified as Other or f count in the denominator either way. Corrected values can fall outside 0–1.

**Analyze** repeats the map and adds two fits. Below the map is the return averaged over all durations. To its right is the oscillation at the measured frequency nearest the resonance. The red dashed line marks the resonance and the purple dashed line marks one full turn. The title gives both values with their fit standard errors.

### Find the resonance

A Lorentzian is fitted to the dip of the averaged return. A frequency that lacks a duration is left out, and at least six complete frequencies are needed.

A dip must stand out from the scatter between neighboring frequencies. With few frequencies, a clear dip changes so much from point to point that it is rejected too. Keep at least 21 points across the scan. If the lowest point lies at an edge, move the scan.

### Find one full turn

A cosine is fitted to the oscillation. One full turn is the total envelope length at which its phase reaches 360°.

- **Fit decay envelope** starts on and lets the oscillation shrink over time. Without it, the length comes out wrong as soon as the oscillation fades: for square pulses with a 500 ns turn that fade to 1/e in 0.75 µs, it is about 5 ns too long. Turn it off only if the scan is too short to show the decay and the fit is unstable. With decay, the return peaks slightly before the turn is full.
- **Fit phase offset** starts on for flat-top pulses and off for all others. The ramps turn the state less than their length suggests, so the first turn takes longer than the later ones. With 40 ns of ramps in total, a 220 ns turn would come out about 10 ns short with the phase fixed.

The oscillation is read at a measured frequency, not exactly at the resonance. That makes the length slightly short: at most 0.5% in the starting scan of a square pulse, or 2.5 ns in 500 ns. The standard error does not include this. For a closer value, narrow the frequency scan around the resonance and run again.

If one value cannot be found, the title gives the reason and the map stays. A turn longer than the scan is not reported; extend the duration scan. No limit is set on the standard error or on how well the curve follows the points. Check both fits by eye before you use the values.

## Next step

If both values were found, two rows are proposed. One saves this Run's gate to `$coupler.cz` with both pulses at the resonance frequency and one full turn long. The other points `$coupler.module.cz` to that gate. Gains, phases and every other setting are those of this Run's gate. If either value is missing, nothing is proposed. Select both rows and click **Apply Selected**.

The gate keeps its two local Z corrections, but they belong to the old frequency and length. **Remeasure [Local Z](../local_z/guide.md) after changing the gate**, once the amplitude is also set.

To see whether another state is also driven, run the same ranges with that state as **Target state**. Its map should stay bright around the frequency and length you chose.

Then hold the frequency and length fixed and set the amplitude with [CZ amplitude](../cz_amplitude/guide.md).

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). Files from before **Target state** existed open as ee. For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
