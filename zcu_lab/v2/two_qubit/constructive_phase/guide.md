# Constructive phase

**Readers:** operator, agent. Find the phase between the two CZ drives at which they add up most strongly on the transition you chose, and save it in the CZ gate.

The two lines drive the same transition. Their relative phase decides whether they add or cancel, so it changes how fast the population leaves the target state and returns. This entry measures that rate at each phase and proposes the phase where it is highest.

## Sequence and key settings

Each shot runs **optional Reset → prepare the target state with I/Xπ → both CZ drives together → Xπ on both qubits together → terminal mux readout**. States name Qubit1, then Qubit2. If the drives leave the target alone, gg reads ee, ge reads eg, eg reads ge and ee reads gg. The figure shows the probability of reading that pair in the same shot. It is a return signal, not the coupler excitation probability or a gate fidelity.

### Prepare the form

- **Calibrations come from the library.** Run uses both qubits' `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. The two qubits can use different classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, only the shots that start in gg prepare the target state, which lowers the contrast. To keep only those shots, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Target state** starts at ee. Choose the state whose transition you picked in [Conditional spectroscopy](../conditional_spectroscopy/guide.md).
- **Gate** starts at `$coupler.module.cz`. The scan replaces both pulse lengths and the Qubit2 phase, and **CZ drive frequency** replaces both frequencies. The other settings stay as they are. Without a saved gate, the form starts an inline cosine template with each gain at that qubit's Xπ gain ÷ √2. These gains are only a starting point and do not mean that both lines drive equally hard. Fill in each pulse's NQZ and length.
- **CZ drive frequency** is the RF of both pulses. It starts at the saved gate's frequency. Enter the center of the transition you picked in [Conditional spectroscopy](../conditional_spectroscopy/guide.md).
- **Qubit2 relative to Qubit1 drive phase** covers −180° to 180° with 51 points. Run plays Qubit2 at the Qubit1 phase plus this value.
- **Common waveform envelope duration** has 101 points from 0.03 µs to three times the saved gate length, about three full returns. With flat-top pulses it starts at least 10 ns above the rise and fall together. Without a saved gate, or with an Arb waveform, the endpoints are blank. Arb pulses cannot be scanned; select another waveform.

The generator rounds the duration step down to whole clock cycles, about 1.7 ns at 600 MHz. A short scan with many points therefore ends early: 101 points from 0.03 to 0.30 µs stop at 0.197 µs. The figure and the file use the lengths actually played. If the scan ends too soon, or **Run** reports a step smaller than the available resolution, lower **Expts**. Keep the step below `1/(2 × fastest expected rate)`.

Constant and flat-top drives scan the durations in hardware, so the whole map appears after each round. Other waveforms are measured one duration at a time, and the map fills from the bottom.

For the recipe, see [`two_qubit_constructive_phase`](../../../recipes/two-qubit-guide.md#two_qubit_constructive_phase).

## Read the figures

**Run** shows the return probability over phase and duration. The bright and dark bands bend. They reach their lowest durations at the phase where the oscillation is fastest.

The Run saves each qubit's class labels and confusion matrix, if present. The figure says **Readout corrected** when both saved matrices can be used. Otherwise it shows the measured fractions. In **Analyze**, turn off **Readout correction** to use those fractions even when both matrices are usable. Shots classified as Other or f count in the denominator either way. Corrected values can fall outside 0–1.

**Analyze** repeats the map above the fitted oscillation rate at each phase, with its fit standard error. The red dashed line in both panels marks the fastest phase. The title gives that phase, its standard error and R².

### Fit the relative phase

1. Each phase gets its own cosine fit over duration. A phase has no point if a duration is missing, or if its rate is below 1 / duration span, because the scan then covers less than one oscillation.
2. The rates are fitted with `rate² = A + B cosφ + C sinφ`, and the maximum gives the phase. This needs more than three phases with a rate.

Phases 360° apart are the same setting. The result is the one nearest the middle of your scan. It can lie outside a scan that is narrower than one turn; scan around it before you use it.

No limit is set on R² or the standard error. If the points do not follow the curve, or the error is tens of degrees, the phase is not usable even though a number is shown. Check **Target state**, the drive frequency and the shot count first.

If no phase can be found, the title gives the reason, and the map and any fitted rates stay. If most phases have no rate, extend the duration scan.

## Next step

If a phase was found, two rows are proposed. One saves this Run's gate to `$coupler.cz` with a new `pulse_qubit2.phase`, equal to the Qubit1 phase plus the fastest phase. Its frequency is the **CZ drive frequency** of this Run. The other points `$coupler.module.cz` to that gate. The pulse lengths and every other setting are those of this Run's gate. Select both rows and click **Apply Selected**.

The gate keeps its two local Z corrections, but they belong to the old phase. **Remeasure [Local Z](../local_z/guide.md) after changing the phase**, once the frequency, duration and amplitude are also set.

To see whether another state is also driven, scan it with [Chevron](../chevron/guide.md). Then use Chevron on the target state to choose the drive frequency and duration.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). Files from before **Target state** existed open as ee. For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
