# Constructive relative phase

**Readers:** operator, agent. Find the relative phase that maximizes the return oscillation rate for a fixed two-line drive pair.

The return is a classified proxy, not a gate fidelity or direct leakage population.

## Sequence and key settings

Each shot runs **optional Reset → Xπ on both qubits → simultaneous two-line drive → double Xπ contrast → terminal mux readout**. Scan Qubit2 phase relative to Qubit1 and the common envelope duration.

### Prepare the form

- Check [bindings and tone order](../guide.md#bind-qubit-positions-and-readout-tones), calibrated **Qubit1 Xπ**, **Qubit2 Xπ**, and full **Mux readout** with matching GE circles and GE Post radii.
- **Gate** reads `$coupler.module.cz` and checks that it names the bound qubits in Qubit1/Qubit2 order. Choose **Convert to inline** on Gate to edit its pulses for one run. If the slot is missing, fill both cosine pulses' RF frequency, signed gain, Nyquist zone and envelope length. The template takes each generator from its qubit wiring. Use independent generators with matching frequency, length and pre-delay. The sequence waits for both post-delays. Choose the carrier from conditional spectroscopy and keep each signed gain fixed.
- **Qubit2 relative to Qubit1 drive phase** (deg) sets `Qubit2.phase = source Qubit1.phase + sweep phase`; Qubit1 remains the reference. Open and Defaults start with 51 editable points from −180° to 180°. Adjust the sweep to resolve a maximum. **Common waveform envelope duration** (µs) starts without endpoints. Set positive endpoints that cover an oscillation; keep the spacing < `1/(2 × fastest expected rate)`. Without resolved rates there is no phase candidate.
- Blank **Reset** omits reset. To filter shots, use [mux herald and check its wait](../guide.md#herald-reset-and-dedicated-heralded-entries). Points can appear before the final round.
- Recipe `two_qubit_constructive_phase`: omission of scan or acquisition inputs keeps the form values. Null `relative_phase_range` or `duration_range` clears its Start and Stop; null `relative_phase_points`, `duration_points`, `reps` or `rounds` passes to the form. Unrepaired required blanks fail `check_ready` after overrides, before Run. See [shared recipe inputs](../../../recipes/two-qubit-guide.md#shared-inputs) for bindings, tab reuse and overrides.

## Read the figures

- **Run and Analyze maps:** terminal P(g,g) over relative phase and duration, out of all nine retained classes. The connected points in **terminal probabilities** show the measured probabilities, not a fit. The trace uses the measured phase nearest the proposal (first measured phase if none) and combines all outcomes except g,g and e,e into one trace. It does not identify any one higher-level state.
- **Duration slices** compare measured return and cosine fits. Each trace needs data with retained shots at all durations. Measured probabilities here and in the terminal trace use ±1 shot SEM (sample SD of the class indicator / √N retained shots), not fit SE or round variation. Maps have no cell bars.
- **Duration-fit rates**: a rate below 1/duration span is marked unresolved and excluded from the interference fit. Fit SE bars on selected rates are in MHz; a missing fit is not rate zero. **Rate² versus relative phase** uses the propagated bars `2 × rate × rate SE` in MHz² for display, not for weighting.

### Fit the relative phase

The fit `rate² = A + B cosφ + C sinφ` gives the maximum-rate phase `atan2(C,B)`. It needs more than three identifiable phase slices with full-rank coverage and finite uncertainty; zero modulation also blocks a proposal. R² measures explained rate² variation, normalized RMS divides the residual RMS by the measured rate² span, and relative parameter SE divides SE by fitted magnitude. These do not set an extra cutoff.

## Next step

Writeback proposes the Run's gate at `$coupler.gates.cz` and a second row setting `$coupler.module.cz` to that key. The only changed field is `pulse_qubit2.phase`, set to the Run's Qubit1 phase plus the fitted relative phase. Both pulses are saved inline, preserving other Run fields, including any Inline edits and the two local Z corrections. Use the accepted phase with [Chevron](../chevron/guide.md) to choose the frequency and duration window.

For older files see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
