**Readers:** operator, agent. Run the one-tone flux sweep and review the symmetry points.

# One-tone flux dependence

Track a resonator notch versus DC bias to locate fluxonium half- and integer-flux symmetry points.

## Sequence and key settings

Set DC bias → sweep absolute readout RF → at each frequency play one readout pulse and integrate its demodulated IQ. Average the shots at each frequency before moving to the next bias.

- Bind qubit and resonator. Use [lookback](../../lookback/guide.md) for flight time and [one-tone spectroscopy](../freq/guide.md) for a low-gain center and linewidth. Check the Readout channels and ADC window. **Trig offset** starts at flight time + `5/(2π·κ)` µs for κ in MHz, or flight time alone without κ. Pulse length covers trigger plus **RO length** (template length minus 0.03 µs), and is at least the template length. Without flight time, trigger and pulse length are required blanks.
- **Post-delay** lets the cavity empty. Start at `5/(2π·κ)` µs; to calibrate this wait, compare herald → nominal Xπ with a longer wait.
- **Flux-bias device** starts from the qubit binding and **Bias unit** from that source's captured native unit. Verify both. **Flux bias** starts from integer toward half with 10% padding on both sides. The saved offset and periods are evaluated at the other devices' captured values, with missing values counted as zero. Missing offset or selected period leaves the bounds blank. Use approved device-native bounds, not Φ₀.
- **Readout RF frequency** starts at the captured resonator center ± one linewidth. Use absolute MHz and keep the notch inside the window over the whole bias span. Keep Readout gain below the drive-dependent frequency shift.

For tab setup, refreshing sources, applying and saving, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).

## Read the figures

Live shows `|mean(I + iQ)|` (a.u.) versus bias and absolute RF (MHz), with a cut at the latest bias. Blank columns are unmeasured, not zero. Neither panel shows population or shot SEM.

**Analyze** draws the same magnitude map and marks half flux in red and integer flux in blue. How the guesses, **Auto align** and **Align on** work is in [`zcu_lab/v2/operator-workflow.md` › Place flux lines](../../operator-workflow.md#place-flux-lines). The notch should turn at each line and look the same on both sides of it. Symmetry does not tell half flux from integer flux, so check that against the expected spectrum.

**Bias period** is twice the distance between the lines in source units, not a fitted parameter with a standard error. If a symmetric point lies near the scan edge, extend the bias range. If the notch is clipped there, extend the RF window. A loaded file without its settings shows device units, starts with blank guesses, proposes nothing and omits Reps × Rounds.

## Next step

With a compatible capture and Run device snapshot, writeback offers the swept device's signed period, qubit offset, and a raw calibration record. See the [flux writeback rules](../../../recipes/mux-guide.md#picker-handoff-and-selected-writeback). Offset is preselected. Its note lists contributions from other calibrated devices at Run start.

Recompute the integer bias from the accepted calibration at the other devices' current values. Verify it with a narrow one-tone sweep before two-tone spectroscopy.

## Recipe inputs

`onetone_spectrum_over_flux`: the schema requires non-null `flux_device`, `flux_unit`, `flux_range` and `flux_points`. Before Run, the recipe rejects identical bias endpoints or a unit that does not match the usable cached device unit, including explicit `native` where applicable.

Supply `center_mhz` and `span_mhz` together or omit both. Only one supplied returns `needs_parameters` before Run; if either is null with both supplied, both endpoints clear. Null `gain`, `freq_points`, `reps` or `rounds` passes to the Run Form; any unresolved required input fails readiness after overrides. Null `readout_ref` is rejected selecting the required Readout, before Run.

`integer_guess`, `half_guess`, `auto_align` and `align_signal` set the four Analyze settings. An omitted guess uses this Run's calibration; null draws only the map. If Auto align fails, the recipe asks nothing, saves the data and gives the reason in `alignment_failure`. Look at the figure, then repeat only the analysis, for example `tab_analyze(tab, params={"integer_guess": …, "half_guess": …, "auto_align": false})`.
