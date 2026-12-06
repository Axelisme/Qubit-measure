# Local Z

**Readers:** operator, agent. Measure each qubit's local phase per CZ and obtain the pair of opposite-sign corrections.

The same Run uses each qubit in turn as the target.

## Sequence and key settings

Each shot runs **optional Reset → target Xπ/2 → n two-line CZs → X or Y projection → terminal mux readout**. The other qubit gets no preparation pulse. X and Y use independent shots, with projection phases of 0° and 90° relative to preparation.

- Check [positions and full mux order](../guide.md#bind-qubit-positions-and-readout-tones), calibrated Xπ/2 pulses, and the target tones' GE circles and GE Post radii. Choose CZ amplitude and frequency before measuring local Z. **Gate** comes from `$coupler.module.cz`. When the form opens, check the two component names in the gate against the bound positions. The two CZ pulses use different generators and share a carrier, envelope length and pre-delay. Each Xπ/2 uses the corresponding CZ generator. The gate's corrections may be blank. This experiment does not apply them.
- Set **CZ gates per shot** to at least three consecutive increasing nonnegative integers, by default [0,1,2,3,4]. At n=0, no CZ plays, providing the baseline. Keep the expected phase step between adjacent counts below 180°. An extra full turn per gate cannot be identified.
- Leave **Reset** blank to omit it. For mux herald, see [readout and wait](../guide.md#herald-reset-and-dedicated-heralded-entries). Only terminal shots that pass the filter are used.
- Recipe `two_qubit_local_z`: omitting `gate_count`, `reps` or `rounds` keeps the form value. Explicit null passes through to the form. If required values remain blank after overrides, `check_ready` fails before Run. See [shared inputs](../../../recipes/two-qubit-guide.md#shared-inputs) for bindings, tab reuse and overrides.

## Read the figures

- **Local Z · Bloch rotation and phase per CZ** shows both targets' rotation as vectors labeled by n in the left panel. The dashed line is the unit circle. The arrow tips are measured X/Y, not normalized to the circle. The right panel unwraps each target's `atan2(σ_Y, σ_X)` along n and overlays a count-weighted line. The legend lists the slope in phase per CZ, the slope standard error (SE) and the opposite-sign correction. Missing points, half-turn ambiguity or the absence of positive phase variance prevents a correction for that target.
- **Local Z · Accumulated phase (Live)** shows a point only if both projections have retained shots and the contrast is nonzero. It does not connect across missing points or half-turn ambiguities, and does not fit.
- **Local Z · X/Y contrast (Live)** shows the X/Y vector length for each qubit as n changes. Contrast bars in Live and Diagnostics show ±1 shot SEM. They propagate sampling uncertainty in the independent X/Y projection means along the vector direction. At exactly zero length, the bar uses the larger projection SEM. If either projection has fewer than two retained shots or lacks a variance, the plot still shows any calculable length without a bar. The bars do not include classifier or fit-parameter uncertainty.
- **Local Z · Diagnostics** shows X/Y `σ = (N_e − N_g) / N_total` by target in the top row. Other counts as zero in the numerator and stays in the denominator. The bottom row compares the two vector lengths (contrast) and signed residuals (measured phase minus fitted phase). Check residuals against n for systematic departures from the linear model. R² is the fraction of phase variation the line explains. Normalized RMS is the residual RMS divided by the measured phase span. Relative SE in the summary is parameter SE divided by the absolute parameter value. When contrast is weak, check the X/Y bars before interpreting the phase.

X/Y bars are the retained-shot sample SD divided by √N. Phase bars propagate multinomial X/Y count variance through `atan2`. They reflect shot sampling error only, not classifier calibration uncertainty, round-to-round spread or slope SE. If either projection has only one retained shot, the plot keeps any calculable phase point but omits its bar. With a Run or Load capture, the Analyze legend can list component names. Their positions remain Qubit1 and Qubit2.

## Next step

`correction = −slope` in degrees, with no further wrapping. Writeback only proposes a change if both components are valid. The first row writes the complete gate played in that Run to `$coupler.gates.cz`. It replaces only the two corrections with the fitted values and saves both pulses inline. The second row points `$coupler.module.cz` to that gate. Apply both rows together so later RB uses the updated corrections from the slot. Remeasure after changing CZ gain, frequency, duration, waveform, relative phase or the DC operating point. A slope from a thermal ensemble is not a pure-state phase or fidelity.

Analysis uses the source cfg. For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
