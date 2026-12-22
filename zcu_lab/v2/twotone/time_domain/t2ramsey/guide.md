**Readers:** operator, agent. Measure free-evolution coherence and use a resolved Ramsey fringe to check the qubit frequency.

## Sequence and key settings

Optional **Reset** → calibrated **π/2 pulse** → swept **Free-evolution delay** → second π/2 with a phase ramp → calibrated **Readout**. Both π/2 pulses use the same RF carrier. The ramp changes only the phase of the second pulse as the delay increases.

- Confirm the π/2 pulse carrier and readout timing before Run. For an inline π/2 pulse, **Gain** is signed amplitude as a fraction of DAC full scale, not a rotation angle. **NQZ** selects the generator Nyquist zone; match it to the calibrated output band. **Mixer freq** is the digital mixer setting, not the RF carrier or IF. Leave it blank only when no generator mixer setting is needed. **Phase** is the authored carrier phase in degrees; the ramp adds to it on the second pulse.
- For **Free-evolution delay**, the form prefills **Start** at 0 µs and **Stop** at `3 × qubit.t2r` when T₂* is stored. If **Stop** is blank, fill it in before Run. Aim for a window about three times the expected T₂* so the fit sees most of the decay. The `t2ramsey` recipe keeps the Form value when `max_delay_us` is omitted; set `max_delay_us` to override **Stop**.
- For a fringe fit, take **at least 10 points per fringe**: at `f` MHz, set **Step** ≤ `1/(10 × |f|)` µs. The default **Expts** stays at 101. Increase it if the observed fringe, which includes drive–qubit frequency mismatch, is too fast for this spacing. Sparse points can hide cycles or show an aliased, slower fringe.
- **Detune ratio (fringes/step)** sets the second pulse phase ramp. Positive advances phase, negative reverses it; requested ramp in MHz = ratio ÷ Step (µs). Use a known positive ramp large enough to stay on the positive-frequency branch when calibrating frequency.
- **Fit fringe** and **Fit phase offset (fringe only)** start on. Turning the latter off fixes the phase to 0° or 180° based on the shortest-delay IQ. On resonance, set the ratio to zero and turn off **Fit fringe** for a decay-only measurement.
- **Relax delay** starts at `5 × qubit.t1` (150 µs if T₁ is absent). In the acquisition budget, **Reps** is per delay per round; **Rounds** limits complete passes.

For `t2ramsey`, null disables **Reset**, but null **Readout** or **π/2 pulse** fails during selection, before overrides. Null delay Stop/Expts, Detune ratio, Reps or Rounds leaves a blank; required blanks left after overrides fail readiness before Run. Null for **Fit fringe** or **Fit phase offset (fringe only)** is not a Boolean and fails at Analyze after acquisition; omit the input to keep its value.

See [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md) for the shared GUI steps.

## Read the figures

Live and Analyze plot the principal-axis projection of mean IQ (a.u.; I if the axis is undefined), not population, against delay in µs. Each bar is one **shot SEM**: retained-shot sample standard deviation along that axis divided by √(retained shot count). It is not shot spread, round-to-round scatter or a fit error. Points without shot statistics or with fewer than two shots have no bar; mean-only files can still load and fit.

The envelope decay gives T₂*. The fringe frequency measures the magnitude of the combined phase rates from the drive–qubit frequency mismatch and the applied ramp.

Analyze overlays the fitted model and reports T₂* and (for a fringe fit) fringe frequency with fit standard errors. R² compares residuals with measured variation; it is not an acceptance threshold. Check that the fit follows the data across the window and that its uncertainty supports the intended correction. **Applied detune** is the same Run's realized phase ramp after rounding, not the fitted fringe frequency. **Reps × Rounds** is the configured budget.

## Next step

Writeback proposes `qubit.t2r` and, when source carrier and applied detune are available for a fringe fit, `qubit.freq`; it does not retune a saved pulse.

The longest T₂* the fit reports is ten scan spans. If T₂* stops there, scan longer to measure it; the fringe frequency stays usable. `qubit.t2r` and its sample then stay unchecked, as they do if the T₂* error exceeds half its value, R² is below 0.9 or the residuals exceed a tenth of the signal span. The note gives the reason.

For a resolved positive-branch fringe, use the π/2 **Frequency** from the same Run: `qubit.freq = source carrier + Applied detune − fringe frequency` (MHz). Writeback leaves the candidate unchecked if the fringe is faster than the applied ramp or its standard error exceeds the fringe rate. The note lists each reason. An unsigned fringe alone cannot resolve the sign. If the branch is unclear, repeat with a different known positive ramp and verify that the fringe increases by the same amount as the ramp. Recalibrate the pulse at the new carrier. A reopened file without the recorded ramp does not offer a frequency correction; do not substitute the current form's detune.
