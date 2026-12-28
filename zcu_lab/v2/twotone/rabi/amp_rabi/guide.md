**Readers:** operator, agent. Sweep the gain of a fixed-frequency, fixed-length drive and fit the oscillation to calibrate π and π/2 gains.

## Sequence and key settings

Optional **Reset** → optional **Init Pulse** → gain-swept **Rabi Pulse** → calibrated **Readout**. Reset and Init Pulse are independent. Leave Init Pulse off for a ground-state scan. To scan from a prepared state, use a calibrated fixed Init Pulse after any Reset. Use a measured drive carrier and check readout timing. A prior π calibration is not needed if the pulse and sweep are set directly.

- Under **Pulse gain**, **Start** and **Stop** default to −0.3 and 1.0, even without a stored X180 gain. Before running, check that both endpoints are within a verified drive gain range for your setup. Use the fit only if the trace spans at least one full oscillation. If needed, adjust the endpoints within that verified range and run again.
- The editable X180 copy starts at `1.5 × X180 length × X180 gain` in µs. This needs finite positive length and finite gain in (0, 1]; invalid input leaves length blank. Without X180, the spectroscopy template starts at gain 1 and length 1 µs. A saved arbitrary waveform keeps its asset and duration; select an editable shape to change the duration.
- **Relax delay** is the wait between shots. The form prefills it with `5 × qubit.t1` (150 µs if T₁ is absent). **Skip points** drops leading gain points before fitting; use it only if those points are distorted.

See [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md) for the shared GUI steps.

## Read the figures

Both plots show mean IQ projected along the trace's principal direction (a.u.; I if undefined), not population, versus gain. One bar is one shot SEM: retained-shot sample SD along that axis divided by √(retained shot count). It is not shot spread, round-to-round scatter or fit error, and does not weight the fit. The Native file keeps the full gain sweep and shot sums, even if Analyze skips leading points. Labber exports one gain-versus-mean-IQ curve for browsing. For older Native files, see [Amp Rabi storage history](../../../../../docs/storage-format-history/2026-12-29-gain-amp-rabi.md#舊檔怎麼讀).

Analyze overlays a cosine. π and π/2 are the gains for half and quarter of a Rabi cycle; their ± values are fit standard errors. R² compares residuals with the variation of included points. It is neither a selection threshold nor gate fidelity. Check the curve across a full period before using the markers.

## Next step

Writeback needs the source Run settings. It proposes `pi_amp` and `pi2_amp`
pulse copies with fitted gains, separate `qubit.module.x180` and `x90`
assignments, and `qubit.ext.pi_product = fitted π gain × source pulse length`.
A fitted gain above full scale (1) omits that pulse and slot only. Analyze
still shows the graph and fitted gains. `pi_product` still uses the fitted π
gain, with a note if that gain exceeds full scale.

### Prepared-state amplitude Rabi

For a prepared 3–2 scan, record the gain with its carrier, channel and duration instead of replacing your 0–1 pulses.

For `amplitude_rabi`, null disables **Reset**. Null **Readout** or **Rabi Pulse** fails during selection, before overrides. Null frequency, length, `gain_range` (both endpoints), Expts, Reps or Rounds leaves a blank; unresolved required blanks fail readiness before Run. Null **Skip points** fails at Analyze.
