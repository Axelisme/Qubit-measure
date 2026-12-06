**Readers:** operator, agent. Use the FFT of the Ramsey fringes to compare qubit frequency shifts at different resonator tone gains.

## Sequence and key settings

Calibrate the qubit frequency, π/2 pulse and readout first. Optional **Reset** → start the fixed-length **Stark resonator tone** and the Ramsey branch together (settling delay → π/2 → free evolution → π/2) → read out after both branches end. Check the timing so the Stark tone covers the intended part of the Ramsey sequence.

- **Stark tone gain** is sampled uniformly in gain² and then quantized. A wider **Free evolution time** scan resolves smaller frequency differences. To resolve Δf MHz, use a span of at least about 1/Δf µs. If the fastest fringe is f MHz, use a step smaller than 1/(2f) µs to avoid aliasing. Aim for at least 10 points per cycle to read the fringes.
- **Phase-ramp detune** applies only to the second π/2 pulse. The phase increment is `360° × detune (MHz) × delay (µs)`.
- **FFT reference frequency** defaults to the ramp detune from the Run, or 0 MHz if there is no source value. Changing it affects only Analyze. The display spans the reference ±5 MHz. **Stark gain cutoff** excludes gains at or above the setting.

See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.

## Read the figures

The left Run plot uses gain and free evolution time between the two π/2 pulses as its axes. Color is the principal-axis IQ projection (a.u.), not population. The right plot compares fringes at the two most recent gains. Blank areas lack data.

The top Analyze plot keeps the time-domain contrast map. The bottom plot shows gain² versus frequency offset (MHz) from the reference. Each gain's FFT magnitude is normalized by its own maximum, so do not compare intensity across gains. The 2D plots have no pointwise shot SEM.

Use low gain as a reference and track the same ridge. Actual peak frequency = reference + offset. For example, 1 MHz + 0.7 MHz = 1.7 MHz. Zero offset does not mean zero Stark shift.

## Next step

If the peak reaches a ±5 MHz edge, shift the reference and analyze again. This experiment does not fit T₂ or a Stark coefficient and does not write back.
