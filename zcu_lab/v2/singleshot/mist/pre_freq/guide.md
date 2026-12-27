# MIST preparation-frequency sweep

**Readers:** operator, agent. Set up and interpret the MIST preparation-frequency sweep.

Measure how a variable-frequency preparation changes populations under a fixed MIST drive.

## Sequence and key settings

Optional **Reset** → **Preparation pulse** at the swept RF frequency → **Optional π pulse** → fixed **MIST tone** → **Readout**. Unlike the MIST probe-frequency sweep, the MIST tone is not scanned.

- Before Run, use Pulse **Readout** (not Mux) with a circle and positive radius under **Advanced**. Run requires Other, which neither linear nor centroid3 can report. Obtain a missing radius from [GE Post-Analysis](../../ge/guide.md).
- **Preparation RF frequency** starts at qubit frequency ± 1.5 × qubit linewidth, at 51 points. The **MIST tone** starts at resonator frequency. Check both pulse gains and durations; enable **Optional π pulse** only for the intended preparation, using a calibrated π pulse.
- **Relax delay** starts at 5 × ordinary T1 (150 µs if absent; blank if invalid). Adding reset does not shorten it automatically.

## Read the figures

Other includes shots outside both decision circles or tied, not identified leakage.

Live shows classified fractions. Analyze corrects them only with the confusion matrix saved with this result; without it, expect classified fractions, not corrected populations. Later library or form edits do not alter that result's correction. Compare the three traces versus preparation RF frequency. The lines join measured fractions, not fits. Bars show ±1 shot SEM from the g/e/Other counts at each point, not fit error or round-to-round scatter. Analyze uses the linear correction without clipping, so estimates can be below 0 or above 1. It propagates shot-count covariance with the saved calibration matrix treated as known. Fewer than two shots or missing counts leave no bar.

If the saved matrix is singular or solving it gives a nonfinite value at a valid point, Analyze logs one warning and uses classified populations for the whole scan. An unavailable shot SEM bar does not by itself disable correction.

## Next step

If the feature touches a frequency limit, recenter at its RF frequency and extend until the neighboring baseline is visible. No calibration is written. Load cannot convert older files without class counts; acquire again.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
