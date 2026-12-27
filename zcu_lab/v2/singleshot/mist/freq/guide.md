# MIST probe-frequency sweep

**Readers:** operator, agent. Set up and interpret the MIST probe-frequency sweep.

Locate changes in single-shot g/e/Other probabilities versus the MIST tone's RF frequency.

## Sequence and key settings

Optional **Reset** → optional **Initial preparation pulse** → **MIST tone** at the swept frequency → **Readout**.

- Before Run, use Pulse **Readout** (not Mux) with a circle and positive radius under **Advanced**. Run requires Other, which neither linear nor centroid3 can report. Obtain a missing radius from [GE Post-Analysis](../../ge/guide.md).
- **MIST drive RF frequency** starts at resonator frequency ± 1.5 × stored resonator linewidth. Include off-feature points on both sides. Set **Reps** and **Rounds** to sample each probability sufficiently.
- **Relax delay** starts at 5 × ordinary T1 (150 µs if absent; blank if invalid). Adding reset does not shorten it automatically.

## Read the figures

Other includes shots outside both decision circles or tied; it does not identify a leaked level.

Live shows classified fractions. Analyze corrects them only with the confusion matrix saved with this result; without it, expect classified fractions, not corrected populations. Compare the three traces on the same RF axis to locate resonances or loss features. The lines join measured fractions, not fits. Bars show ±1 shot SEM from the g/e/Other counts at each point, not fit error or round-to-round scatter. Analyze uses the linear correction without clipping, so estimates can be below 0 or above 1. It propagates shot-count covariance with the saved calibration matrix treated as known. Fewer than two shots or missing counts leave no bar.

If the saved matrix is singular or solving it gives a nonfinite value at a valid point, Analyze logs one warning and uses classified populations for the whole scan. An unavailable shot SEM bar does not by itself disable correction.

## Next step

If a feature hits a frequency limit, center the next sweep on its RF frequency and extend the window until neighboring baselines are visible. No calibration is written. Load cannot convert older files without class counts; acquire again.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
