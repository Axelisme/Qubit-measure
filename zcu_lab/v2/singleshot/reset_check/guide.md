# Single-shot reset check

**Readers:** operator, agent. Run the single-shot reset check and compare the branches.

Compare populations with and without a tested reset across a qubit drive gain sweep.

## Sequence and key settings

Each independent branch starts with optional **Reset** and then applies one of three sequences before **Readout**: Rabi; Rabi → **Tested reset**; or Rabi → **Tested reset** → Rabi. The two Rabi pulses use the same swept gain.

- Use a calibrated Pulse **Readout** (not Mux). Linear reports g and e, circle (with a positive radius) also reports Other, and centroid3 also reports f.
- Include the intended π gain in **Qubit drive gain**. Stop starts at the smaller of 4 × stored π gain and 1.0. **Reps** are shots per gain per branch per round.
- **Relax delay** starts at 5 × ordinary T1 (150 µs if absent; blank if invalid). Adding reset does not shorten it automatically. Match preparation and wait conditions across comparisons.

## Read the figures

Compare the three panels at the same gain, especially the intended π gain. The reset-only panel reports mean and maximum sampled P(e) and the gain with the largest P(e). Only circle readout gives a value for `max_p_other`. For linear and centroid3, the JSON summary stores `null`. Other includes shots outside both circles or tied. Neither Other nor branch contrast establishes leakage or reset-channel fidelity.

Live shows raw fractions. Analyze uses the readout correction table stored with the selected run's counts; without a usable table it shows classified fractions. Bars show one shot SEM from the retained counts at each gain, estimating the sampling uncertainty of the class probabilities. Analyze does not clip the corrected estimates to [0, 1]. It propagates shot-count covariance with the saved calibration matrix treated as known. Fewer than two retained shots give no bar. The bars do not show fit errors, histogram intervals or round-to-round variation.

If the saved matrix is singular or solving it gives a nonfinite value at a valid point, Analyze logs one warning and uses classified populations for the whole scan. Analyze still reports reset statistics. An unavailable shot SEM bar does not by itself disable correction.

## Next step

If P(e) is low in the no-tested-reset branch at the intended π gain, check the π pulse before judging reset. No calibration is written. Load rejects old files without class labels. Collect raw IQ separately if you need to refit readout.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
