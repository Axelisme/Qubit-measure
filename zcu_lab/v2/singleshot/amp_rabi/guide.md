# Single-shot amplitude Rabi

**Readers:** operator, agent. Set up and interpret a single-shot amplitude Rabi sweep.

Sweep qubit drive gain and measure Rabi oscillations from single-shot IQ.

## Sequence and key settings

Optional **Reset** → **Qubit drive pulse** at the swept gain → **Readout**. Run retains raw IQ.

- Scan **Qubit drive gain** over a full oscillation. **Start** and **Stop** default to −0.3 and 1.0, even without a stored π gain. For a stored π pulse with scalar length, the editable drive copy starts at `1.5 × π length × π gain`. Invalid length or gain can leave length blank. An absent π pulse starts the probe at gain 1 and length 1 µs; verify both. With a stored arbitrary waveform, select a different waveform to edit duration.
- Use a single ADC: Pulse or one-tone Mux **Readout**. Raw acquisition and fitting work without a classifier; only the live preview stays off. The classifier under **Readout → Advanced** determines the live curves: g/e for linear, g/e/Other for circle, or g/e/f for centroid3. If the circle radius is missing, apply [GE Post-Analysis](../ge/guide.md) before Run.
- **Initial State** describes the predominant state before the drive, not the state at the first sampled gain. **Reps** are shots per gain per round; **Rounds** add shots to each point. **Relax delay** starts at 5 × ordinary T1 (150 µs if absent; blank if invalid). Reset does not shorten it automatically.

## Read the figures

Analyze jointly fits the Rabi oscillation and the g/e readout distributions, with a constant oscillation amplitude and phase fixed at zero. The period gives the π gain (half a period) and π/2 gain (a quarter period), measured from zero gain.

Use Live to check population contrast and Analyze to compare class fractions with the joint-fit curves and locate π and π/2. Bars show one shot SEM from the retained class counts at each gain. They estimate the sampling uncertainty of that point's class probabilities. Fewer than two retained shots give no bar. The bars do not show fit errors, histogram widths or round-to-round variation.

Use the projected IQ histogram and fitted confusion matrix to check g/e separation. Negative log-likelihood is the fit objective, not a population error or acceptance threshold. The matrix's Other row is fixed by the model; Other is a rejected class, not an identified leakage level.

## Next step

If the scan misses a full oscillation, widen it before relying on the fitted gains. A valid joint fit with finite calibration can propose a full circle classifier on the bound readout module (on the sole tone for Mux); it does not write the drive gain. The measured readout settings must match the captured module apart from its classifier.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
