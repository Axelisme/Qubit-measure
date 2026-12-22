**Readers:** operator, agent. Estimate spin-echo coherence time T₂ Echo from the decay of the mean IQ projection.

## Sequence and key settings

Optional **Reset** → π/2 → half delay → refocusing π → half delay → final π/2 → **Readout**. Sweep the sum of the two free-evolution intervals. The midpoint π pulse refocuses slow dephasing, so the echo envelope can outlast Ramsey T₂*. Check the Rabi-calibrated pulses and single-tone readout timing before Run.

- The form prefills **Total echo delay** to `0…3 × qubit.t2e` (µs) when a T₂ Echo value is stored. If **Stop** is blank, fill it in before Run. Aim for a window about three times the expected T₂ Echo so the fit sees most of the decay. The `t2echo` recipe keeps the Form value when `max_delay_us` is omitted; set `max_delay_us` to override **Stop**.
- **Detune ratio (fringes/step)** advances the final π/2 phase, not the drive frequency. Requested detune in MHz is the ratio divided by Step in µs. For fringe frequency *f* in MHz, take at least **10 points per fringe**: use Step ≤ `1/(10 × |f|)` µs and increase **Expts** as you extend the window. Sparse samples can hide or alias the fringe.
- **Fit method** defaults to `decay`; use ratio 0 for a standard echo. Choose `fringe` to fit modulation on the decay envelope. **Fit phase offset (fringe only)** frees the phase instead of fixing it at 0°. For `fringe`, Analyze checks the original detune setting and uses the recorded applied detune only if that setting is missing. A zero value switches the fit to `decay`. If that check yields no finite value, Analyze cannot fit a fringe; select `decay`.
- **Relax delay** starts at `5 × qubit.t1` (150 µs when absent). It sets the wait after each shot.

See [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md) for the shared GUI steps.

## Read the figures

Check Live for a visible decay or fringe as the shots per point accumulate. The horizontal axis is total echo delay (µs). The vertical axis, **IQ projection (a.u.)**, shows the signed projection of mean IQ, not a state population.

Live estimates the principal axis from all available points. Analyze skips the first delay point, then re-estimates the projection and fits the remaining points. The projected values can therefore differ from Live. Either plot uses the I component instead if fewer than two finite IQ points are available or if all finite IQ points are identical. Compare the measured points with the model curve. T₂ Echo is the envelope decay time; fringe frequency is the fitted modulation, not the applied phase ramp. The Analyze summary separately lists the source Reps × Rounds and actual applied detune when available.

Each vertical bar is the projected shot sample standard deviation divided by the square root of its retained shot count. It estimates the uncertainty of that point's mean, not round-to-round scatter or fit error. A point needs at least two retained shots for a bar. Analyze reproduces error bars from shot sums in Native files. Older Native files without sums still load and fit, but show no bars. Labber export contains only the mean IQ trace.

The uncertainty beside T₂ Echo is the fit standard error, not shot SEM. R² compares the residual variation with the measured variation. Normalized residual RMS compares the typical residual size with the signal span. Check for a visible envelope and systematic differences between data and model before using the estimate.

## Next step

Writeback proposes `qubit.t2e` and, when available, an independent sample at the captured bias. Neither changes RF frequency or module slots. The longest T2 the fit reports is ten scan spans. A T2 at that limit stays unchecked; scan longer to measure it. Read the Writeback review note for any failed or unavailable preselection check, and inspect the decay and fit before applying the estimate.
