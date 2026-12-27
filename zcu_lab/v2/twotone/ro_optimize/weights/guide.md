**Readers:** operator. Use GE Lookback to measure how the mean readout IQ changes when you apply a qubit π pulse. Preview a complex integration weight and an ADC window without changing the RF pulse.

## Sequence and key settings

Start with a calibrated Xπ pulse and a pulse readout at the chosen frequency, gain and RF length. Check the trigger timing with ordinary Lookback first. If the readout already has weights, convert it to inline and clear the weights for this run. Do not edit the library to take these traces.

1. Run the first preparation: optional reset → readout → relaxation wait. The second adds Xπ between reset and readout. Each round contributes one shot to that preparation's average. The labels π off and π on describe the pulses, not guaranteed pure states.
2. Set the ADC window (`ro_length`) long enough to see whether the separation persists after the RF pulse ends. Keep the RF waveform and trigger offset fixed. Each trace must fit in one decimated buffer. Shorten the window if it exceeds capacity.
3. Increase Rounds if the mean traces are noisy. Allow enough relaxation between shots. Save the raw averages to repeat Analyze later.

## Read the figures

**Measurement.** Compare the two mean IQ traces on the left at the same time from ADC start. These are averages, not populations. The traces do not retain individual shots for error bars.

The IQ plane on the right waits for the first π-on samples. Each update subtracts the completed π-off average from the current π-on average at each ADC time. Each point is one unsmoothed difference Δs, not one shot. Color indicates time within the ADC window, not the averaging round.

**Fit.** Each point shows the unsmoothed difference between the π-on and π-off averages at one ADC sample. The left column compares ΔI, ΔQ and the magnitude of that difference (blue points) with the cubic fit to the complex difference (orange line). The upper-right plot shows the same ΔIQ samples colored by time from ADC start. Repeat the measurement before interpreting a peak as a transient.

Set Spline bases to 0 for Auto. It minimizes generalized cross-validation (GCV), the mean squared complex residual divided by $(1-K/N)^2$ for $K$ bases and $N$ samples. Lower scores favor a closer fit after accounting for flexibility. Constant GCV is a flat reference, not a candidate. If it scores as well as the spline, check for reproducible time dependence before trusting a large predicted gain. To check whether the fit follows noise or misses a transient, repeat Analyze with a fixed integer from 4 through the smaller of 64 and $N-1$. The spline half-power frequency is where the sampled fit space first retains half a test tone's energy. It is not a hardware cutoff. N/A means no crossing through Nyquist.

**Weights.** The two lower panels on the right show the complex weight and predicted SNR per square root of time. The dashed line marks the shortest prefix reaching the requested fraction of full-window matched SNR. The window ends one sample interval past the last included sample. The weight is the complex conjugate of the fitted difference, scaled to unit peak magnitude over that prefix.

The SNR panel divides both model SNRs by the same full-window matched SNR and by $\sqrt{T}$ for duration $T$. The rate peak does not select the window. The predicted gain compares matched and uniform integration over the selected window under white, isotropic noise. A zero uniform response makes the percentage undefined.

## Next step

Repeat Analyze on the same data to compare candidate windows. If the difference still changes near the end, check a longer ADC window before accepting a short one. Previewing or discarding a candidate publishes nothing.

**Writeback.** Keep both rows selected. Apply publishes the new arb asset first, then replaces the captured `$resonator.module.readout` library entry, changing only `weights` and `ro_length`. Check the destination, match the asset key to `weights.data`, and compare the ADC window with the plot. If the Run configuration or matching readout is unavailable, use the analysis as a preview only. Do not apply just the module: it can reference a missing asset. If the second write fails, the asset remains published.

The ADC channel needs a QICK weighted buffer and enough memory for the selected sample count. Simulation does not support weighted readout. The old classifier and fidelity remain in the module but no longer describe this calibration.

**Verify on hardware only with separate authorization.** Run [SingleShot GE](../../../singleshot/ge/guide.md) independently for uniform integration (clear `weights`) and for the candidate. Keep the RF waveform, frequency, gain, trigger and state preparation fixed. Record each ADC window and recalibrate each classifier on its own data before comparing fidelity. The predicted SNR gain is not a measured fidelity change.
