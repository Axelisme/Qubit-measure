**Readers:** operator. Use GE Lookback to measure how the mean readout IQ changes when you apply a qubit π pulse. Preview a complex integration weight and an ADC window without changing the RF pulse.

## Sequence and key settings

Open `twotone/ro_optimize/weights` in Measure or via RPC. There is no dedicated recipe. For Open, Refresh and Defaults, see [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).

Check **Qubit π pulse** and **Readout**. Without saved modules, the templates still need a calibrated Xπ and a working pulse readout. Frequency alone does not set the gain or pulse length. Check trigger timing with ordinary Lookback. If the readout has weights, convert it to inline and clear **Weights** for this Run only.

1. Run the first preparation: optional reset → readout → relaxation wait. The second adds Xπ between reset and readout. Each round contributes one shot to that preparation's average. The labels π off and π on describe the pulses, not guaranteed pure states.
2. Set **RO length (µs)**, the ADC window, long enough to see whether the separation persists after the RF pulse ends. Keep the RF waveform and trigger offset fixed. Each preparation uses a single continuous capture.
3. Increase **Rounds (count)** if the mean traces are noisy. Check **Qubit relaxation wait (µs)**: it starts at five times the saved T1, or an uncalibrated 150 µs if T1 is missing. Save the raw averages to repeat Analyze later.

## Read the figures

**Measurement.** Compare the two mean IQ traces on the left at the same time from ADC start. These are averages without ADC offset subtraction, not populations. The traces do not retain individual shots for error bars.

The IQ plane on the right waits for the first π-on samples. Each update subtracts the completed π-off average from the current π-on average at each ADC time. Each point is one unsmoothed difference Δs, not one shot. Color indicates time within the ADC window, not the averaging round.

**Fit.** Each point shows the unsmoothed difference between the π-on and π-off averages at one ADC sample. The left column compares ΔI, ΔQ and the magnitude of that difference (blue points) with the cubic fit to the complex difference (orange line). The upper-right plot shows the same ΔIQ samples colored by time from ADC start. Repeat the measurement before interpreting a peak as a transient.

Set **Spline bases (count)** to 0 for Auto. It minimizes generalized cross-validation (GCV), the mean squared complex residual divided by $(1-K/N)^2$ for $K$ bases and $N$ samples. Lower scores favor a closer fit after accounting for flexibility. Constant GCV is a flat reference, not a candidate. If it scores as well as the spline, check for reproducible time dependence before trusting a large predicted gain. To check whether the fit follows noise or misses a transient, repeat Analyze with a fixed integer from 4 through the smaller of 64 and $N-1$. The spline half-power frequency is where the sampled fit space first retains half a test tone's energy. It is not a hardware cutoff. N/A means no crossing through Nyquist.

**Weights.** The two lower panels on the right show the complex weight and predicted SNR per square root of time. The dashed line marks the shortest prefix reaching the **Matched SNR fraction** of full-window matched SNR. The window ends one sample interval past the last included sample. The weight is the complex conjugate of the fitted difference, scaled to unit peak magnitude over that prefix.

The SNR panel divides both model SNRs by the same full-window matched SNR and by $\sqrt{T}$ for duration $T$. The rate peak does not select the window. The predicted gain compares matched and uniform integration over the selected window under white, isotropic noise. A zero uniform response makes the percentage undefined. If uniform integration nearly cancels the signal, the percentage can be enormous and sensitive to noise.

## Next step

Repeat Analyze on the same data to compare candidate windows. If the difference still changes near the end, check a longer ADC window before accepting a short one. Previewing or discarding a candidate publishes nothing.

**Writeback.** The proposal takes the complete readout from the Run or Load snapshot’s `$resonator.module.readout` slot and changes only **Weights** and **RO length (µs)**. If the measured readout does not match that module or the file has no snapshot, **Writeback** names the reason and you can use the preview only. Without a readable Run configuration there is no proposal either.

Check the active entry and point or global destination. Apply replaces the entire module there, including any changes made since the snapshot. Match the new arb key to `weights.data` and the ADC window to the plot. Keep both rows selected: Apply publishes the asset first, then writes the module. Applying only the module can leave a missing reference. If the module write fails, the asset remains published.

The old classifier and fidelity remain in the proposed module but no longer describe this calibration.

**Verify on hardware only with separate authorization.** Run [SingleShot GE](../../../singleshot/ge/guide.md) independently for uniform integration (clear `weights`) and for the candidate. Keep the RF waveform, frequency, gain, trigger and state preparation fixed. Record each ADC window and recalibrate each classifier on its own data before comparing fidelity. The predicted SNR gain is not a measured fidelity change.
