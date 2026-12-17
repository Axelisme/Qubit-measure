# Readout frequency sweep

**Readers:** operator, agent. Find the readout frequency that best separates the nominal g and e preparations.

## Sequence and key settings

Optional **Reset** → omit or apply the calibrated **Qubit π pulse** → readout.

- Calibrate the **Qubit π pulse** and hold readout gain and timing fixed. **Readout frequency** starts at the captured readout module’s frequency ± one resonator linewidth (κ). Without a readout module it uses the captured resonator frequency as the center. If κ is missing, enter both endpoints. Enter RF in MHz with a mixer, DDS frequency without one. The sweep replaces the readout frequency. **Expts** starts at 31, and frequency fields display three decimal places.
- In **Readout**, check the pulse and ADC timing at the receiver. For readout `post_delay`, start at `5/(2πκ)` µs for linewidth κ in MHz. Compare herald → nominal Xπ at that wait and at a longer one when calibrating this delay.
- **Reps** starts at 1000 and **Rounds** at 30.
- **Qubit relaxation wait** starts at 5 × T1 (150 µs if absent). Enter a wait if T1 is invalid.
- **IQ skew penalty weight** of 0 ranks by SNR alone. A positive weight lowers the score for unequal spreads or uncancelled skew along the separation axis.

## Read the figures

SNR is the distance between the nominal g/e IQ centroids divided by their pooled single-shot spread along the separation axis. It is not population or measured assignment fidelity.

Live and Analyze plot measured SNR versus readout frequency (MHz). Analyze marks the selected frequency with a red dashed line. No shot SEM or pointwise SNR uncertainty is shown.

**Smooth method** defaults to `wavelet` and **Smooth strength** to 1.0. They affect selection, not the raw measured values. Strength scales the wavelet threshold or sets Gaussian width in sample steps. Missing scores enter smoothing as zeros; check the measured points before using a result from an incomplete sweep.

## Next step

A writeback note marks a selection at either end of the measured frequency range.
Extend the indicated end and run the sweep again. The note does not block writeback.
Otherwise narrow around the peak and confirm it.

The frequency correction is the selected minus the old frequency. The proposal updates `$qubit.ext.best_ro_freq` and, for a pulse readout with the other calibration coordinates available, the resonator readout module and slot.

Shared GUI steps: [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
