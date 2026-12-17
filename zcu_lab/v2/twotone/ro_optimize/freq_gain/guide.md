# Readout frequency and gain sweep

**Readers:** operator, agent. Find a readout frequency and gain pair using nominal g/e separation.

## Sequence and key settings

Optional **Reset** → omit or apply the calibrated **Qubit π pulse** → readout.

- Locate the resonator and calibrate the **Qubit π pulse**. Hold readout timing fixed. **Readout frequency** starts at the captured readout module’s frequency ± one resonator linewidth (κ). Without a readout module it uses the captured resonator frequency as the center. If κ is missing, enter both endpoints. **Readout gain** starts at 0.5 to 1.41 times the captured readout gain, preserving its sign and clipping both endpoints to [−1, 1]. At zero gain or without a readout module, it starts at 0.0–1.0. **Expts** starts at 31 on each axis. Frequency fields display three decimal places and gain fields five. Adjust both ranges to cover the expected peak; Run replaces both coordinates.
- In **Readout**, check the pulse and ADC timing at the receiver. For readout `post_delay`, start at `5/(2πκ)` µs for linewidth κ in MHz. Compare herald → nominal Xπ at that wait and at a longer one when calibrating this delay.
- **Reps** starts at 1000 and **Rounds** at 30.
- **Qubit relaxation wait** starts at 5 × T1 (150 µs if absent). Enter a wait if T1 is invalid.
- **IQ skew penalty weight** of 0 ranks by SNR alone. A positive weight lowers the score for unequal spreads or uncancelled skew along the separation axis.

## Read the figures

SNR is the distance between the nominal g/e IQ centroids divided by their pooled single-shot spread along the separation axis. It is not population or measured assignment fidelity.

Live and Analyze show the same frequency × gain heatmap with measured SNR as color. Analyze labels the selected pair, which may differ from the brightest measured cell if smoothing moves the peak. The map has no per-cell shot SEM.

**Smooth method** and **Smooth strength** affect selection, not the raw measured values. Strength scales the wavelet threshold or sets Gaussian width in sample steps. Missing scores enter smoothing as zeros; check the measured points before using a result from an incomplete sweep.

## Next step

The writeback notes identify any measured frequency or gain bound touched by the
selection. Extend each indicated end and run the sweep again. The notes do not
block writeback. Gain bounds follow magnitude unless the sweep crosses zero;
then they follow signed values. If the marker is inside both ranges, tighten
around the pair and confirm it.

Subtract each old coordinate from the selected one for the corrections. The proposal updates `$qubit.ext.best_ro_freq` and `$qubit.ext.best_ro_gain` and, for a pulse readout with the other calibration coordinate available, the resonator readout module and slot.

Shared GUI steps: [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
