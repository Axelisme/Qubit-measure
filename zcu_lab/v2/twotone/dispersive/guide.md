**Readers:** operator, agent. Compare resonator spectra with and without π preparation to measure the dispersive shift.

## Sequence and key settings

For each shot: optional **Reset** → skip or apply **Qubit π preparation pulse** → read out at the swept frequency. Ground and excited are preparation labels, not pure states. Calibrate the resonator frequency and linewidth, qubit frequency and x180 first. Check the aliases and the wiring for the readout generator, ADC and qubit drive. Keep flux fixed during the measurement.

- **Readout RF frequency** is centered at `$resonator.freq` with a full width of `3 × $resonator.kappa`. Cover both resonances and the background on both sides.
- **Relax delay** starts at `5 × qubit.t1` (150 µs if there is no stored T₁). Supply any missing calibration or timing before Run.
- Enable **Fit background amplitude slope** if the background is visibly sloped. Both spectra share the same electrical delay.

See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.

## Read the figures

Run and the first Analyze plot show readout RF frequency (MHz) on x and the magnitude of mean complex IQ (a.u.), not population, on y. Blue is without π and red is with π. Run connects measured points. Analyze leaves the measured points unconnected, draws both models as solid lines and marks the resonances. The saved data contain only mean IQ, so there is no pointwise shot SEM. The model provides no parameter errors or selection thresholds.

The second Analyze plot compares measured points with model circles using background-subtracted, normalized I and Q. χ/2π is half the absolute difference between the two resonance frequencies. For example, a difference of 1.50 MHz gives 0.75 MHz. κ/2π is the mean of the two FWHMs.

## Next step

If consecutive points stray from the circle, check the π pulse and the background model. Widen the scan if a resonance reaches the edge. Verify preparation quality before using the results. Analyze does not write back.
