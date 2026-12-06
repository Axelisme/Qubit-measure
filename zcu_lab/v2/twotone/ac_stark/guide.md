**Readers:** operator, agent. Measure the qubit frequency shift caused by a resonator tone and estimate how the mean photon number depends on tone gain.

## Sequence and key settings

Optional **Reset** → start **Stark resonator tone** and **Qubit spectroscopy probe** together → read out after the probe ends, without waiting for the Stark tone to end. Calibrate readout and the qubit spectrum first. Check both aliases and the pulse timing so the probe measures the frequency under the Stark tone, before the photons decay.

- **Probe RF frequency** is centered at `$qubit.freq` with a half-width of `1.5 × $qubit.kappa`. Enter the endpoints manually if calibration is absent. Shift or widen the scan for larger expected shifts.
- **Stark tone gain** is sampled uniformly in gain² and then quantized. Do not treat the spacing between adjacent gain values as constant.
- **Polynomial degree** takes 1 or 2 for the fit against gain². Leave **Gain cutoff (a.u.)** blank to use all gains. If set, it excludes gains at or above the cutoff. Analyze needs `$qubit.ext.chi` and `$resonator.kappa` (MHz) from the current Run or Load source and fails if either is missing.

See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.

## Read the figures

The Run heatmap shows Stark gain versus probe RF frequency. The line traces compare the spectra at the two most recent gains. After projecting mean IQ along its principal direction of variation, Run scales each row separately to 0–1. The color scale does not represent population or photon probability. Blank cells lack data. The 2D map has no pointwise shot SEM.

Analyze overlays the center of each spectrum and the fit in gain². **Centers used** compares the number of accepted centers with the total number of rows after cutoff. It is not a measure of fit quality. Tracking skips incomplete rows and rejects a row if its center differs from the previous accepted center by more than 10% of the full RF scan width.

`ac_coeff` is the mean photon number per unit gain². For example, 1000 a.u.⁻² × (0.03 a.u.)² = 0.9.

## Next step

If the tracked center jumps to another ridge or reaches the edge, lower the maximum gain or shift or widen the RF window and repeat. Apply writeback only if the fit follows the same ridge. It updates `$qubit.ext.ac_stark_coeff`.
