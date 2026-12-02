# Single-shot T1 under a probe tone: frequency sweep

**Readers:** operator, agent. Map driven transition rates versus probe frequency, using both initial preparations.

## What is measured

For each frequency and exposure time: optional **Reset** → no pulse for g preparation or **Pi Pulse** for e → **Probe Pulse** for the swept length → **Readout**. The joint fit evolves g/e/Other populations and yields transition rates in µs⁻¹. In the rate panels, Γ₀₁ and Γ₁₀ are g→e and e→g; Γ₀L and Γ₁L are rates into the Other class, not rates into a resolved energy level.

## Key settings

- Before Run, use Pulse **Readout** (not Mux) with a circle classifier and positive radius under **Advanced**. Obtain a missing radius from [GE Post-Analysis](../ge/guide.md); linear cannot report Other. Calibrate the π pulse before comparing preparations.
- **Frequency** sweeps the probe RF frequency, starting at resonator frequency ± 1.5 × resonator linewidth. Confirm the fixed **Probe Pulse** gain. Keep the outer grid coarse enough to repeat a full exposure sweep at each point.
- Set a finite, strictly positive **Probe length** Start. Stop starts at 5 × the stored tone T1, falling back to ordinary T1 and then 30 µs as the time scale. An invalid stored value leaves the required Stop blank. **Relax delay** is separate: it starts at 5 × ordinary T1 (150 µs if absent; blank if invalid) and is not shortened automatically by reset.
- **Sampling** `linear` (default) spaces the exposures evenly; `decay` concentrates points early without changing the window or point count.

## How to read the results

Run shows six population maps (preparation by column, final class by row) versus probe frequency and duration. The bottom two panels connect the measured fractions versus probe duration at the current frequency, one per preparation.

Analyze drops incomplete outer rows and applies the saved readout correction if available. A singular matrix or a nonfinite solve at a valid point logs one warning, then Analyze fits the classified fractions. Its six population maps put g and e preparations in separate rows, and final g/e/Other in columns. Color shows population, not shot SEM. The bottom panels compare Γ₀L with Γ₀₁, Γ₁L with Γ₁₀, then Γ₁L with Γ₀L. Lines join rates fitted separately at each sweep point on log-scale axes. Bars at the first and every fifth point after it are the rates' fit SE from their covariance, not shot SEM or run-to-run variation.

The Analyze maps and rates use the same outer coordinate. Without an AC-Stark coefficient, the rate panels show the original sweep and say **Probe frequency (MHz)**. With `$qubit.ext.ac_stark_coeff` from the run's parameter source, Analyze plots `coefficient × (RF frequency in MHz)²` and labels all three rate panels **n̄** (photon number). Do not read the converted coordinates as MHz.

## Next step

If the populations have not approached a plateau, extend **Probe length** and keep enough early points to resolve the slope. Compare rates only where both preparations constrain the fit. No calibration is written. Older files without class counts cannot be converted on Load.

Save identifies this run as `singleshot/t1_tone_sweep/freq`. The Native file stores the scan coordinates in Hz; Run and untransformed Analyze plots use MHz. Load does not accept the old shared tag.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
