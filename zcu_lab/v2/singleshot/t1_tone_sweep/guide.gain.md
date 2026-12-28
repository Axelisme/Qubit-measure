# Single-shot T1 under a probe tone: gain sweep

**Readers:** operator, agent. Read the transition-rate maps from the tone gain sweep.

Map driven transition rates versus probe gain, using both initial preparations.

## Sequence and key settings

For each gain and exposure time: optional **Reset** → no π pulse or **Pi Pulse** → **Probe Pulse** for the swept length → **Readout**.

- Before Run, use Pulse **Readout** (not Mux) with a circle classifier and a positive radius under **Advanced**. If the radius is missing, obtain it from [GE Post-Analysis](../ge/guide.md#next-step) and apply it before Run. Run requires Other, which neither linear nor centroid3 can report. Calibrate the π pulse before comparing preparations.
- **Gain** starts at 0–1. Both ends must be nonnegative; zero and descending sweeps are allowed. Run rejects a negative endpoint before collecting any data, even if the form accepted the edit. Confirm the fixed **Probe Pulse** RF frequency. Keep the outer grid coarse enough to repeat a full exposure sweep at each point.
- Set a finite, strictly positive **Probe length** Start. Stop starts at 5 × the stored tone T1, falling back to ordinary T1 and then 30 µs as the time scale. An invalid stored value leaves the required Stop blank. **Relax delay** is separate: it starts at 5 × ordinary T1 (150 µs if absent; blank if invalid) and is not shortened automatically by reset.
- **Sampling** `linear` (default) spaces the exposures evenly; `decay` concentrates points early without changing the window or point count.

## Read the figures

The joint fit evolves g/e/Other populations and yields transition rates in µs⁻¹. In the rate plot, Γ₀₁ and Γ₁₀ are g→e and e→g; Γ₀L and Γ₁L are rates into the Other class, not rates into a resolved energy level.

During Run, `measurement` shows six population maps versus probe gain and duration. `latest` shows two panels, one per preparation, for the gain named in the title. Each panel shows the classified g, e and Other fractions versus duration, with shot SEM bars.

Analyze reads the saved cfg for readout correction, not the parameter capture or the current form. If the cfg is missing, Analyze fits the classified fractions without correction. A singular saved matrix or a solve that returns a nonfinite value at a measured point logs a warning and also leaves the fractions uncorrected. Both Analyze titles end with `Readout corrected` only when the correction was applied.

Analyze publishes the maps as `populations`. As in `measurement`, the upper row omits the π pulse and the lower row applies it. The columns show final g, e and Other. Probe length (µs) increases upward. Read the population from the shared 0–1 colorbar, not as shot SEM. Cells meet halfway between adjacent coordinates in the recorded grid, so unequal steps produce unequal cell widths or heights. The color between measurements does not add a data point. When there is only one sweep coordinate, the column width is for display only. Incomplete sweep rows leave blank columns and have no rate marker.

Analyze publishes `fit` separately. It shows all four rates in one panel on a log scale. Match a map column to the rate markers at the same horizontal coordinate; both figures use the same horizontal range. Lines join rates fitted separately at each complete sweep point. Bars at the first and every fifth fitted point after it show fit standard error from the rate covariance, not shot SEM or run-to-run variation.

Analyze uses **Mean cavity photon number (count)** on both the maps and the rate plot when the selected result's Run or Load capture contains `$qubit.ext.ac_stark_coeff`. The coordinate is `coefficient × gain²`. If the field is missing or null, both use **Probe gain (a.u.)** with the original values. If the entire capture is missing, Analyze reports an error instead of reading the current aliases.

If two complete rows in an older run map to the same photon count, Analyze reports overlapping coordinates. It does not choose or move a row. In a Notebook, omit `ac_coeff` to plot that run against the original gain values if those values are distinct.

## Next step

If the populations have not approached a plateau, extend **Probe length** and keep enough early points to resolve the slope. Compare rates only where both preparations constrain the fit. No calibration is written. Older files without class counts cannot be converted on Load.

Save writes Native major 4 with tag `singleshot/t1_tone_sweep/gain`. Files with this tag and the supported major 3 count layout can still load. Load does not accept the old shared tag.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
