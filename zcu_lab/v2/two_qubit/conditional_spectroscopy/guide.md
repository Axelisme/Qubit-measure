# Conditional spectroscopy

**Readers:** operator, agent. Compare the transition frequencies that a two-line probe drives from gg, ge, eg and ee at a fixed coupler bias. Use them to choose a CZ transition and see how far the other three lie from it.

Each shot applies an Xπ to both qubits after the probe, then reads both. If the probe does nothing, gg reads ee, ge reads eg, eg reads ge and ee reads gg. The figure shows the probability of reading that expected pair in the same shot. A probe that moves population out of the prepared state makes a dip. The dip gives a frequency. It does not say which state was reached and its depth is not the coupler excitation probability.

## Sequence and key settings

Each shot runs **optional Reset → prepare gg, ge, eg or ee with I/Xπ → two-line probe at a common RF → Xπ on both qubits together → terminal mux readout**. States name Qubit1, then Qubit2. At every RF the four preparations follow one another, so slow drift affects the four spectra almost equally.

- **Calibrations come from the library.** Run uses both qubits' `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. You can mix classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, only the shots that start in gg prepare the named state. The rest lower the level and the dip depth of every spectrum. To keep only shots that start in gg, select a `reset/mux_herald` module. To use every shot instead, run the [heralded entry](../conditional_spectroscopy_heralded/guide.md).
- **Gate** provides the two probe pulses and starts at `$coupler.module.cz`. Without a gate or a `$coupler` binding, the form starts an inline cosine template. Fill in each pulse's gain, length and NQZ. Both lines share the length and pre-delay, and each uses the generator of its qubit's Xπ.
- **Gain scale** multiplies both gains for this scan; the saved gate does not change. It starts at 0.5 with a saved gate and at 1 without one. A calibrated CZ returns the population after one full turn, so at 1 its dip splits in two and the fitted center is wrong. The rotation depends on gain × length. If a dip is split, lower the scale; if it is too shallow, raise it.
- **Common probe RF frequency** starts at the saved gate's frequency ± 200 MHz with 801 points, a step of 0.5 MHz. Without a saved gate, the endpoints are blank. Both lines follow the scan, and the RF saved in the gate is ignored. A 1 µs probe makes dips only about 1 MHz wide. The starting step can miss a narrow or shallow dip, or leave too few points to fit it: in the simulated FTF it misses gg, which 2001 points find. If a state shows no dip, raise **Expts** to 2001. If its dip is visible but not fitted, scan a narrower range around it and keep flat signal on both sides.
- The coupler bias is not touched. Set it before **Run**.

## Read the figures

**Run** overlays the four spectra. The legend gives each preparation and the pair it should read. Bars are one **shot SEM**: the sampling error of that point, not the fit error or the spread between rounds. Shots read as Other or f count in the denominator. The level away from the dips stays below 1 because of preparation, Xπ and readout errors and thermal population.

If both saved readout error tables are usable, analysis corrects the counts and the figure says **Readout corrected**. The bars then include the noise added by the correction and treat the matrices as exact. Corrected values can fall outside 0–1. In **Analyze**, turn off **Readout correction** to plot the measured fractions.

**Analyze** selects one dip in each spectrum and fits a Lorentzian around it, following the [Two-tone spectroscopy](../../twotone/freq/guide.md#sequence-and-key-settings) rules:

- **Min SNR** (default 5) is how far a dip must stand out, in units of the point-to-point noise.
- **Expected center** is blank by default, which selects the most prominent dip. If a spectrum has several dips, enter a frequency for that state. Analyze then takes the deepest dip within two scan steps or half that dip's width of it, whichever is larger. If there is none, it says so and does not fit a distant dip.

Solid lines are the fits, drawn only over the fitted window. Dotted lines mark the centers, and open triangles mark dips that passed Min SNR but were not fitted. A spectrum without a fit keeps its connected points, and the left table gives the reason.

The left table lists each fit window, center and FWHM with their fit standard errors. The FWHM includes broadening by the probe's power and length. The right table lists signed detunings in MHz: **the column's center minus the row's center**. Read along the row of the transition you want to drive. A positive number means that the other transition lies higher in frequency. If one of the two states has no fitted dip, the cell says **no dip fit**. The table compares the selected dips and does not prove that they belong to different transitions.

Analyze can use the saved scan axis and counts even when the saved configuration cannot be restored.

## Next step

Choose a target state whose row has large detunings. Scan again around the dips with a smaller step if a window is cut by the scan edge or only a few points define a dip. Then set the phase between the two lines with [Constructive phase](../constructive_phase/guide.md). Nothing is written back.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
