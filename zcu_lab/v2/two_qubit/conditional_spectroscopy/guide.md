# Conditional spectroscopy

**Readers:** operator, agent. Use terminal spectra from four nominal preparations to choose a window for follow-up CZ measurements.

The observable is classified terminal P(e) for each qubit. It does not reconstruct populations before the double Xπ contrast pulses.

## Sequence and key settings

Each shot runs **optional Reset → nominal g,g / g,e / e,g / e,e preparation → weak two-line probe at a common frequency → optional double Xπ contrast → terminal mux readout**. Labels are in Qubit1, Qubit2 order. Use I for g and Xπ for e. In the double-flip preparation, both pulses start together. Thermal population remains without reset. To split the results by the measured class after preparation, use [Heralded conditional spectroscopy](../../heralded/conditional_spectroscopy/guide.md).

- Check [qubit positions and mux tone order](../guide.md#bind-qubit-positions-and-readout-tones). No coupler binding is required. Each qubit's **Xπ** references its own `x180` slot and stays blank if the slot is missing. Use the full **Mux readout** with GE circles and GE Post radii calibrated under the same readout conditions.
- **Gate** takes the two probe pulses from `$coupler.module.cz`, not the Xπ pulses used for preparation. Choose **Convert to inline** on Gate, then lower both gains for spectroscopy. If the slot or coupler binding is missing, the form builds an inline cosine template from the two qubits' wiring. Fill the common carrier and each pulse's gain, length and NQZ. The two pulses share the envelope length and pre-delay. Each pulse uses the same generator as its own qubit's Xπ.
- Fill the **Common probe RF frequency** endpoints (MHz). At each point the scan sets both RF frequencies and leaves the other pulse settings unchanged. It does not use the carrier saved in the Library. The plots show the requested sweep frequency, not an independently measured RF. **Double Xπ contrast** is on by default. After the probe it applies Xπ to Qubit1 and then Qubit2. Turning it off reads out directly.
- Leave **Coupler DC source** blank to leave DC unchanged. For a bias sweep, select A, V or native in **DC source unit** and fill **Coupler DC bias sweep** in that unit. The scan does not compensate other loops or restore the bias on completion or Stop. Leave **Reset** blank to omit it. For mux herald, see [readout and wait](../guide.md#herald-reset-and-dedicated-heralded-entries).

## Read the figures

- **Terminal P(e)** shows both qubits' terminal P(e) versus RF in the four preparation panels at each bias. The denominator includes retained g, e and other shots. Use peaks and dips to choose a window. The 1D spectra in Run and Analyze connect measured points. Each bar is the shot SEM of P(e) from retained shots at that frequency. It shows sampling uncertainty for that probability, not fit uncertainty or round-to-round spread. Fewer than two shots gives no bar.
- For multiple bias points, **Terminal P(e) map** shows an RF × DC map for each qubit. The four branches share the measured probability scale for that figure. Follow bright and dark bands to trace the spectral lines. The maps have no cell error bars.
- **Retained shots** compares the retained counts versus RF for each preparation. Zero means the point was acquired but no shot passed. A missing point means it was not acquired. Do not read a blank as zero excitation.

## Next step

Compare peaks and dips for the same qubit across preparations. Center a narrower scan on a candidate sampled frequency and keep baseline on both sides of the feature. If the feature still reaches an edge, extend the window first. To compare scans with and without **Double Xπ contrast**, keep the other settings fixed. A reversal is not a new transition. These classified thermal-ensemble spectra do not by themselves identify higher levels, leakage, Hamiltonian parameters or a CZ frequency. There is no peak fit or writeback.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
