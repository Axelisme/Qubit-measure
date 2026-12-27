# Conditional spectroscopy versus coupler bias

**Readers:** operator, agent. See how the transitions that start from gg, ge, eg and ee move with the coupler's DC bias, and calibrate the coupler's integer and half flux. Each bias repeats the RF scan of [Conditional spectroscopy](../conditional_spectroscopy/guide.md), which explains the sequence and what a dip means.

## Sequence and key settings

Run sets one bias and then takes the whole RF scan there: **optional Reset → prepare gg, ge, eg or ee → two-line probe at a common RF → Xπ on both qubits together → terminal mux readout**. Biases follow the order from **Start** to **Stop**.

- **The coupler source stays where the Run leaves it.** It is not returned or set to zero, neither at the end nor after **Stop**. **DC source value** in the form shows where it was when last read, so note it before the Run. Because of hysteresis, setting the old value again may not restore the old operating point. Recheck the qubit frequencies before the next experiment.
- **Coupler bias** starts at the coupler's calibrated integer flux and goes to half flux with 101 points, plus 10% of that distance at each end. The margins let you compare both sides of each symmetric point. **Coupler DC source** starts at `$coupler.flux_dev`. Without a flux calibration, fill in both endpoints. **DC source unit** must match the source's mode; values are not converted. Before **Run**, check that the range is safe for the coupler line. This experiment needs a `$coupler` binding.
- **Common probe RF frequency** has 1001 points and blank endpoints. Every bias uses the same RF grid. A line narrower than the step can fall between two points.
- **Gate** provides the two probe pulses and **Gain scale** weakens them for the scan, as in [Conditional spectroscopy](../conditional_spectroscopy/guide.md#sequence-and-key-settings).
- **The pulses stay the same at every bias.** Run uses both qubits' `x180` and `$mux.module.readout` exactly as saved; the form names a missing slot. Calibrate them at a bias inside the scan. Farther away, crosstalk shifts both qubits, the Xπ pulses miss them, and the lines fade.
- **Time.** The defaults (101 biases × 1001 RFs, Reps 100 × Rounds 10) take about **50 minutes** with a **Relaxation wait** of 1 µs and the 0.4–0.8 µs pulses and 4 µs readout of the simulated FTF. Every extra 1 µs per shot adds about 7 minutes. Without a reset, the form starts at a much longer wait and the scan takes [days](../guide.md#relaxation-wait). For a first look, use fewer biases and RFs.

Each qubit's terminal readout can use linear, circle, or centroid3. You can mix classifier types.

## Read the figures

Analyze needs the saved configuration in addition to the saved counts and readout tables.

**Run** shows one map for each prepared state. The title gives the preparation and the pair it should read, for example `ge → P(eg)`. The horizontal axis is the coupler bias and the vertical axis is the RF. A current is shown in mA, or in µA if the whole scan stays below 1 mA; the form and the saved data stay in A. Each bias spectrum is drawn minus its median over the RF, so 0 means no transition. All four maps share one color scale, which follows the smallest and largest value so far. Biases not yet measured are blank.

A transition appears as a dark line. The gg, ge and eg maps show lines only at biases where the saved Xπ pulses work. Elsewhere they stay flat even if a transition is there. The ee map can also show lines where the pulses no longer flip the qubits. Both qubits then stay in g, so those lines belong to **gg**, not ee. If lines fade out partway through the scan, calibrate the pulses at another bias and scan that part again.

If both saved readout error tables are usable, analysis corrects the counts and the color bar says **Readout corrected**. In **Analyze**, turn off **Readout correction** to plot the measured fractions.

**Analyze** draws the same maps and looks for the integer and half flux. The title gives the bias before this Run, so that you can set it back.

- **Integer-flux guess** and **Half-flux guess** start from the coupler calibration of that Run. Edit them if the lines are clearly symmetric about another bias. Clear either one to see only the maps; nothing is then proposed. Enter a guess in the source's own unit: a bias of 1 mA on the figure is 0.001 for a source in A.
- Around each guess, Analyze searches 5% of the scanned range on each side. It takes the bias about which the four maps, compared separately and averaged with equal weight, are most alike when mirrored. This compares the probabilities before the median is subtracted, so it also uses how well the Xπ pulses work at each bias, which the maps do not show.
- On success, every map shows a dashed blue line at integer flux and a dashed red line at half flux. Both biases and the period appear below.

If the text below says **Not aligned**, it names the flux that failed. A guess outside the scan is reported with the scanned range. Otherwise, each side of the bias needs at least three measured biases, and the maps must become clearly less alike on both sides of the best bias. Move the guess closer, or scan farther beyond that point with visible lines.

**Check both lines by eye before you apply them.** A line should meet its mirror image at the same RF on both sides. Two effects shift the result:

- Crosstalk changes the qubits along the scan, so the maps are not exact mirror images. In the simulated FTF, this moves half flux by more than one bias step.
- The Xπ pulses work best at the bias where they were calibrated, and about equally less on both sides. A guess within the search range of that bias can align to this symmetry instead of the coupler.

## Next step

After a successful alignment, Analyze proposes `$coupler.flux.offset` and the period of the scanned source. Check the values and apply both rows together. The two biases themselves are not saved, and no CZ bias is chosen for you.

Choose a bias where the transition you want lies far from the other three. Set the source there, recalibrate both qubits, and measure the four frequencies with [Conditional spectroscopy](../conditional_spectroscopy/guide.md). Check the idle ZZ at that bias with [Idle ZZ](../idle_zz/guide.md).

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
