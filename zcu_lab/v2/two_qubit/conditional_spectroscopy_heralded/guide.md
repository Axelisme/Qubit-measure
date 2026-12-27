# Heralded conditional spectroscopy

**Readers:** operator, agent. Compare the transition frequencies from gg, ge, eg and ee like [Conditional spectroscopy](../conditional_spectroscopy/guide.md), but name each shot's state by a measurement instead of assuming that it started in gg.

A herald readout finds the pair's state. An X mask then flips neither, one or both qubits. The state before the probe is the herald result with the masked qubits flipped. For example, herald ge followed by an Xπ on Qubit1 counts as ee. Shots that start thermally excited are used too. Only a herald that reads Other drops its shot.

## Sequence and key settings

Each shot runs **optional ordinary Reset → mux herald → wait → X mask (II, IX, XI or XX) → two-line probe at a common RF → Xπ on both qubits together → terminal mux readout**. States and masks name Qubit1, then Qubit2. At every RF the four masks follow one another with equal shots, and I waits as long as Xπ. The mask does not depend on the herald result.

The four groups get similar numbers of shots even if the thermal population is uneven, because each herald result is spread over all four states. The label assumes a correct herald and mask. Xπ errors and decay after the herald remain in the signal and lower its level.

- **Calibrations, Gate, Gain scale and Common probe RF frequency** work as in [Conditional spectroscopy](../conditional_spectroscopy/guide.md#sequence-and-key-settings), except that this entry still requires circle classifiers with radii for both qubits. The coupler bias is not touched.
- **Reset** starts at `$mux.module.reset` and accepts only an ordinary reset, because the sequence has its own herald. If the slot holds a `reset/mux_herald`, the entry does not open and names the slot.
- **The wait after the herald** is `post_delay` of `$mux.module.readout`, shown in **Resolved configuration**. If it is too short, photons left in the resonators shift the qubits during the mask and the probe. See [how to calibrate the wait](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Reps** counts attempted shots per RF and mask. Each shot takes one more readout and wait than in the standard entry.

## Read the figures

**Run** and **Analyze** look the same as in [Conditional spectroscopy](../conditional_spectroscopy/guide.md#read-the-figures): four overlaid spectra, then one fitted dip per state, the table of centers and FWHM, and the signed detunings (column − row). Here a preparation is the herald result after the mask.

Each probability divides the expected terminal pair by all terminal shots of that group, including terminal Other. Bars are one shot SEM. If both qubits have a 3×3 confusion matrix, the herald and the terminal readout are both corrected for each mask before the masks are merged, and the figure says **Readout corrected**.

## Next step

Choose a target state whose row has large detunings, then set the phase between the two lines with [Constructive phase](../constructive_phase/guide.md). If the detunings differ from the standard entry's by more than their errors, check the wait after the herald first. Nothing is written back.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
