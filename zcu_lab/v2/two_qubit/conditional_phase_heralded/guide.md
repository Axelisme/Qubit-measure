# Heralded conditional phase

**Readers:** operator, agent. Find the common CZ drive frequency for a conditional phase of 180° per CZ like [Conditional phase](../conditional_phase/guide.md), but name each shot's state by a measurement and use all four starting states.

A herald readout finds the pair's state. An X mask then flips neither, one or both qubits. The state before the first Xπ/2 is the herald result with the masked qubits flipped. For example, herald ge followed by an Xπ on Qubit1 counts as ee. Shots that start thermally excited are used too. Only a herald that reads Other drops its shot.

## Sequence and key settings

Each shot runs **optional ordinary Reset → mux herald → wait → X mask (II, IX, XI or XX) → target Xπ/2 → n CZ gates → target Xπ/2 for X or Y → terminal mux readout**. States and masks name Qubit1, then Qubit2. At every frequency and projection the four masks follow one another with equal shots, and I waits as long as Xπ. The mask does not depend on the herald result.

The mask replaces the spectator's I or Xπ of the standard entry. It also gives all four states similar numbers of shots if the thermal population is uneven. The label assumes a correct herald and mask. Xπ errors and decay after the herald remain in the signal and lower the contrast.

- **Ramsey target, Gate, CZ gates per shot and Common CZ drive frequency** work as in [Conditional phase](../conditional_phase/guide.md#prepare-the-form), with the same starting values.
- **Calibrations** also come from the library. Run needs both qubits' `x180`, the target's `x90` and `$mux.module.readout`.
- **Reset** starts at `$mux.module.reset` and accepts only an ordinary reset, because the sequence has its own herald. If the slot holds a `reset/mux_herald`, the entry does not open and names the slot.
- **The wait after the herald** is `post_delay` of `$mux.module.readout`, shown in **Resolved configuration**. If it is too short, photons left in the resonators shift the qubits during the mask and the first Xπ/2. See [how to calibrate the wait](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Reps** counts attempted shots per sweep point and mask. Each shot takes one more readout and wait than in the standard entry.

## Read the figures

**Run** and **Analyze** look the same as in [Conditional phase](../conditional_phase/guide.md#read-the-figures), and the title gives a frequency or the [reason for none](../conditional_phase/guide.md#when-no-frequency-is-given) by the same rules.

### How the four states become one phase

[X and Y give the phase](../conditional_phase/guide.md#how-x-and-y-become-a-phase) as in the standard entry, with two more steps:

1. A target that starts in e gives X and Y with the opposite sign. Both are reversed for those shots, so every state shows the phase of a target that starts in g.
2. For each spectator state, the shots with the target starting in g and in e are fitted together with one shared phase per CZ. Each keeps its own contrast and starting angle. If either lacks the data for a fit, that frequency is skipped.

The upper curves merge the two target starts, weighted by their shots. If both qubits have a 3×3 confusion matrix, the herald and the terminal readout are both corrected for each mask before the states are formed, and the figure says **Readout corrected**.

## Next step

Writeback and the rounds with [CZ amplitude](../cz_amplitude/guide.md) work as in [Conditional phase](../conditional_phase/guide.md#next-step): only the frequency of both CZ pulses changes, and [Local Z](../local_z/guide.md) must be remeasured afterwards. If the result differs from the standard entry's by more than their errors, check the wait after the herald first.

Files from before the X mask no longer load; see the [file change note](../../../../docs/storage-format-history/2026-12-21-conditional-phase.md). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
