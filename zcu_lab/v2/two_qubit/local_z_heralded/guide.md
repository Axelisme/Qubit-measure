# Heralded Local Z

**Readers:** operator, agent. Measure the angle that each CZ adds to either qubit on its own like [Local Z](../local_z/guide.md), but name each shot's state by a measurement and use all four starting states.

A herald readout finds the pair's state. An X mask then flips neither, one or both qubits. The state before the first Xπ/2 is the herald result with the masked qubits flipped. For example, herald ge followed by an Xπ on Qubit1 counts as ee. Shots that start thermally excited are used too. Linear keeps every shot. Circle drops herald Other and centroid3 drops herald f.

**Set the conditional phase to 180° with [Heralded conditional phase](../conditional_phase_heralded/guide.md) first.** Here, about half of the shots have the other qubit in e, and the analysis subtracts exactly 180° per CZ from them. About half of any remaining error goes into both corrections: at 182°, they are off by about 1°.

## Sequence and key settings

Each shot runs **optional ordinary Reset → mux herald → wait → X mask (II, IX, XI or XX) → target Xπ/2 → n CZ gates → target Xπ/2 for X or Y → terminal mux readout**. States and masks name Qubit1, then Qubit2. For every target, projection and number of CZs, the four masks follow one another with equal shots, and I waits as long as Xπ. The mask does not depend on the herald result.

The mask gives all four states similar numbers of shots even if the thermal population is uneven. The label assumes a correct herald and mask. Xπ errors and decay after the herald remain in the signal and lower the contrast.

- **Gate and CZ gates per shot** work as in [Local Z](../local_z/guide.md#prepare-the-form), with the same starting values.
- **Calibrations** also come from the library. Run needs both qubits' `x180` and `x90`, and `$mux.module.readout`.
- **Reset** starts at `$mux.module.reset` and accepts only an ordinary reset, because the sequence has its own herald. If the slot holds a `reset/mux_herald`, the entry does not open and names the slot.
- **The wait after the herald** is `post_delay` of `$mux.module.readout`, shown in **Resolved configuration**. If it is too short, photons left in the resonators shift the qubits during the mask and the first Xπ/2. See [how to calibrate the wait](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Reps** counts attempted shots per target, projection, number of CZs and mask. Each shot takes one more readout and wait than in the standard entry.

## Read the figures

**Run** and **Analyze** look the same as in [Local Z](../local_z/guide.md#read-the-figures). The points merge the four starting states, weighted by their shots.

### How the four states become one line

[X and Y give the phase](../local_z/guide.md#how-x-and-y-become-a-correction) as in the standard entry, with three more steps:

1. A target that starts in e gives X and Y with the opposite sign. Both are reversed for those shots.
2. If the other qubit starts in e, each CZ adds the conditional phase. The analysis subtracts 180° per CZ, so every state shows the phase with the other qubit in g.
3. The four states are fitted together with one shared slope. Each keeps its own contrast and starting angle.

If both qubits have usable confusion matrices, the herald and the terminal readout are both corrected for each mask before the states are formed, and the figure says **Readout corrected**.

A qubit has no correction if any of the four states lacks a phase at three or more numbers of CZs, two of them neighbours. The merged points can still look complete. As in the standard entry, [check the bars before you use the values](../local_z/guide.md#when-no-correction-is-given).

## Next step

Writeback works as in [Local Z](../local_z/guide.md#next-step): it replaces both corrections and nothing else, and only if both qubits have one. If the result differs from the standard entry's by more than their errors, check the conditional phase and the wait after the herald first.

Files from before the X mask no longer load; see the [file change note](../../../../docs/storage-format-history/2026-12-21-local-z-heralded-x-mask.md). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
