# Heralded two-qubit RB

**Readers:** operator, agent. Estimate the error of the CZ gate like [Two-qubit RB](../rb/guide.md), but name each shot's starting state by a measurement and use all four starting states.

A herald readout finds the pair's state. An X mask then flips neither, one or both qubits. The state before the first Clifford is the herald result with the masked qubits flipped. For example, herald ge followed by an Xπ on Qubit1 counts as ee. A shot returns if the terminal readout finds that same state. Shots that start thermally excited are used too. Linear keeps every shot. Circle drops herald Other and centroid3 drops herald f.

**Calibrate the CZ first: [Heralded conditional phase](../conditional_phase_heralded/guide.md) at 180°, then both [Heralded Local Z](../local_z_heralded/guide.md) corrections.**

## Sequence and key settings

Each shot runs **optional ordinary Reset → mux herald → wait → X mask (II, IX, XI or XX) → random Cliffords → one recovery Clifford → terminal mux readout**. States and masks name Qubit1, then Qubit2. The Cliffords are the same as in the [standard entry](../rb/guide.md#sequence-and-key-settings) for the same seed. For every sequence and curve, one program covers the four masks and all depths with equal shots, and I waits as long as Xπ. The mask does not depend on the herald result.

The mask gives all four states similar numbers of shots even if the thermal population is uneven. The label assumes a correct herald and mask. Xπ errors and decay after the herald lower the return at every depth, but do not change the decay rate.

- **Gate, depths and seeds** work as in [Two-qubit RB](../rb/guide.md#prepare-the-form), with the same starting values. **Calibrations** are the same as well.
- **Reset** starts at `$mux.module.reset` and accepts only an ordinary reset, because the sequence has its own herald. If the slot holds a `reset/mux_herald`, the entry does not open and names the slot.
- **The wait after the herald** is `post_delay` of `$mux.module.readout`, shown in **Resolved configuration**. If it is too short, photons left in the resonators shift the qubits during the mask and the first Cliffords. See [how to calibrate the wait](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Reps** counts attempted shots per sequence, curve, depth and mask. The starting values make 11.2 million shots, four times as many as in the standard entry. Each shot also takes one more readout and wait.

## Read the figures

**Run** and **Analyze** look the same as in [Two-qubit RB](../rb/guide.md#read-the-figures). The vertical axis is the probability to return to the starting state. The points merge the four starting states, weighted by their shots.

### How the four states become one fidelity

[The decays give the fidelity](../rb/guide.md#how-the-curves-become-a-fidelity) as in the standard entry, with two differences:

1. The four states are fitted together with one shared decay rate per curve. Each state keeps its own A and B in each curve, because decay and readout errors affect e and g differently. Points with smaller shot errors weigh more in this fit.
2. The curve in the figure merges the four fitted states with the same shot weights as the points.

If both qubits have usable confusion matrices, the herald and the terminal readout are both corrected for each mask before the states are formed, and the figure says **Readout corrected**.

A sequence is used only if every one of the four states has shots at every depth in both curves. If fewer than two sequences qualify, [there is no fidelity](../rb/guide.md#when-no-fidelity-is-given). The merged points can still look complete.

## Next step

Follow [Two-qubit RB](../rb/guide.md#next-step). If the fidelity differs from the standard entry's by more than their intervals, check the wait after the herald first. Nothing is written back.

Files from before the X mask no longer load; see the [file change note](../../../../docs/storage-format-history/2026-12-21-rb-heralded-x-mask.md). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
