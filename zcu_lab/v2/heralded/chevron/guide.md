# Heralded chevron

**Readers:** operator, agent. Compare the target CZ chevron with three spectator branches classified before the drive.

The measured herald class selects the analysis branch. It does not change any pulse.

## Sequence and key settings

Each shot applies optional reset, one nominal I/Xπ preparation, mux herald, simultaneous two-line drive, simultaneous double Xπ contrast, and terminal mux readout. The four nominal preparations get equal attempts, not equal retained counts.

Select `heralded/chevron`. Bind Qubit1, Qubit2, mux and coupler as described in the [two-qubit setup](../../two_qubit/guide.md#bind-qubit-positions-and-readout-tones).

- Choose calibrated Qubit1 and Qubit2 Xπ pulses and a full mux readout with GE Post circles and radii on both tones. Set the same pre-delay (µs) on both Xπ pulses so they start together in preparation and terminal contrast. Both reads use the same mux module. Check that its `post_delay` leaves enough time after herald before the drive, including the ADC integration window. The ADC window does not extend the programmed wait.
- Leave **Reset** blank or select an ordinary reset. This experiment acquires its own herald read and does not accept a herald reset mask.
- **Gate** references `$coupler.module.cz`. If the slot is missing, fill the inline cosine template with each pulse's signed gain, length and NQZ. The sweep supplies the shared carrier and replaces both envelope lengths. It keeps signed gains and relative phase fixed. Use positive durations for the full envelope, not just the plateau. See [ordinary chevron setup](../../two_qubit/chevron/guide.md#prepare-the-form) to choose the sweep span and spacing.
- **Reps × Rounds** gives the attempted shots **per preparation** at each frequency and duration. A full scan attempts four times that many shots per point. Check retained counts if you stop early or a branch is blank.

## Read the figures

| Measured herald (Qubit1, Qubit2) | Inferred drive input | Terminal bin counted as return |
| --- | --- | --- |
| gg | \|00⟩ | ee |
| ge | \|01⟩ | eg |
| eg | \|10⟩ | ge |
| ee (target) | \|11⟩ | gg |

Live and Analyze put all four chevrons on the same 0–1 color scale. For each cell, first pool counts across nominal preparations. Divide the return count by all terminal counts for that herald class, including terminal `other`. Gray cells have no measured probability. A cell with shots but no return hits has probability zero. Native Save retains all four preparation branches and all 81 herald × terminal bins per branch and sweep point, including herald `other`.

The cross marks the lowest measured target return. The duration plots show the target at that frequency and at the first and last scan frequencies, with shot SEM on the measured points. The rate plot shows a weighted cosine estimate and its fit SE for each usable target trace. Slices without a usable fit report why; a fitted rate below the inverse saved duration span is marked unresolved. Missing spectator data does not block the target fit. Readout labels do not confirm the qubit state, and return probability is not gate fidelity.

## Next step

Use the target valley and duration traces to choose a frequency and length window for a follow-up CZ measurement. This experiment does not write back. See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for saving and loading runs.
