# Conditional phase

**Readers:** operator, agent. Find the common frequency of both CZ drives at which each CZ adds a conditional phase of 180°, and save it in the CZ gate.

A CZ turns the phase of one qubit by an amount that depends on the other. The conditional phase is the target's phase with the spectator in e minus its phase with the spectator in g. A CZ needs 180°. The gains, lengths and relative phase of the two drives stay fixed during the scan.

## Sequence and key settings

Each shot runs **optional Reset → spectator I or Xπ → target Xπ/2 → n CZ gates → target Xπ/2 for X or Y → terminal mux readout**. The second Xπ/2 repeats the phase of the first for X and adds 90° for Y. At every frequency, the scan covers both spectator states and both projections with equal shots. I waits as long as Xπ.

### Prepare the form

- **Calibrations come from the library.** Run uses the target's `x90`, the spectator's `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one of these is missing, the form names the slot and blocks **Run**. The other two pulses are shown but not needed. After changing a calibration, click **Refresh**. Both qubits need circle classifiers with radii from [Two-qubit single-shot GE](../singleshot_ge/guide.md) under the same readout settings. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, shots that start in e lower the contrast. To keep only the shots that start in gg, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries). To use all four starting states, choose [Heralded conditional phase](../conditional_phase_heralded/guide.md).
- **Ramsey target** is the qubit whose phase is measured. The other one is the spectator. Either choice gives the same conditional phase.
- **Gate** starts at `$coupler.module.cz`. Set its gains to one full turn with [CZ amplitude](../cz_amplitude/guide.md) first. Without a saved gate, Gate is blank; select one or fill it in. To change a saved gate for this Run only, click **Convert to inline**. The form hides both pulse frequencies because the scan replaces them.
- **CZ gates per shot** starts at 1, 2, 5. A longer train shows a phase error more clearly. If T2 is short or the CZ leaks, go back to 1, 2, 3. Include two neighbouring numbers: 1, 3, 5 cannot tell a phase per CZ from one that is 180° larger, so Analyze gives no frequency.
- **Common CZ drive frequency** covers 0.5 ÷ gate length to each side of the gate's frequency in 51 points. A 0.5 µs gate at 5800.7 MHz scans 5799.7 to 5801.7 MHz. Without a saved gate, both endpoints are blank.

The frequency scan runs in hardware, so all its points gain shots after each round. The numbers of CZs run one after another.

## Read the figures

**Run** draws one curve per number of CZs: the measured conditional phase minus 180° × that number, shown within ±180°. A curve appears after its first round and settles as rounds are added. A line breaks where it leaves one edge and returns at the other. Bars are ±1 shot SEM. Look for the frequency where the curves cross each other. There, each CZ adds exactly 180°. The curves can cross slightly off 0 because the first and last pulses add a phase that does not depend on the number of CZs.

If both qubits have a 3×3 confusion matrix, the counts are corrected for readout errors and the figure says **Readout corrected**. In **Analyze**, turn off **Readout correction** to use the measured fractions. If g and e are misread at different rates, X and Y both gain the same offset. Without the correction, this distorts the phase and can shift the frequency by more than its standard error: by 10 kHz in a synthetic scan with a standard error of 2 kHz. Shots read as Other count in the denominator either way.

**Analyze** repeats these curves on top. Below, it shows the conditional phase per CZ at each frequency with its fit standard error, and a cubic through all of those points. The red dashed line marks where the cubic crosses 180°. The title gives that frequency with its fit standard error.

### How X and Y become a phase

1. Each projection is the target's P(e) − P(g), summed over the spectator's readout. X follows the cosine of the target's phase and Y its sine. The angle of the point (X, Y) is the phase. This holds even if decay shrinks both projections by the same factor.
2. For each spectator state, the angle grows by the same step with every CZ. One fit to the X and Y of all numbers of CZs gives that step. The starting angle and the contrast are free, so a fixed phase from the Xπ/2 pulses cancels out.
3. The step with the spectator in e minus the step with it in g is the conditional phase per CZ.

### When no frequency is given

The title then says why, and the points stay:

- **The phase does not cross 180° in the scan.** Move or widen the scan. Passing from 0° to 360° is not a crossing. If a wider scan has no crossing either, [slow the gate or choose another bias](../guide.md#if-no-frequency-gives-180).
- **The cubic crosses more than once.** Narrow the scan around the crossing you want.
- **The cubic reaches 180° where the measured points do not cross it,** or where points are missing. Take more shots or scan around that frequency.
- **The phase jumps by more than 90° between neighbouring points.** The signal is too noisy or the steps are too coarse.
- **Fewer than five frequencies have a phase per CZ, or none has.** The scan may have stopped before two numbers of CZs were measured, or the numbers include no neighbours, as in 1, 3, 5.

No limit is set on the standard error. If the phase only just touches 180°, noise can still make it look like a crossing. Before you use the value, check that the lower points pass clearly from one side of 180° to the other and follow the cubic.

## Next step

If a frequency was found, two rows are proposed. One saves this Run's gate to `$coupler.gates.cz` with both pulses at the new frequency. The other points `$coupler.module.cz` to that gate. Gains, lengths, phases and every other setting are those of this Run's gate. Otherwise nothing is proposed. Select both rows and click **Apply Selected**.

A new frequency changes the gain of one full turn, and new gains change the frequency. **Alternate [CZ amplitude](../cz_amplitude/guide.md) and this experiment until neither value changes much.** In Ding's thesis, three rounds were enough.

The gate keeps its two local Z corrections, but they belong to the old frequency. **Remeasure [Local Z](../local_z/guide.md) after changing the gate.** Do that once the conditional phase is 180°.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
