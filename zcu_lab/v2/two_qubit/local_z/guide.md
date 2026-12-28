# Local Z

**Readers:** operator, agent. Measure the angle that each CZ adds to either qubit on its own, and save its negative as the two local Z corrections of the CZ gate.

Besides the conditional phase, a CZ turns each qubit by an angle of its own. That angle is defined with the other qubit in g. No pulse is needed to undo it: later sequences subtract it in software from the phase of the pulses that follow. One Run measures both qubits, each in turn as the Ramsey target.

**Set the conditional phase to 180° with [Conditional phase](../conditional_phase/guide.md) first.**

## Sequence and key settings

Each shot runs **optional Reset → target Xπ/2 → n CZ gates → target Xπ/2 for X or Y → terminal mux readout**. The second Xπ/2 repeats the phase of the first for X and adds 90° for Y. The other qubit gets no pulse of its own. For every number of CZs, the scan covers both targets and both projections with equal shots.

### Prepare the form

- **Calibrations come from the library.** Run uses both qubits' `x90` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. You can mix classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, shots that start in e lower the contrast. To keep only the shots that start in gg, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries). To use all four starting states, choose [Heralded Local Z](../local_z_heralded/guide.md).
- **Gate** starts at `$coupler.module.cz`. Finish its frequency, gains, length and relative phase first, because each of them changes the angle. Without a saved gate, Gate is blank; select one or fill it in. To change a saved gate for this Run only, click **Convert to inline**. The corrections already in the gate may be blank. They are not applied here.
- **CZ gates per shot** starts at 0, 1, 2, 3, 4. Enter three or more numbers in steps of one. A longer train gives a smaller error, until decay removes the signal.

The numbers of CZs run one after another, from the first to the last.

## Read the figures

**Run** draws one curve per qubit: its accumulated phase against the number of CZs. A point appears after its first round and settles as rounds are added. The line breaks at a missing point. Bars are ±1 shot SEM. Each curve should be a straight line.

**Analyze** draws the same points with a straight line fitted to each qubit. The slope is the angle per CZ. The title gives each correction, which is the slope with the opposite sign, with its fit standard error.

If both saved readout error tables are usable, analysis corrects the counts and the figure says **Readout corrected**. In **Analyze**, turn off **Readout correction** to use the measured fractions. If g and e are misread at different rates, X and Y both gain the same offset. Without the correction, this can shift the angle by more than its standard error: by 4° in a synthetic scan with a standard error of 0.3°. Shots read as Other or f count in the denominator either way.

### How X and Y become a correction

1. Each projection is the target's P(e) − P(g), summed over the other qubit's readout. X follows the cosine of the target's phase and Y its sine. The angle of the point (X, Y) is the phase. This holds even if decay shrinks both projections by the same factor.
2. That angle is only known within one full turn. The turns are added so that all points of a qubit follow one line. A phase near 180° per CZ is therefore not misread as one near −180°.
3. Points with smaller error bars weigh more in the fitted line. Its start is free, so a fixed phase from the two Xπ/2 pulses does not enter the correction.

A full extra turn per CZ cannot be seen and does not matter, because it is the same correction.

If the other qubit starts in e, each CZ adds the conditional phase as well. At exactly 180° this reverses X and Y after an odd number of CZs, which lowers the contrast but leaves the angle. At any other conditional phase, those shots also shift the correction.

### When no correction is given

The title then names the qubit and the reason, and its points stay. The fit needs a phase at three or more numbers of CZs, two of them neighbours. The Run may have stopped too early, or a herald filter may have rejected every shot of a point.

No limit is set on the standard error, and noise alone also gives a line. Before you use the values, check that the points follow their line within their bars and that the bars are only a few degrees. Bars of tens of degrees mean that there is almost no signal, whatever the title says.

Analyze can use the saved scan axis and counts even when the saved configuration cannot be restored. Writeback still needs the saved gate.

## Next step

If both qubits have a correction, two rows are proposed. One saves this Run's gate to `$coupler.cz` with both corrections replaced. The other points `$coupler.module.cz` to that gate. The pulses are those of this Run's gate. If either correction is missing, nothing is proposed. Select both rows and click **Apply Selected**.

[Paired RB](../rb/guide.md) reads both corrections from the gate and applies them after each CZ. **Remeasure Local Z after changing the gate's frequency, gains, length, waveform or relative phase, or the DC operating point.**

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
