# Two-qubit RB

**Readers:** operator, agent. Estimate the error of the CZ gate from how fast random Clifford sequences stop returning to gg, without and with an added CZ.

Each random sequence ends with one Clifford that undoes it, so a perfect sequence returns to gg. Errors make the return fall as the sequence gets longer. **Reference** plays random two-qubit Cliffords. **CZ interleaved** plays the same Cliffords with one CZ added after each. The added CZ makes the second curve fall faster, and the ratio of the two decay rates gives its error. Errors from preparation and readout change the height of a curve, not its decay rate.

**Calibrate the CZ first: [Conditional phase](../conditional_phase/guide.md) at 180°, then both [Local Z](../local_z/guide.md) corrections.**

## Sequence and key settings

Each shot runs **optional Reset → random Cliffords → one recovery Clifford → terminal mux readout**. A Clifford takes 1.5 CZs on average, so Reference contains CZs too. After every CZ, both local Z corrections of the gate are applied to the pulses that follow. Both qubits finish a Clifford before the next one starts.

### Prepare the form

- **Calibrations come from the library.** Run uses both qubits' `x90` and `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. The two qubits can use different classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, shots that start in e lower the return. To keep only the shots that start in gg, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries). To use all four starting states, choose [Heralded two-qubit RB](../rb_heralded/guide.md).
- **Gate** starts at `$coupler.module.cz`. Both local Z corrections must be filled in. If one is missing, the form names the qubit and blocks **Run** until you run [Local Z](../local_z/guide.md). Also, each qubit's pulses must use the same generator as its CZ line. To change a saved gate for this Run only, click **Convert to inline**.
- **Random Clifford depths** starts at 0, 2, 5, 10, 20, 40, 80 and does not count the recovery Clifford. The fit needs four or more depths. Cover the whole decay, from depth 0 to where the curves flatten.
- **Sequence seeds** starts at 0 to 19, which is 20 random sequences. Both curves use the same ones, and a seed always gives the same sequence. Both lists are sorted, and duplicates are removed.
- **Reps** and **Rounds** set the shots per sequence, curve and depth. More shots reduce the scatter from counting only. **More sequences** reduce the difference between sequences, which usually limits the interval.

The starting values make 2.8 million shots: 20 sequences, two curves, seven depths, 1000 reps and 10 rounds. Each sequence and curve is one program that covers every depth. All programs are compiled before the first shot. If a depth is too long for the board, Run stops there and names the program and the memory limit.

## Read the figures

**Run** draws the return probability P(g,g) against the number of random Cliffords. Each pale dot is one sequence. Each large marker is the mean of its sequences, with a bar of ±1 shot SEM. Lines connect the means. Nothing is fitted. The line above the plot counts the sequences measured so far in each curve. Until both counts are equal, the curves average different sequences and are not comparable.

The pale dots show how much the sequences differ. One dot far from the others is one unusual sequence. A cloud that widens with depth means that errors depend on the sequence. The bar shows only the counting error of the mean, so it can be much smaller than the cloud.

**Analyze** draws the same points with one decay curve per color. The title gives the CZ fidelity, its 95% interval and the number of sequences used.

The Run saves each qubit's class labels and confusion matrix, if present. The figure says **Readout corrected** when both saved matrices can be used. Otherwise it shows the measured fractions. In **Analyze**, turn off **Readout correction** to use those fractions even when both matrices are usable. Shots classified as Other or f count in the denominator either way. The correction changes the height of both curves and the shot SEM bars.

### How the curves become a fidelity

1. The sequences are averaged with equal weight at each depth.
2. Each curve is fitted with `A × p^depth + B`. A and B are free in both curves, so readout errors and leakage may move the tail away from 25%.
3. The CZ error is `3/4 × (1 − p_interleaved / p_reference)`, and the fidelity is one minus this error.
4. For the interval, whole sequences are drawn again at random 1000 times. A drawn sequence brings both curves and all its depths. The interval contains the middle 95% of the results.

The interval covers which sequences were drawn and how many shots were taken. It does not cover a CZ error that differs between the two curves, such as heating by the added CZs or errors that add up coherently. A fidelity above 100% means that the interleaved curve fell more slowly. It is shown as calculated; read it as an error too small to resolve, not as a real gain.

### When no fidelity is given

The title then gives the reason, and the points stay. The fit needs four or more depths and two or more sequences that were measured at every depth in both curves. After a Stop, the sequences that finished are used. The fidelity is also missing if a curve does not decay or if more than 10% of the repeated draws cannot be fitted.

## Next step

- **The return collapses within the first few Cliffords.** Something is not calibrated. Check the conditional phase and Local Z first, then both qubits' Xπ/2 and Xπ.
- **The curves are still falling steadily at the last depth.** The tail is a guess. Add a deeper point.
- **Most of the decay happens before the second depth.** Add shallower points.
- **The interval is too wide, but the bars are small.** Add sequences, not shots.

The fidelity does not say which CZ setting to change. Nothing is written back.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
