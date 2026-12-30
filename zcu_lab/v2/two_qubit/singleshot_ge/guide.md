# Two-qubit single-shot GE

**Readers:** operator, agent. Calibrate how both qubits are read in single shots, and check whether the readouts affect each other and whether a gg herald waits long enough.

Each shot is read once for both qubits after preparing gg, ge, eg or ee. The first letter is Qubit1. The run keeps the IQ of every shot.

## Sequence and key settings

Each shot runs **optional Reset → I or Xπ on each qubit at the same time → mux readout**. All shots of gg come first, then ge, eg and ee. I takes as long as Xπ, so the time before the readout is the same for all four. Stopping keeps the preparations that were completed, but **Analyze** needs all four.

- **Calibrations come from the library.** Run uses each qubit's `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one is missing, the form names the slot and blocks **Run**. After changing a calibration, click **Refresh**. Only these two qubits' tones are played. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. The first run needs no classifier, so leave **Reset** blank or use an ordinary reset. Selecting a gg herald before both qubits have classifiers stops the run with `classifier missing`.
- **Shots** are attempted after each preparation. Each qubit's g or e cloud merges two preparations, so it holds twice as many. A herald keeps fewer.
- **Relaxation wait** starts at five times the longer T₁ of the two qubits. Without a reset or herald, a shorter wait leaves excitation from the previous shot.

### Run it twice, then check the herald wait

1. Run without a herald. Check the figure, then apply the writeback to save both classifiers.
2. Click **Refresh**, select a `reset/mux_herald` module that keeps gg in **Reset**, and run again. See [how to set it up](../guide.md#herald-reset-and-dedicated-heralded-entries). Only shots whose first readout found both qubits in g are kept. Apply this writeback too, because the preparation is now cleaner.
3. Double the readout's **Post-delay** in the library, click **Refresh** and run again. The herald and the final readout share this wait. If the diagonal of the matrix does not rise, the shorter wait was long enough, so restore it. If it rises, keep the longer wait and double it again.

Compare a change with its counting error, `√(p(1 − p)/N)` for a fraction p of N kept shots. At p = 98% and N = 20,000 it is 0.1 percentage points.

## Read the figures

**Run** and **Analyze** show one IQ panel per qubit. Blue shots were prepared in g and red ones in e, whatever the other qubit's state. In each bin the more common color dominates, and opacity rises with the log of the number of shots. A herald drops the rejected shots from the figure. The numbers of kept shots are in the **Analyze** text summary.

In **Analyze**, set **Qubit1 classifier** and **Qubit2 classifier** independently. Both default to `circle`. To change the classifier without measuring again, **Load** the original Run, change the selection and analyze again.

**Analyze** adds the following:

- **Fitted centers** and the dashed boundary. With `circle`, a shot counts as g or e if it lies inside that circle and nearer to that center. Anything else is Other, which does not identify a leakage state. With `linear`, a shot counts as e only when its projected IQ is strictly above the threshold. A shot at or below the threshold is g.
- **Readout fidelity** is the average fraction of shots on the right side of the best dividing line for their prepared state. It includes preparation errors such as thermal excitation and Xπ errors.
- **Shift when the other qubit is e** is how far this qubit's clouds move, on average, when the other qubit is prepared in e instead of g, as a fraction of the g–e distance. An imperfect preparation of the other qubit makes it smaller. It also includes any change of this qubit's population caused by the other qubit's Xπ.
- **Confusion matrix.** Each row is a preparation and sums to 100% of its kept shots. Each column is what was read. A shot is Other if either qubit is Other. If both classifiers are linear, there is no Other column. These are measured fractions, so they include preparation errors. A large shift can leave the matrix almost unchanged, because the fitted centers lie between the shifted clouds. Read both.

If a qubit cannot be calibrated, the IQ panels remain and the reason replaces the joint matrix. The other qubit retains its calibration if it succeeded. To see the fitted histograms, residuals and SNR, run [mux single-shot GE](../../mux/singleshot_ge/guide.md).

## Next step

The writeback replaces the two qubits' classifiers and readout fidelities in `$mux.module.readout`. A circle calibration saves the centers, radius and a 3×3 confusion matrix. A linear calibration saves the angle, threshold and a 2×2 confusion matrix. The per-qubit matrices remove the fitted preparation errors; the joint figure shows the measured fractions. Everything else is written as this Run used it. Edits made to that library module after the Run are overwritten; check **Changes from library**. Nothing is proposed unless both qubits have a calibration. An unchecked proposal has a note that explains what to review.

If a shift is above 10%, the note warns that the correction is inaccurate, because it treats the two qubits separately. The proposal can still be applied. To reduce the shift, change the readout frequencies or gains, then calibrate again.

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
