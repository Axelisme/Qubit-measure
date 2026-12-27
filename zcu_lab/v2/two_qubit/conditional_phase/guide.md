# Conditional phase

**Readers:** operator, agent. Find the common frequency of both CZ drives at which each CZ adds a conditional phase of 180°, and save it in the CZ gate.

A CZ turns the phase of one qubit by an amount that depends on the other. The conditional phase is the target's phase with the spectator in e minus its phase with the spectator in g. A CZ needs 180°. The gains, lengths and relative phase of the two drives stay fixed during the scan.

## Sequence and key settings

Each shot runs **optional Reset → spectator I or Xπ → target Xπ/2 → n CZ gates → target Xπ/2 for X or Y → terminal mux readout**. The second Xπ/2 repeats the phase of the first for X and adds 90° for Y. At every frequency, the scan covers both spectator states and both projections with equal shots. I waits as long as Xπ.

### Prepare the form

- **Calibrations come from the library.** Run uses the target's `x90`, the spectator's `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check them. If one of these is missing, the form names the slot and blocks **Run**. The other two pulses are shown but not needed. After changing a calibration, click **Refresh**. Each qubit needs a linear, circle, or centroid3 classifier under the same readout settings. You can mix classifier types. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones).
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. Without a reset, shots that start in e lower the contrast. To keep only the shots that start in gg, use a [mux herald](../guide.md#herald-reset-and-dedicated-heralded-entries). To use all four starting states, choose [Heralded conditional phase](../conditional_phase_heralded/guide.md).
- **Ramsey target** is the qubit whose phase is measured. The other one is the spectator. Either choice gives the same conditional phase.
- **Gate** starts at `$coupler.module.cz`. Set its gains to one full turn with [CZ amplitude](../cz_amplitude/guide.md) first. Without a saved gate, Gate is blank; select one or fill it in. To change a saved gate for this Run only, click **Convert to inline**. The form hides both pulse frequencies because the scan replaces them.
- **CZ gates per shot** starts at 1, 2, 4. A longer train shows a phase error more clearly, and an even number cancels [an offset of X and Y](#what-the-error-does-not-include). If T2 is short or the CZ leaks, use 1, 2, 3. Include 1: after 2, 4 or any other even number of CZs, 0° per CZ looks the same as 180°, so Analyze gives no frequency for even numbers alone.
- **Common CZ drive frequency** covers 0.5 ÷ gate length to each side of the gate's frequency in 51 points. A 0.5 µs gate at 5800.7 MHz scans 5799.7 to 5801.7 MHz. Both endpoints are blank without a saved gate, or if a pulse has an Arb waveform, whose length the library does not store.

The frequency scan runs in hardware, so all its points gain shots after each round. The numbers of CZs run one after another.

## Read the figures

Analyze needs the saved configuration in addition to the saved counts and readout tables.

**Run** draws one curve per number of CZs: the measured conditional phase minus 180° × that number, shown within ±180°. A curve appears after its first round and settles as rounds are added. A line breaks where it leaves one edge and returns at the other. Bars are ±1 shot SEM. Look for the frequency where the curves cross each other. There, each CZ adds exactly 180°. The curves can cross slightly off 0 because the [first and last pulses add a phase](#what-the-error-does-not-include) that does not depend on the number of CZs.

If both saved readout error tables are usable, analysis corrects the counts and the figure says **Readout corrected**. In **Analyze**, turn off **Readout correction** to use the measured fractions. If g and e are misread at different rates, X and Y both gain the same offset. Without the correction, this [distorts the phase](#what-the-error-does-not-include) and can shift the frequency by more than its error. Shots read as Other or f count in the denominator either way.

**Analyze** repeats these curves on top. Below, it shows how far all of them together are from 180° per CZ at each frequency: the root mean square (RMS) of their values in the upper plot. The red dashed line marks where this distance is smallest, and the title gives that frequency with its 1σ error from shot noise. The red diamond is the distance there, interpolated between the scan points, so it can lie well below them. Nothing is fitted to the curves. Away from this frequency the gate leaks into the coupler and the curves bend or fold back, which does not affect the result.

### How X and Y become a phase

1. Each projection is the target's P(e) − P(g), summed over the spectator's readout. X follows the cosine of the target's phase and Y its sine. The angle of the point (X, Y) is the phase. This holds even if decay shrinks both projections by the same factor.
2. The phase with the spectator in e minus the phase with it in g is the conditional phase after that number of CZs. Subtracting 180° per CZ gives the plotted value.
3. The distance is smoothed over about one point. A parabola through its lowest point and both neighbours gives the frequency between the scan points.

### When no frequency is given

The title then says why, and the points stay:

- **The curves come closest at the edge of the scan.** Move or widen the scan. If a wider scan has no frequency either, [slow the gate or choose another bias](../guide.md#if-no-frequency-gives-180).
- **The curves are still more than 10° away** at that frequency. The dotted line in the lower plot marks this limit. They never meet at 180°, the steps are too coarse, or the signal is too noisy. Take more shots or scan more finely around the lowest point.
- **A point next to the closest one is missing.** Take more shots or scan around that frequency.
- **Fewer than two numbers of CZs were measured,** for example after an early Stop.
- **All numbers of CZs share a divisor,** as in 2, 4. Add 1.

Noise alone rarely passes these checks with three numbers of CZs, but more often with two. Before you use the value, check that the curves cross near the red line. A second dip near the dotted line in the lower plot means that another frequency also gives 180°. The title names only the closest one; narrow the scan around the one you want.

### What the error does not include

The error covers shot noise only. Two effects move every scan of the same gate by the same amount:

- **X and Y each have an offset.** Uncorrected readout errors and poor Xπ/2 pulses add one. At 180° per CZ, the offset turns the phases of the two spectator states in opposite directions after an odd number of CZs and in the same direction after an even number. Only odd numbers therefore shift the result. In a synthetic scan of a 1.2 µs square gate, an offset of 0.05 moved it by up to 2 kHz with 1, 2, 4 CZs and by up to 7 kHz with 1, 2, 5.
- **The first and last pulses add a phase of their own.** The curves then cross slightly off 0. With 1, 2, 4 CZs, a fixed 6° moves the result by 2° per CZ.

## Next step

If a frequency was found, two rows are proposed. One saves this Run's gate to `$coupler.cz` with both pulses at the new frequency. The other points `$coupler.module.cz` to that gate. Gains, lengths, phases and every other setting are those of this Run's gate. Otherwise nothing is proposed. Select both rows and click **Apply Selected**.

A new frequency changes the gain of one full turn, and new gains change the frequency. **Alternate [CZ amplitude](../cz_amplitude/guide.md) and this experiment until neither value changes much.** In Ding's thesis, three rounds were enough.

The gate keeps its two local Z corrections, but they belong to the old frequency. **Remeasure [Local Z](../local_z/guide.md) after changing the gate.** Do that once the conditional phase is 180°.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
