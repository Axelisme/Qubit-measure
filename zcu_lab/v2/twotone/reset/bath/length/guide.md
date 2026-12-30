**Readers:** operator, agent. Sweep the bath-reset duration and find where its phase-dependent IQ contrast settles.

## Sequence and key settings

Optional **Reset** → optional **Preparation pulse** → simultaneous cavity and qubit tones → π/2 at 0°, 90°, 180° or 270° absolute after the cavity tone → **Readout**.

- Calibrate readout and verify the π/2 in **Tested reset**. The cavity RF and gain start from `$qubit.ext.reset_bath_freq` and `$qubit.ext.reset_bath_gain`; use settings checked in the bath frequency sweep.
- Set **Qubit-tone duration** to span the rise and a plateau. The cavity duration follows it with the configured cavity-minus-qubit duration difference held fixed. Keep both durations positive.
- **Relax delay** starts at 5 × T1 (150 µs if T1 is absent). If T1 is invalid, enter the wait. Each of the **Rounds** passes measures every duration once, so a completed run holds **Reps** × **Rounds** shots for each phase at each duration.

## Read the figures

Live shows the four phase branches versus qubit-tone duration (µs) on one principal IQ axis estimated from all four branches. This projection is not a population. Analyze shows I and Q separately so you can see both components of the phase differences. Bars are shot SEM along the displayed axis: sample SD divided by √(retained shots), not fit error. Mean-only files show no bars. After Stop, durations can hold different numbers of shots; every mean and bar uses the shots acquired at that point.

The contrast panel shows |S180−S0|² + |S270−S90|² (a.u.²), with S the complex phase-branch mean. The contrast bars use a first-order approximation from the four phase branches' shot moments in the same acquisition. The moments pool retained shots across rounds and include projection noise. Changes in the round means contribute to the pooled scatter; the bars neither estimate nor remove drift. A point with missing or insufficient phase moments keeps its marker but has no contrast bar. Contrast is not a population or reset fidelity. Compare the acquired points; a flat trace with no resolved response does not establish a plateau.

## Next step

Choose a duration once contrast has settled after a resolved change; extend **Stop** if contrast is still changing. Enter the duration manually, then verify state preparation in the bath phase step. There is no writeback.

Shared GUI steps: [`zcu_lab/v2/operator-workflow.md`](../../../../operator-workflow.md).
