**Readers:** operator, agent. How to sweep readout gain, read the score and review the proposed gain.

# Readout power tuning

Sweep readout gain at a fixed frequency and length. The experiment picks a gain
by the repeatability of two consecutive reads, without normalizing by readout time.

## Sequence and settings

Each block plays the point's X pulse, then reads five times. The X pulse mixes
the two qubit populations across blocks and does not need exact π calibration.
Every read uses the readout module's trigger timing and post-delay. There is no
additional recovery wait between blocks.

Set the module's **Post-delay** long enough for residual photons to decay to a
negligible level. Tuning assumes no photon-induced correlation between reads.
The experiment does not add a separate wait for photon decay.

In **Gain**, enter **Start** and **Stop** in DAC full-scale units and
**Expts** for the point count. Both endpoints must be positive and at most
1.0. With a positive current gain, the defaults are 0.5 and 1.41 times that
gain, about ¼ to 2 times the power. The default stop is capped at 1.0.
The sweep uses 31 points by default and accepts no fewer than 31. It spaces
the points logarithmically between the endpoints before hardware quantization.
Set the fixed **Readout frequency** and **Readout length**, or keep the
initial values from the current point. The length sets the ADC window and
changes the pulse duration by the same amount, preserving the module's
margin, trigger offset and post-delay.

## Choose the sweep order and round count

Sweep one axis at a time. Hold the other two fixed, starting with their values
at the current point. Choose which axis to sweep first and whether to repeat
an earlier sweep after changing another setting.

Each cell collects the same number of blocks, `Reps × Rounds`. The default is
1,000 × 30, or 30,000 blocks per cell. Reducing Rounds shortens the run but
gives a noisier score and can change which cell wins. The experiment does not
run a pilot or adjust the block count automatically.

## Read the plots and review the pick

The upper panel shows r², the squared correlation of the first two reads in
each block after both IQ values are projected onto the same axis. The lower
panel shows λ and R. λ is the fraction of the state difference retained per
read and measures QND behavior. R is the fraction of single-read variance due
to the qubit state and measures single-read reliability (SNR). The adjacent
correlation is r = λ·R.

Both panels show unconnected measured points. A cell scored as r² = 0
does not appear in either panel and cannot be selected.

During Run, each bar is the standard deviation of the valid round estimates
divided by the square root of the number of valid rounds. Fewer than two valid
rounds leaves the point without a bar. Run does not mark a pick.

The saved measurement data contains only the 56 pooled sums per cell, not
the round estimates. Analyze and Load recompute the points and the pick from
those sums without drawing error bars. The red dashed line marks the picked
cell. Its legend shows the picked gain and that cell's measured r². Analysis
smooths log r² with five weights, [1, 4, 6, 4, 1]/16, reflects at the sweep ends,
and renormalizes the weights over valid neighbors. Only selection uses the
smoothed scores. Ties go to the first cell in scan order.

Inspect the peak and neighboring cells before accepting a proposal. If the
pick sits at an endpoint, review the sweep range before writing back. If the
points are flat, repeat the sweep before relying on the pick. The candidate
uses this Run's readout module with the picked gain and the frequency and
length held fixed during the sweep. The destination is the module referenced
by the point's readout slot when the Run started. If the slot is missing or
does not reference a pulse readout, there is no candidate. Review and confirm
the candidate to write it. See the [common operator workflow](../operator-workflow.md)
for Run, Analyze, Save and writeback steps.

## Research results and limits

The December 2026 acceptance simulation drew 100 new random scenes. It swept
31 cells on one axis at a time, with 1,000 five-read blocks per round and 30
rounds per cell. The PCG64 roots for scene, dose and IQ generation were
`202612052601`, `202612052602` and `202612052603`, respectively. The downstream
Fisher comparison used 31 waits over 0–1.5 times the true observed T1 and a
50.28 s reference acquisition budget, excluding tuning time.

The simulation ran from a frozen bundle (SHA-256
`c5999b216634af3c226f6518b136f344026a57b193508b7b9b85e9546161cb`); the run
record does not identify a Git commit. Commit `3cfc9596f` records the
[replay fixture](../../../tests/analysis/readout_tuning_data/README.md),
which retains one sweep per axis from the first scene. The results below
cover the 100 simulated scenes, not hardware performance.

- On each axis, 100 of 100 picks retained at least 95% of the exact peak r².
  The lowest ratios were .988 for gain, .992 for length and .994 for
  frequency. No pick landed at a sweep boundary.
- All 100 picks on each axis met the reference thresholds for T1 Fisher
  standard error (+15% or less) and temperature Fisher standard error
  (+20% or less). The largest increases were 7.1% for T1 and 10.7% for
  temperature, both on the length axis. These are model-based standard
  error comparisons, not measured fit errors.
- Using only the first 10,000 blocks from each cell gave the same pass
  counts. The number of exact length-peak picks fell from 72 to 52, and the
  worst length pick retained .976 of the peak r².

Every simulated sweep had a clear interior peak. Even the closest endpoint
was .373 below its peak in natural-log r². The research did not test nearly
flat peaks.
