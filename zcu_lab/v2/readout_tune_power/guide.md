**Readers:** operator, agent. Sweep the readout gain, read the repeatability score and review the proposed gain.

# Readout power tuning

This experiment sweeps the readout gain and picks the gain at which the
first two reads of a block agree best. Frequency and length stay fixed.

## Sequence and key settings

One block plays the X pulse, then five reads. The X pulse mixes the g and e
populations across blocks, so the score does not follow the qubit's thermal
population. The pulse does not need to be an exact π pulse. Each
read uses the readout module's trigger timing and ends with its post-delay.
The next block starts when the fifth read's post-delay ends.

Set the readout module's **Post-delay** long enough for residual photons to
decay. The score assumes that photons left by one read do not correlate the
next read. The experiment adds no extra wait for photon decay.

- **Gain.** Start and Stop are in DAC full-scale units, above 0 and at most
  1.0. With a positive current gain, the defaults are 0.5 and 1.41 times that
  gain, about ¼ to 2 times the power. The default Stop is capped at 1.0.
- **Expts.** The default is 31 points. The points
  sit at equal ratios between Start and Stop before hardware quantization.
- **Readout frequency and Readout length.** Both stay fixed and start from the
  current point. The length sets the ADC window and moves the pulse end by the
  same amount. The module's pulse-minus-window margin, trigger offset and
  post-delay stay the same.
- **Reps and Rounds.** Every cell gets Reps × Rounds blocks, 1,000 × 30 =
  30,000 by default. Each round repeats the sweep and adds into the same sums.
  Fewer rounds give a noisier score and can move the pick. The experiment does
  not choose the block count for you.

Tune one axis at a time and keep the other two fixed. You choose the order of
gain, length and frequency, and whether to repeat a sweep after another axis
changes.

## Read the figures

Run and Analyze both show the title `Readout power tuning`. The upper legend
is inside the upper-left corner. The lower legend is inside the lower-left corner.

The score counts per read, so a longer readout gets no penalty for its time.

The upper panel shows r², the squared correlation between the first two reads
of a block after both IQ values are projected onto one axis. All five reads
feed the estimate. The experiment fits the projected covariance of all ten
read pairs to C·λ^(k−1), where k is how many reads apart the two reads are.
Then r = C/V, where V is the mean single-read variance on the same axis. The
lower panel splits the correlation as r = λ·R. λ, labeled QND, is the fraction of the
state difference that survives one read. R, labeled SNR, is the fraction of
single-read variance that comes from the qubit state.

The points are not connected. A cell whose score fails, for example when the
fitted λ falls outside 0 to 1, stays blank in both panels and is never picked.

Each cell saves a block count and first- and second-moment sums of normalized
IQ, 56 values in all. Run estimates one IQ mean and RMS distance from up to the
first four five-read blocks of the first cell in the first round. It uses that
mean and scale for every cell and round without saving them. The plots have no
error bars: these sums give r², λ and R but not their sampling errors.

Run shows the data only. Analyze and Load recompute the points from the saved
sums and pick a cell. The pick smooths log r² over five neighboring cells with
weights 1, 4, 6, 4 and 1, mirrors the weights at the sweep ends, and
renormalizes them over valid neighbors. The highest smoothed cell wins, and a
tie goes to the earlier cell. The smoothing only chooses the cell, and the
plot keeps the measured r². A red dashed line marks the pick. Its legend gives
the signed gain and that cell's measured r². The logarithmic gain axis places
points farther right as |gain| increases. Tick labels show the signed gain;
for example, −0.2 is to the right of −0.1.

## Next step

Look at the peak and its neighbors before accepting. If the pick sits at an
endpoint, widen the range and sweep again. If the points look flat, repeat the
sweep before trusting the pick.

The writeback candidate is this Run's readout module with the picked gain and
the frequency and length used in the sweep. It goes to the module that the
point's readout slot named when the Run started. If that slot is missing or
names something other than a pulse readout, there is no candidate. Nothing is
written until you review and confirm the candidate. The shared Run, Analyze,
Save and writeback steps are in
[`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md).

## Research results and limits

The December 2026 acceptance simulation drew 100 new random scenes. Each scene
got one 31-cell sweep per axis, with 30,000 blocks per cell.

- On every axis, all 100 picks kept at least 95% of the exact peak r². The
  lowest kept fractions were .988 for gain, .992 for length and .994 for
  frequency. No pick landed on a sweep end.
- All picks met the reference limits for the downstream T1 measurement,
  which allow at most +15% on the T1 Fisher standard error and +20% on the
  temperature Fisher standard error. The worst costs were +7.1% for T1 and +10.7% for
  temperature, both on the length axis. These compare model standard errors,
  not measured fit errors.
- With only the first 10,000 blocks per cell, the pass counts stayed the
  same. Exact length-peak picks fell from 72 to 52, and the worst length pick
  kept .976 of the peak r².

Every simulated sweep had a clear interior peak. The nearest endpoint sat .373
below its peak in natural-log r². Nearly flat peaks were not tested. None of
these numbers covers hardware.

The simulation ran from a frozen bundle with SHA-256
`c5999b216634af3c226f6518b136f344026a57b193508b7b9b85e9546161cb`. Its PCG64
roots were `202612052601` for scenes, `202612052602` for doses and
`202612052603` for IQ. The Fisher comparison used 31 waits over 0 to 1.5 times
the true observed T1 and a 50.28 s acquisition budget, without tuning time.
The run record names no Git commit. Commit `3cfc9596f` added the
[replay fixture](../../../tests/analysis/readout_tuning_data/README.md), which
keeps one sweep per axis from the first scene.
