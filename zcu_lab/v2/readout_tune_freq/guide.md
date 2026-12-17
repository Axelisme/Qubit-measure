**Readers:** operator, agent. Sweep the readout frequency, read the repeatability score and review the proposed frequency.

# Readout frequency tuning

This experiment sweeps the readout frequency and picks the frequency at which
the first two reads of a block agree best. Gain and length stay fixed.

## Sequence and key settings

One block plays the X pulse, then five reads, all at the same
frequency. Each read ends with the readout module's post-delay, and the
next block starts when the fifth read's post-delay ends. The X pulse does not
need to be an exact π pulse. Set the readout module's post-delay long
enough for residual photons to decay, because the score assumes that photons
left by one read do not correlate the next read.

- **Frequency.** Start and Stop are in MHz and have no default. Cover both
  sides of the expected peak. The points are evenly spaced before hardware
  quantization. The generator and the ADC move to each frequency together.
- **Expts.** The default is 31 points.
- **Readout gain and Readout length.** Both stay fixed and start from the
  current point. The length sets the ADC window and moves the pulse end by the
  same amount. The module's pulse-minus-window margin, trigger offset and
  post-delay stay the same.
- **Reps and Rounds.** Every cell gets Reps × Rounds blocks, 30,000 by
  default. Each round repeats the sweep and adds into the same sums. Fewer
  rounds give a noisier score and can move the pick.

Tune one axis at a time and keep the other two fixed. You choose the order and
whether to repeat this sweep after gain or length changes.

## Read the figures

Run and Analyze both show the title `Readout frequency tuning`. The upper legend
is inside the upper-left corner. The lower legend is inside the lower-left corner.

The upper panel shows r², the squared correlation between the first two reads
of a block after both IQ values are projected onto one axis. All five reads
feed the estimate. The experiment fits the projected covariance of all ten
read pairs to C·λ^(k−1), where k is how many reads apart the two reads are.
Then r = C/V, where V is the mean single-read variance on the same axis. The
lower panel splits the correlation as r = λ·R. λ, labeled QND, is the fraction of the
state difference that survives one read. R, labeled SNR, is the fraction of
single-read variance that comes from the qubit state.

The points are not connected. A cell whose score fails stays blank in both
panels and is never picked. Far from the resonator the reads carry little
qubit signal, so more cells fail there.

Each cell saves a block count and first- and second-moment sums of normalized
IQ, 56 values in all. Run estimates one IQ mean and RMS distance from up to the
first four five-read blocks of the first cell in the first round. It uses that
mean and scale for every cell and round without saving them. The plots have no
error bars: these sums give r², λ and R but not their sampling errors.

Run shows the data only. Analyze and Load smooth log r² over five neighboring
cells and pick the highest smoothed cell. The smoothing only chooses the cell,
and the plot keeps the measured r². A red dashed line marks the picked
frequency in MHz. Its legend gives the frequency and that cell's measured r².

## Next step

Look at the peak and its neighbors before accepting. If the pick sits at an
endpoint, widen the range and sweep again.

The writeback candidate is this Run's readout module with the picked frequency
and the gain and length used in the sweep. It goes to the module that the
point's readout slot named when the Run started. If that slot is missing or
names something other than a pulse readout, there is no candidate. Nothing is
written until you review and confirm the candidate.

The smoothing weights, the simulation results and the known limits are in
[`zcu_lab/v2/readout_tune_power/guide.md`](../readout_tune_power/guide.md).
