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

The readout module must use `const` or `flat_top`. If either the readout
module or the X pulse is missing, the form uses its shared template.

- **Readout gain (log).** Start and Stop are in DAC full-scale units. Both must be nonzero,
  have the same sign, and have magnitude at most 1. With a nonzero current
  readout gain, the defaults are 0.5 and 1.41 times that gain, clipped to
  [−1, 1]. For example, −0.3 gives −0.15 to −0.423. If the gain is zero or
  there is no readout module, the sweep starts at 0.01 and ends at 1.0.
- **Expts.** The default is 31 points. The points
  sit at equal ratios between Start and Stop before hardware quantization.
- **Readout.** The selected module supplies the fixed frequency, ADC window and
  pulse length. Choose or edit the module to change those values. The gain
  field in the module is hidden because the sweep supplies the gain.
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

Use the three single-axis sweeps to set initial gain, length and frequency.
Then run [Readout auto tuning](../auto/guide.md) to tune all three together.
Run [Readout frequency and gain tuning](../freq_gain/guide.md) if auto stops
at a search bound, if you suspect it picked the wrong peak, if this is your
first look at a new sample, or if you have time to map the region.

Look at the peak and its neighbors before accepting. The writeback note marks
a selection at either end of the measured gain range. Extend the indicated end
and run the sweep again. The note does not block writeback.
For negative gains, the upper bound has the larger magnitude. If the points
look flat, repeat the sweep before trusting the pick.

The writeback candidate is this Run's readout module with only the picked gain
replaced. It goes to the module that the
point's readout slot named when the Run started. If that slot is missing or
names something other than a pulse readout, there is no candidate. Nothing is
written until you review and confirm the candidate. The shared Run, Analyze,
Save and writeback steps are in
[`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).

Older files with a 3.x configuration still load and analyze. The Run settings
are not restored, so Analyze shows no Reps × Rounds line or writeback proposal.

## Research results and limits

The model splits the correlation between the first two reads as r = λ·R.
λ measures how much of the state difference survives one read. R measures
how much of the single-read variance comes from the state. The model
assumes only two states, g and e. The X pulse mixes their populations across
blocks, and residual photons from one read must not correlate it with the
next. Set the post-delay to let the photons decay before the next read.

The simulation used sweeps with clear interior peaks. It did not test nearly
flat peaks or peaks at a sweep boundary. It did not test the model or the
selected settings on hardware.
