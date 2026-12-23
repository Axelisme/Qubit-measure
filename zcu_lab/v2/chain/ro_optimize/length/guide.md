**Readers:** operator, agent. Sweep the readout length, read the repeatability score and review the proposed window.

# Readout length tuning

This experiment sweeps the length of the whole readout and picks the length at which
the first two reads of a block agree best. Gain and frequency stay fixed.

## Sequence and key settings

One block plays the X pulse, then five reads, all with the same
length. Each read ends with the readout module's post-delay, and the
next block starts when the fifth read's post-delay ends. The X pulse does not
need to be an exact π pulse. Set the readout module's post-delay long
enough for residual photons to decay, because the score assumes that photons
left by one read do not correlate the next read.

A new length changes the timing of the whole block. Run builds one program per
length and reuses it on each sweep. Each round visits every length in order, so
slow drift is spread across the sweep.

The readout module must use `const` or `flat_top`. If either the readout
module or the X pulse is missing, the form uses its shared template.

- **Readout length (log).** Start and Stop are positive values in µs for the ADC window.
  The sweep replaces the module's ADC window. The module's original window
  only sets how much longer the pulse is than the window. Trigger offset and post-delay stay fixed, too.
  With `flat_top`, only the plateau length changes, not the ramps. Set
  **Readout length (log) › Start** so the RF pulse is longer than its ramps.
- **Expts.** The default is 31 points, spaced at equal ratios between Start
  and Stop. The default range is ¼ to 4 times the saved readout window, or
  0.5 to 5.0 µs if there is no readout module.
- **Readout.** The selected module supplies the fixed gain and frequency.
  Choose or edit the module to change them. The experiment cannot run if
  the module's gain is zero. The shared template uses gain 0.1.
- **Reps and Rounds.** Every cell gets Reps × Rounds blocks, 30,000 by
  default. One round is a full sweep of all lengths. The live plot updates after
  each full sweep. If you stop mid-sweep, the plot and saved result keep only
  complete sweeps. Stopping before the first sweep ends leaves no data. Fewer
  rounds give a noisier score and can move the pick.

Tune one axis at a time and keep the other two fixed. You choose the order and
whether to repeat a sweep after another axis changes.

## Read the figures

Run and Analyze both show the title `Readout length tuning`. The upper legend
is inside the upper-left corner. The lower legend is inside the lower-left corner.

The upper panel shows r², the squared correlation between the first two reads
of a block after both IQ values are projected onto one axis. All five reads
feed the estimate. The experiment fits the projected covariance of all ten
read pairs to C·λ^(k−1), where k is how many reads apart the two reads are.
Then r = C/V, where V is the mean single-read variance on the same axis. The
lower panel splits the correlation as r = λ·R. λ, labeled QND, is the fraction of the
state difference that survives one read. R, labeled SNR, is the fraction of
single-read variance that comes from the qubit state. A long window usually
raises R and lowers λ, so r² peaks in between.

The points are not connected. A cell whose score fails stays blank in both
panels and is never picked.

Each cell saves a block count and first- and second-moment sums of normalized
IQ, 56 values in all. Run estimates one IQ mean and RMS distance from up to the
first four five-read blocks of the first cell in the first round. It uses that
mean and scale for every cell and round without saving them. The plots have no
error bars: these sums give r², λ and R but not their sampling errors.

Run shows the data only. Analyze and Load smooth log r² over five neighboring
cells and pick the highest smoothed cell. The smoothing only chooses the cell,
and the plot keeps the measured r². A red dashed line marks the picked window
in µs. Its legend gives the window and that cell's measured r².

## Next step

Use the three single-axis sweeps to set initial gain, length and frequency.
Then run [Readout auto tuning](../auto/guide.md) to tune all three together.
Run [Readout frequency and gain tuning](../freq_gain/guide.md) if auto stops
at a search bound, if you suspect it picked the wrong peak, if this is your
first look at a new sample, or if you have time to map the region.

Look at the peak and its neighbors before accepting. The writeback note marks
a selection at either end of the measured window length range. Extend the indicated end
and run the sweep again. The note does not block writeback.

The writeback candidate is this Run's readout module with the picked window
and a pulse length that keeps the module's pulse-minus-window margin. All other
fields stay unchanged. The candidate goes to the module
that the point's readout slot named when the Run started. If that slot is
missing or names something other than a pulse readout, there is no candidate.
Nothing is written until you review and confirm the candidate.

Older files with a 3.x configuration still load and analyze. The Run settings
are not restored, so Analyze shows no Reps × Rounds line or writeback proposal.

## Research results and limits

The first two reads have correlation r = λ·R in a two-state model. The X pulse
mixes the g and e populations across blocks, and photons left by one read must
not correlate it with the next. Simulation did not test nearly flat peaks or
peaks at a sweep boundary. The model and selected settings were not tested on
hardware.

See the [smoothing rule](../power/guide.md#read-the-figures)
and the [model assumptions and limits](../power/guide.md#research-results-and-limits)
in the power guide.
