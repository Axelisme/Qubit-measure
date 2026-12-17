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

The readout module must use `const` or `flat_top`. If either the readout
module or the X pulse is missing, the form uses its shared template.

- **Readout frequency.** Start and Stop default to the saved readout frequency ± κ
  in MHz. Without a readout module they center on the resonator frequency.
  If κ is missing, both endpoints stay blank. Cover both sides of the expected
  peak. The points are evenly spaced before hardware quantization. The
  generator and ADC move to each frequency together.
- **Expts.** The default is 31 points.
- **Readout.** The selected module supplies the fixed gain, ADC window and pulse
  length. Choose or edit the module to change them. The module frequency is hidden
  because the sweep supplies it. The experiment cannot run if the module's gain
  is zero. The shared template uses gain 0.1.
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

Use the three single-axis sweeps to set initial gain, length and frequency.
Then run [Readout auto tuning](../auto/guide.md) to tune all three together.
Run [Readout frequency and gain tuning](../freq_gain/guide.md) if auto stops
at a search bound, if you suspect it picked the wrong peak, if this is your
first look at a new sample, or if you have time to map the region.

Look at the peak and its neighbors before accepting. The writeback note marks
a selection at either end of the measured frequency range. Extend the indicated end
and run the sweep again. The note does not block writeback.

The writeback candidate is this Run's readout module with only the picked
frequency replaced. It goes to the module that the
point's readout slot named when the Run started. If that slot is missing or
names something other than a pulse readout, there is no candidate. Nothing is
written until you review and confirm the candidate.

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
