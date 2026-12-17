**Readers:** operator, agent. Set the wait sweep and read T1 and the thermal populations from the readout chain.

# Readout-chain T1

This experiment estimates the relaxation time T1 and the thermal populations
of g, e and, when present, f. It uses how long the state seen by repeated
readouts persists over a wait. It needs one single-tone readout. It needs no
π pulse, no qubit frequency and no IQ classifier. Open it from **New Tab → chain → t1**.

## Sequence and key settings

One cycle repeats `wait τ → read → read` eight times. All 16 reads use the
same readout settings. After each read the sequence waits only the readout's
post_delay before the next read or wait. A wait and the read pair after it
form one block. Each wait point runs Reps cycles back to back in each round.
The points run in sweep order, and the
qubit is not reset between them. Each round repeats the whole sweep and adds
into the same sums.

Set the readout post_delay to at least 10/κ (1.6 µs divided by κ/2π in MHz).
A shorter gap leaves cavity field from one read in the next, which can bias T1
and report an f state that does not exist.

At the end of each cycle the framework also waits for the last ADC window to
close. The window closes trig_offset + ro_length − the readout pulse length
after the pulse ends. When post_delay is at least that long, the window has
already closed, the next cycle starts right after post_delay, and every gap
between read pairs is the same. With a shorter post_delay, the gap after every
eighth read pair is longer by the difference; the fit assumes equal gaps and
does not model it.

Run saves 49 moment sums of normalized IQ per wait point, plus the number of
blocks and the number of adjacent block pairs. Before summing, Run subtracts
the mean IQ of the first 16 reads and divides by their RMS distance from that
mean. The same mean and scale apply at every wait and in every round. The sums
include products up to fourth order, within and between read pairs. Run saves
neither individual reads nor the reference mean and scale. It needs no external
IQ calibration.

The defaults are Reps 1000 and Rounds 10. Start the wait at 0 and set Stop to
about 1.5 times the expected T1. Analyze needs at least two positive waits; the
waits need not be evenly spaced. If the plot shows little decay, extend the
range and run again before trusting the fit.

## Read the figures

Run shows one panel, the read-pair correlation `r(τ)`. Analyze shows the same
panel on top and two population panels below it.

**Upper panel.** Each blue dot is `r(τ)`, the correlation between the average
of the read pair before a wait and the average of the read pair after it, along
one IQ axis. The axis is the strongest direction of the covariance between the
two reads of a pair, pooled over all waits and weighted by block counts. `r(τ)`
is a correlation, not an excited-state population. During Run the dots have no
error bars, because their sampling error needs the fitted model.

`r(τ)` itself is not a sum of pure exponentials when the reads change the
qubit state, because each wait starts from the state that the previous reads
left, and those reads followed a wait of the same τ. Analyze therefore redraws
the plot from a relaxed start, in which a thermal qubit is read as a pair and
then waits.
Each dot is the measured `r(τ)` times the fitted model's ratio of the
relaxed-start correlation to its own `r(τ)` at that wait. The orange line
`Model fit` is the relaxed-start model, a sum of pure exponentials, one for
each decay mode. Compare the line with the dots to check that the fit follows
the measured decay. The error bars come from the fitted model's moment
covariance and the saved counts, by the delta method, scaled by the same ratio
as the dots. They treat the fitted model and the IQ axis as fixed. If that
covariance cannot be computed, Analyze keeps the fit and draws the dots
without bars. A single dot can also sit off the line because the qubit happened
to spend more or less time in e at that wait. The lower panels do not show
this, because they start from a known state.

**Lower panels.** `Starting in g` and `Starting in e` show where the qubit is
after the wait if it was in g or in e just before it. Blue is g, red is e, and
green is f when the fit has three states. Each dot comes from that wait alone,
without assuming any decay curve. The lines are the fitted relaxation. They
start at 0 or 1 and level off at the thermal populations. The curve is fitted
to these probabilities, so compare the dots with the lines to see whether one
set of constant rates describes the decay. There is no panel for a start in f,
because few reads start there and the dots scatter too much to read.

The error bars of the lower panels are one standard error of that wait's own
sampling noise, with the readout held at its fitted value. They leave out the
readout uncertainty that all waits share; the errors in the box include it. The
dots are estimates, so they can fall slightly below 0 or above 1. The axis
follows the dots and the lines, so a long error bar can be cut off at the edge
of the panel.

### The model and the fit

Analyze uses the saved moment sums of normalized IQ, including after Load. The
model is a Markov chain over g, e and, if needed, f.

- During a wait the qubit relaxes toward its thermal populations. The rates
  satisfy detailed balance with those populations. Every pair of states can
  exchange population, including g and f.
- A read gives the IQ centers of the states that the qubit visits during the
  readout window, averaged over the time spent in each, plus noise. The noise
  is independent from read to read, the same for every state and symmetric
  under IQ rotation.
- A read can change the state during the window or right after it. These
  readout transitions do not follow detailed balance.
- The model follows the actual order of the sequence. Each wait point starts
  from the state that the previous point left.

The fit has two stages. Stage one finds the readout and, separately for every
wait, the probability of each transition across that wait. It does not use the
wait times. Stage two fits the relaxation curve to these probabilities,
weighted by their errors and the correlations between them. It gives the
lifetimes and the thermal populations.

Stage one starts with two states. When its residual exceeds the detection line,
Analyze repeats it with three states. The detection line is a chi-square
approximation with a nominal false-positive rate of 10⁻³. This rate is not
guaranteed with few rounds. The fit does not assume an order of the
populations. It names the states g, e and f by decreasing thermal population
after the fit.

### The result box

T1 is defined for a thermal qubit that has just been read as a pair. Take the
excess chance that the qubit is in the same state after a wait as before it,
summed over the states. Over the wait this correlation decays as a sum of
exponentials, one for each decay mode. The mode with the larger amplitude is
T1. A three-state fit has a second mode, T1b. The box shows T1b on its own
line, with its share of the amplitude, when that share is at least 5%. The
upper panel then adds a dashed line for the longer of the two decays alone,
unless it would lie on top of the fitted line.
When f holds much population, T1 can be the decay that involves f. When the
share is close to 50%, the names T1 and T1b can swap from run to run.

The thermal populations are the populations that the qubit relaxes to during
a wait, shown in percent of the total. They are fit parameters, not the
populations after a read.

The result box shows a rounded value ± one standard error. A small error can
round to zero in the box; writeback and the recipe keep full precision. The
error comes from the stage-two fit and includes the uncertainty of the readout. It is meaningful
when the model describes the data and the result changes little across the
error. An error as large as the value means that the sweep does not determine
that result.

`Status` gives the model: `Two-state fit (f not detected)` or
`Three-state fit (f detected)`. `; not converged` means that a fit stopped
before it converged; treat the results as provisional. If a fit fails
numerically, Analyze fails and gives the reason.

`J/dof` compares the stage-two curve with the transition probabilities. It is
the average squared distance between them in standard errors. A value near 1
means that they agree within noise. At 4 they are about two standard errors
apart on average: the curve does not describe the decay, and T1 and its error
do not either. Look at the lower panels for the waits where they differ.

`f visibility V` appears for three states. It is the distance from the f center
to the segment between the g and e centers, divided by the single-shot noise
width per IQ axis. With a small V a read of f looks like a mixture of g and e,
so the e and f populations and T1b rest on little information.

## Next step

The experiment does not report temperature. For a two-state result, take the
g to e transition frequency `f_ge` in Hz from a separate measurement. Put p_e
plus and minus its error into T = h f_ge / [k_B ln(p_g/p_e)] with
p_g = 1 − p_e; the results are the two ends of the temperature range. For a
three-state result this does not hold, because p_g/p_e also depends on p_f.

Review the candidates before applying them. They are `$qubit.t1` in µs,
`$qubit.ext.thermal_e_population` as a fraction, and for a three-state result
`$qubit.ext.thermal_f_population` as a fraction. Each carries the value and its
standard error, and its description repeats the status. A captured bias also
gives a T1 sample record. T1 and its sample record start unchecked when the
error of T1 is larger than T1. The `readout_chain_t1` MCP recipe runs the same
experiment and returns the same results and statuses. The reported IQ centers
are relative to the run's reference mean. The centers and the per-axis noise
width use the run's reference RMS distance as their unit. Do not compare these
values across runs. The shared GUI steps are in
[`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).

## Known limits

- The fit is not guaranteed to resolve f when V is below 0.84. An f state that
  stays undetected, for example one whose center lies on the line between g and
  e, makes T1 read short and its error too small, without any sign in the box.
- With f detected, p_f tends to read high and p_e low. The data fix their sum
  better than the split between them, and the errors of the split are too
  small.
- If the first positive wait is much longer than T1, the decay is over before
  it is sampled. The fit can then report a T1 that comes from noise, with a
  small error. Check that the lower panels show points on the decaying part.
- Names follow the populations. If e holds more population than g, the fit
  calls it g.
- The fit searches readout transitions during the window up to 5 per window
  length, flips after the window up to 0.45 between each pair of states, noise
  widths from 0.1 to 3 times that of the longest wait, IQ centers within 10
  standard deviations of the mean IQ of the longest wait, and relaxation
  rates Γ_st + Γ_ts up to 10 /µs for each pair of states. A true value outside
  these ranges cannot be fitted.
- Decays during the first part of each read, before the g and e cavity
  responses separate (about 2/κ), look like the qubit was already in g. The
  thermal e population then reads low by about
  p_e·Γ_read·(2/κ)/(1 + (2χ/κ)²), where Γ_read is the e→g rate during the
  read. T1 is not affected.
- The model assumes a constant transition rate and an instantaneous cavity
  response during each read. When a read drives more than about 15% of e shots
  to g and 2/κ exceeds a tenth of the readout length, the fit can move to three
  states and report an f state that does not exist.
