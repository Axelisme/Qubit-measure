**Readers:** operator, agent. Set the wait sweep and read T1 and the thermal populations from the readout chain.

# Readout-chain T1

This experiment estimates the relaxation time T1 and the thermal populations
of g, e and, when present, f. It uses how long the state seen by repeated
readouts persists over a wait. It needs one single-tone readout. It needs no
π pulse, no qubit frequency and no IQ classifier.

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
about 1.5 times the expected T1. Analyze needs at least three positive, evenly
spaced waits. If the plot shows little decay, extend the range and run again
before trusting the fit.

## Read the figures

Each blue dot is `r(τ)`, the read-pair correlation. It is the correlation
between the average of the read pair before a wait and the average of the read
pair after it, along one IQ axis. The axis is the strongest direction of the
covariance between the two reads of a pair, pooled over all waits and weighted
by block counts. `r(τ)` is a correlation, not an excited-state population.
During Run the dots have no error bars, because their sampling error needs the
fitted model.

Analyze uses the saved moment sums of normalized IQ rather than fitting the
plotted dots, including after Load. The model is a Markov chain over g, e and,
if needed, f.

- During a wait the qubit relaxes toward its thermal populations. The rates
  satisfy detailed balance with those populations. Every pair of states can
  exchange population, including g and f.
- A read gives the IQ centers of the states that the qubit visits during the
  readout window, averaged over the time spent in each, plus noise. The noise
  is independent from read to read, the same for every state and symmetric
  under IQ rotation.
- A read can change the state during the window or right after it. These
  readout transitions do not follow detailed balance.
- The model follows the actual order of the sequence. Each round starts from
  the thermal populations, and each wait point starts from the state that the
  previous point left.

The fit first uses two states. If it does not converge and the sweep includes
a zero wait, Analyze fits only the positive waits. If that fit converges,
Analyze uses its parameters to start one full-sweep retry. Analyze uses the
retry only if both full-sweep steps converge. When the selected full-sweep `J`
exceeds the detection line, the fit adds f. The detection line is a chi-square
approximation with a nominal false-positive rate of 10⁻³. This rate is not
guaranteed with few rounds or when the chain mixes poorly at positive waits.
In the two-state fit, the zero-wait weight accounts for the finite length of
each round. The other fit weights use the long-run model. The fit does not
assume an order of the populations. It names the states g, e and f by
decreasing thermal population after the fit.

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
without bars.

T1 is defined for a thermal qubit that has just been read as a pair. Take the
excess chance that the qubit is in the same state after a wait as before it,
summed over the states. Over the wait this correlation decays as a sum of
exponentials, one for each decay mode. The mode with the larger amplitude is
T1. A three-state fit has a second mode, T1b. The box shows T1b on its own
line, with its share of the amplitude, when that share is at least 5%. The
plot then adds a dashed line for the longer of the two decays alone. This rule
needs no π pulse. When f holds much population, T1 can be the decay that
involves f.

The thermal populations are the populations that the qubit relaxes to during
a wait, shown in percent of the total. They are fit parameters, not the
populations after a read.

Each result in the box carries a 68% interval, written as value (+b/−a). To
find it, Analyze holds that one result at a trial value, refits every other
parameter with the same weights, and records how much `J` rises. The interval
holds the trial values for which `J` rises by less than 1. This is the
Δχ² = 1 rule, so the two sides can differ in length. If a three-state interval
search finds a lower `J` by more than 0.001, Analyze starts a new fit there
with the same weights and recalculates the intervals.

- When the interval reaches zero before `J` has risen by 1, the box shows a
  one-sided 95% upper limit instead: the value at which `J` has risen by 2.71.
- When the interval does not close on the high side, the box shows a one-sided
  95% lower limit. The search stops at ten times the longest wait for times
  and at 1 for populations.
- When neither side closes, or the search fails numerically, the box writes
  "not determined".

The 68% holds when the model describes the data and `J` rises like a parabola
across the interval. When the f center sits close to the line through the g
and e centers, the data barely separate the f readout transitions from the f
population and the f center. The interval then follows the actual rise of `J`,
including the limit that rates cannot go below zero, but its coverage can
differ from 68%.

`J` is the weighted residual over 48 of the sums at every wait. The sum of
squared differences within read pairs (statistic 45) sets the noise width.
`J/dof` near 1 means the model matches the data within noise. The status reads
as follows.

- `Two-state fit (f not detected)`: the two-state `J` stays below the
  detection line.
- `Three-state fit (f detected)`: the two-state `J` exceeds the line, and the
  box shows the three-state result.
- `Two-state fit (f detected; three-state fit failed)`: the two-state `J`
  exceeds the line, but the three-state fit failed numerically or ran out of
  time. The box shows the two-state result.
- `; J above the detection line (model may be insufficient)`: the final model
  still exceeds the line. The data hold something that the model does not
  describe, and the results may be biased.
- `; not converged`: the first fit step or the final refinement stopped
  before it converged. If Analyze refitted from a lower `J`, this uses the
  last reported refinement. Treat the results as provisional.
- `; two-state fit not converged before escalation`: the two-state fit
  whose `J` triggered the three-state fit did not converge, so the decision
  to fit three states rests on an unconverged `J`. Without `; not converged`,
  the three-state fit shown did converge.

The line `e/f populations not separable; labels uncertain` appears when the
lower limit of p_e − p_f reaches or crosses zero, or the search for that limit
fails. Swapping e and f leaves every IQ moment unchanged, so the fit tells
them apart only by population. When the populations are not separable, the
names e and f may be swapped.

## Next step

The experiment does not report temperature. For a two-state result, take the
g to e transition frequency `f_ge` in Hz from a separate measurement. Put the
two ends of the p_e interval into T = h f_ge / [k_B ln(p_g/p_e)] with
p_g = 1 − p_e; the results are the two ends of the temperature interval. For a
three-state result this does not hold, because p_g/p_e also depends on p_f.

Review the candidates before applying them. They are `$qubit.t1` in µs,
`$qubit.ext.thermal_e_population` as a fraction, and for a three-state result
`$qubit.ext.thermal_f_population` as a fraction. A candidate carries the value
and, as its standard error, half the width of the 68% interval. When a
quantity has only a one-sided upper limit, its candidate carries the point
estimate with no standard error and starts unchecked; its description gives
the upper limit. A result with only a lower limit, or not determined, has
no candidate. When the e/f warning holds, the population candidates repeat it
in their description. A captured bias also gives a T1 sample record. When T1
has only an upper limit, the record keeps the point estimate in `t1_us` and
the limit in `t1_upper95_us`; filter on `t1_upper95_us` to drop such points. The
`readout_chain_t1` MCP recipe runs the same experiment and returns the same
results and statuses. The reported IQ centers are relative to the run's
reference mean. The centers and the per-axis noise width use the run's reference
RMS distance as their unit. Do not compare these values across runs. The shared
GUI steps are in [`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md).

## Known limits

- The fit is not guaranteed to resolve f when the f visibility is below 0.84.
  The visibility is the distance from the f center to the segment between the
  g and e centers, divided by the single-shot noise width per IQ axis.
- When the f center sits close to the line through the g and e centers, the
  68% intervals can cover the truth more or less often than 68%.
- The fit searches readout transitions during the window up to 5 per window
  length, flips after the window up to 0.45 between each pair of states, noise
  widths from 0.1 to 3 times that of the last wait point, IQ centers within 10
  standard deviations of the mean IQ of the last wait point, and relaxation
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
