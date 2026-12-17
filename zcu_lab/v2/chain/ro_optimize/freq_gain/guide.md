**Readers:** operator, agent. Map how consecutive-read repeatability changes
with readout frequency and gain at a fixed readout length.

# Readout frequency and gain tuning

Use the three single-axis sweeps to set initial [gain](../power/guide.md),
[length](../length/guide.md) and [frequency](../freq/guide.md).
Then run [Readout auto tuning](../auto/guide.md) to tune all three together.
Run this two-axis sweep if auto stops at a search bound, if you suspect it
picked the wrong peak, if this is your first look at a new sample, or if you
have time to map the region.

## Sequence and key settings

Each block plays the X pulse and then reads the qubit five times. All five
reads use the same frequency and gain. The next block starts after the fifth
read's post-delay, with no added wait. Set the post-delay long enough for
residual photons to decay. The repeatability estimate assumes photons left by
one read do not correlate it with the next.

- **X pulse.** Select the pulse that mixes the qubit populations between blocks.
  It does not need to be an exact π pulse.
- **Readout.** Use a `const` or `flat_top` module. Its pulse length, ADC window
  and delays stay fixed. Its frequency and gain fields are hidden because the
  sweeps supply both values.
- **Readout frequency.** By default, scan 31 evenly spaced points within ±κ of
  the module's frequency, in MHz. Without a readout module, center on the
  resonator frequency. Without κ, enter both endpoints. The generator and ADC
  move together.
- **Readout gain.** By default, scan 31 geometrically spaced points between
  0.5 and 1.41 times the module's gain, clipped to the allowed range. If the
  gain is zero or the module is missing, the form suggests 0.01–1.0 a.u.
  Use nonzero endpoints of the same sign, each with magnitude at most 1.
  If an endpoint rounds to zero, increase its magnitude.
- **Reps and Rounds.** The defaults are 1,000 five-read blocks per cell per
  round. A round sweeps the full grid once. The default is 10 rounds instead
  of 30 for the single-axis sweeps because each round covers both axes. You can
  stop early. The run keeps only completed rounds.

## Read the figures

All three maps put frequency on the horizontal axis and gain magnitude on a
logarithmic vertical axis. Tick labels show signed gain, so larger magnitudes
still sit higher when gain is negative. Gray cells have no valid score.

- **Left, consecutive-read r².** Use this map to compare repeatability across
  the grid. Its color scale runs from zero to the highest measured r².
  The score is the squared correlation between the first two reads of a block.
  To estimate it, the experiment [fits the covariances](../power/guide.md#read-the-figures)
  of all ten pairs from the five reads.
- **Top right, λ (QND).** Read this map to see how much of the qubit state
  difference survives a read. Its scale is fixed at 0 to 1.
- **Bottom right, R (SNR).** The fit gives the ratio $R = r/\lambda$ without
  clipping it. Noise or departures from the two-state model can push that
  estimate above 1. The color scale stops at 1, and the color bar shows a
  triangle if any cell exceeds 1. When you see the triangle, compare the
  saturated cells by r² rather than treating their R as a physical fraction.

In the two-state model the correlation between the first two reads is
$r = \lambda \cdot R$. Above a photon-number threshold, measurement-induced
transitions increase sharply and λ drops. Farther from resonance, it takes
more gain to reach the same photon number, so the drop traces a V. At photon
numbers where transitions are especially strong, narrow dark bands follow
that V. Beyond a band, r² can partly recover.

Run updates the maps after each complete round and shows no pick. Analyze
smooths over five gain cells at each frequency, so it does not average across
frequency where the drop can shift between columns. It selects the highest
smoothed score and marks it with a red star on each map. The `Pick` legend on
the left reports the coordinates and the measured, unsmoothed r². The saved
sums do not give sampling errors. If no cells have valid scores, there is no
pick and no writeback proposal.

## Next step

Check the pick and its neighbors before accepting. If the writeback note
marks a frequency or gain bound, extend the indicated side where safe and run
again. For negative gain, the upper gain bound has the larger magnitude.

Writeback changes only frequency and gain in the pulse readout module named
by the point's readout slot at Run time. Nothing changes until you confirm.
Without a saved readout module, treat the first sweep as a rough search. If
there is no captured pulse readout slot, there is no proposal. Save the rough
frequency and gain in a readout module, assign it to the slot and run again
with the range seeded from that module.

This experiment has not been run on hardware. It does not tune the readout
length. For shared Run, Analyze, Save and writeback steps, see
[`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
