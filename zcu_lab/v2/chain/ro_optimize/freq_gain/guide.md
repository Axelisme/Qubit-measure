**Readers:** operator, agent. Set up a frequency and gain sweep at a fixed readout length.

# Readout frequency and gain tuning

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
  round and 10 rounds. A round sweeps the full grid once. Stopping discards any
  unfinished round and keeps the sums from completed rounds.
