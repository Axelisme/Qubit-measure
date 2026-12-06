**Readers:** operator, agent. Set up a readout frequency sweep and review its writeback.

# Readout frequency tuning

In **Frequency**, enter **Start** and **Stop** in MHz and set **Expts** to the
point count, at least 31. Neither endpoint has a default. Set a range that
covers both sides of the expected frequency peak. The sweep spaces the
frequencies linearly before hardware quantization and moves the generator
and ADC frequency together.
Set the fixed **Readout gain** and **Readout length**, or keep the initial
values from the current point. Length sets the ADC window and changes the
pulse duration by the same amount, preserving the source module's margin,
trigger offset and post-delay. Choose when to sweep frequency relative to
gain and length, and whether to repeat it after changing either one.

Each block plays X followed by five consecutive reads, without an extra
recovery wait. The X pulse need not be calibrated. Set the readout module's
post-delay long enough for residual photons to decay to a negligible level.
Tuning assumes they do not correlate consecutive reads.

The upper panel shows r², the squared correlation of the first two reads in
each block after both IQ values are projected onto the same axis. The lower
panel shows λ, the fraction of the state difference kept per read (QND), and
R, the fraction of single-read variance due to the qubit state (SNR); the
adjacent-read correlation is r = λ·R. The experiment smooths log r² over five
neighboring cells only to pick a cell, and picks the cell with the highest
smoothed score. A failed cell cannot win. Inspect the peak and its neighbors
before accepting the pick; if it sits at an endpoint, widen the range first.

See the shared [round count](../readout_tune_power/guide.md#choose-the-sweep-order-and-round-count),
[smoothing and pick details](../readout_tune_power/guide.md#read-the-plots-and-review-the-pick),
and [research limits](../readout_tune_power/guide.md#research-results-and-limits).
Run, Analyze, and Load show measured points without error bars. Analyze and
Load add a red dashed line at the picked frequency in MHz. Its
legend shows the frequency and that cell's measured r². Both panels leave failed cells blank.

The writeback candidate uses this Run's readout module with the picked
frequency and the gain and length held fixed during the sweep. The
destination is the module referenced by the point's readout slot when the
Run started. If the slot is missing or does not reference a pulse readout,
there is no candidate. Review and confirm the candidate to write it.
