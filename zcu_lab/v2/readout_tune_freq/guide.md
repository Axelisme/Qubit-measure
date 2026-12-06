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

See the shared [round count](../readout_tune_power/guide.md#choose-the-sweep-order-and-round-count),
[plot and pick rules](../readout_tune_power/guide.md#read-the-plots-and-review-the-pick),
and [research limits](../readout_tune_power/guide.md#research-results-and-limits).
Run shows measured points with error bars. Analyze and Load show the points
without bars and mark the picked frequency in MHz with a red dashed line. Its
legend shows the frequency and that cell's measured r². Both stages leave failed
cells blank in both panels.

The writeback candidate uses this Run's readout module with the picked
frequency and the gain and length held fixed during the sweep. The
destination is the module referenced by the point's readout slot when the
Run started. If the slot is missing or does not reference a pulse readout,
there is no candidate. Review and confirm the candidate to write it.
