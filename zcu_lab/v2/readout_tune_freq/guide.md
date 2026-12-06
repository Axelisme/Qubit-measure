**Readers:** operator, agent. Set up a readout frequency sweep and review its writeback.

# Readout frequency tuning

In **Frequency**, enter **Start** and **Stop** in MHz. Neither endpoint has
a default. Set a range that covers both sides of the expected frequency peak.
The sweep spaces 31 or more frequencies linearly before hardware
quantization and moves the generator and ADC frequency together.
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
On the frequency plot, the red dashed line and its legend entry mark the
picked frequency in MHz.
Review the candidate before accepting it. Writeback changes only the
frequency of the point's readout module and only after confirmation.
