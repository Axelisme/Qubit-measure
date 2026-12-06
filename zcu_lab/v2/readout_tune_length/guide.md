**Readers:** operator, agent. Set up a readout length sweep and review its writeback.

# Readout length tuning

Length means the whole readout. Enter **Length start** and **Length stop** in
µs for the ADC integration window. The pulse changes by the same amount,
keeping the source module's pulse-minus-window margin. Trigger offset and
post-delay stay fixed. Gauss and DRAG keep the same sigma. You cannot sweep
the length of an asset-backed arbitrary waveform.

The log-spaced range starts at one quarter and ends at four times the current
window by default. Use 31 points or more. Set the fixed **Readout gain** and
**Readout frequency**, or keep their initial values from the current point.
Choose the order of this sweep and the other two; the experiment does not
change the fixed settings.

Length uses a software sweep because resizing the read changes the timing of
the whole block. Run builds one program per cell and collects its rounds
before moving to the next length. Each block plays X followed by five
consecutive reads, without an extra recovery wait. The X pulse need not
be calibrated. Set the readout module's post-delay long enough for residual
photons to decay to a negligible level. Tuning assumes they do not correlate
consecutive reads.

See the shared [round count](../readout_tune_power/guide.md#choose-the-sweep-order-and-round-count),
[plot and pick rules](../readout_tune_power/guide.md#read-the-plots-and-review-the-pick),
and [research limits](../readout_tune_power/guide.md#research-results-and-limits).
On the length plot, the red dashed line and its legend entry mark the picked
window in µs.

Review the writeback candidate before accepting it. The candidate starts from
the point's own readout module as captured at Run time, even if you selected a
different module for the sweep. It changes only the integration window and
pulse length. It keeps that module's original pulse-minus-window margin and
all its other settings. If the module references a library waveform, the
candidate puts an adjusted copy inline and leaves the library waveform
unchanged. If the point's readout uses an asset-backed arbitrary waveform,
the experiment proposes no length candidate. A sweep with a resizable module
can still run and complete analysis.
