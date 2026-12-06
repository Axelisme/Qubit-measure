**Readers:** operator, agent. Set up a readout length sweep and review its writeback.

# Readout length tuning

Length means the whole readout. In **Length**, enter positive **Start** and
**Stop** values in µs for the ADC integration window. Set **Expts** to the
point count. The pulse changes by the same amount,
keeping the source module's pulse-minus-window margin. Trigger offset and
post-delay stay fixed. Gauss and DRAG keep the same sigma. You cannot sweep
the length of an asset-backed arbitrary waveform.

The sweep places points at equal ratios between the endpoints. By default,
the range starts at one quarter and ends at four times the current window,
with 31 points. Use at least 31 points. Set the fixed **Readout gain** and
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
Run shows measured points with error bars. Analyze and Load show the points
without bars and mark the picked window in µs with a red dashed line. Its
legend shows the window and that cell's measured r². Both stages leave failed
cells blank in both panels.

The writeback candidate uses the readout module from this Run, with the
picked window and a pulse length that keeps the Run module's
pulse-minus-window margin. It keeps the gain and frequency held fixed during
the sweep. The destination is the module referenced by the point's readout
slot when the Run started. If the slot is missing or does not reference a
pulse readout, there is no candidate. Review and confirm the candidate to
write it.
