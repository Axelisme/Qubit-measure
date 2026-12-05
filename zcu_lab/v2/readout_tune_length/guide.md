**Readers:** operator, agent. Set up a readout length sweep and review its writeback.

# Readout length tuning

Set a **Length start** and **Length stop** in µs for the ADC integration window.
The readout pulse changes by the same amount, keeping the source module's
pulse-minus-window difference. Trigger offset, post-delay and pulse shape
parameters stay fixed. An asset-backed arbitrary waveform cannot be resized.

The log-spaced range starts at one quarter and ends at four times the current
window by default. Use at least 31 points. Set the fixed **Readout gain** and
**Readout frequency**; the form starts with the current module's values.
Run compiles one program per length and collects all its rounds before
advancing. Each block plays X followed by five consecutive reads, without an
extra recovery wait. Set the module's post-delay long enough to remove residual
photon correlations before running.

See [Power tuning](../readout_tune_power/guide.md#read-the-plots-and-review-the-gain)
for the shared score, plots, and flat-peak limitation. Here the horizontal axis
and proposed value are the window length in µs. Writeback changes the window
and pulse length in the captured readout module after confirmation. It writes
the waveform inline from the Run configuration, without changing any shared
waveform entry.
