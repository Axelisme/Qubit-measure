**Readers:** operator, agent. Set up a readout frequency sweep and review its writeback.

# Readout frequency tuning

Enter **Frequency start** and **Frequency stop** in MHz. Neither endpoint has
a default. The sweep spaces at least 31 frequencies linearly before hardware
quantization, and changes the generator and ADC frequency together.
**Readout gain** and **Readout length** start with the current module's values.
Length sets the fixed ADC window. The pulse changes by the same amount if that
window differs from the original.

Each block plays X followed by five consecutive reads, without an extra
recovery wait. Set the module's post-delay long enough to remove residual
photon correlations before running.

See [Power tuning](../readout_tune_power/guide.md#read-the-plots-and-review-the-gain)
for the shared score, plots, and flat-peak limitation. Here the horizontal axis
and proposed value are the readout frequency in MHz. Writeback changes only
the frequency of the captured readout module and only after confirmation.
