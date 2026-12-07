**Readers:** operator, agent. Set up and interpret transient spectroscopy.

# Fast-flux transient spectroscopy

Characterize the fast-flux transient by measuring the qubit resonance frequency at times before, during and after a flux pulse.

## Sequence and key settings

Each shot starts with optional **Reset**. Then three branches start together: **Flux pulse**; a wait followed by the frequency-swept qubit probe; and **Readout t**. Readout starts after the last branch finishes. **Readout t** only sets the minimum wait.

- Calibrate readout and qubit spectroscopy first. Check the qubit, resonator, probe power and wiring. The **Flux pulse** channel starts from `$qubit.wiring.lo_flux_ch`; if that value is missing, the field remains Invalid. Use a verified channel and gain. Use pre-delay and waveform length to set the leading and trailing edges.
- **Length** is the wait before the probe, in µs. Cover the pre-pulse baseline, the pulse and the tail. A long probe averages the response near an edge.
- **Frequency** is in absolute MHz and starts at the qubit frequency ± 1.5 times the qubit linewidth. Enter the bounds manually if calibration is missing. Keep the resonance inside the frequency window throughout the transient. Check **Readout** integration timing and **Relax delay** after each shot.

For opening the form, refreshing sources and saving, see [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).

## Read the figures

Live shows a time–frequency heatmap of projected mean IQ, not population. It has no per-point shot SEM. The Analyze time axis shows the probe center, **Length** plus half the probe duration. The black dots are the center frequencies of the Lorentzian fits for each row. Each gray band is one probe duration wide and centered on a programmed flux edge.

The green **Ideal** rectangle uses the programmed edges and levels estimated from the data. It is a reference, not a measured ideal waveform. If only 1–9 time points fit successfully, Analyze keeps the heatmap, black dots and gray bands, omits **Ideal**, and marks the number of successful fits. It takes at least 10 successful points to estimate the reference baseline. That count does not guarantee the scan covers stable regions before and after the pulse.

Analyze skips rows containing NaN. If no row is fit-ready, or if any fit raises an error, Analyze produces no new figure. You can still inspect the acquired data and the Live plot. Analyze cannot recover pulse timing without the source cfg from this Run or Load.

## Next step

Check whether the frequency window clips the resonance and whether you need a shorter probe or longer time window. This analysis does not estimate a compensation filter or write back calibration.
