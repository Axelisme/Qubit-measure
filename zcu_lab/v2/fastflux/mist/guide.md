**Readers:** operator, agent. Set up and interpret a fast-flux MIST scan.

# Fast-flux MIST

Sweep fast-flux and MIST drive gains to locate where readout contrast starts to change. The observable is mean IQ. It does not identify state populations or transition probabilities.

## Sequence and key settings

Each shot starts with optional **Reset** and **Preparation pulse**. Then **Flux pulse** and **MIST pulse**, which drives the resonator, play in parallel. **Readout** starts after both finish.

- Bind the qubit and resonator. Check that **Readout** is calibrated. **Reset** and **Preparation pulse** start from the qubit's reset and x180 slots when available. If not selected, they are skipped. Use the same preparation pulse in both scans when comparing the same preparation.
- Check the fast-flux wiring, pre-delay, waveform length and allowed gain for **Flux pulse**. Check the carrier, channel and duration of **MIST pulse**. The **Flux pulse gain** and **MIST pulse gain** sweeps override the module gains. Use verified DAC amplitude ranges.
- **Relax delay** starts at five times the captured T1, or 150 µs if T1 is missing.

For opening the form, refreshing sources and saving, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).

## Read the figures

The Live and Analyze gain maps show IQ projected along the direction of greatest variation across the scan (a.u.). The two-dimensional maps have no per-point shot SEM. Analyze can still use a valid gain map from an older file without source cfg.

The **Probe power** plot uses the same IQ and replaces MIST gain with gain². Sweep gains of one sign so positive and negative values do not map to the same power. Set **Photon calibration coefficient** only if you have independently calibrated photon number versus gain². The plot estimates photon number as coefficient × gain².

## Next step

If IQ shifts, repeat the scan over a narrower gain range. To check whether the shift depends on preparation, compare scans with and without **Preparation pulse** while holding the other settings fixed. Do not assign states directly from IQ color. This experiment does not write back calibration.
