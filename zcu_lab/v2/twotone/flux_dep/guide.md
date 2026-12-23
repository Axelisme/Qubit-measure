**Readers:** operator, agent. Map a qubit transition versus DC bias and decide whether the map supports flux calibration. A transition changes the mean resonator IQ; the resulting ridge is spectral contrast, not excited-state population.

## Sequence and key settings

At each DC bias, Run steps the qubit probe RF frequency. One shot uses optional **Reset** → probe → resonator readout → **Relax delay**.

- Bind the qubit to its resonator and use calibrated readout. Match **Flux Device** and **Flux unit** to the connected DC source; no unit conversion occurs. **DC bias** starts at the predicted half- and integer-flux positions plus 10% padding at each end, using the prior calibration and other bias values captured with the form. Fill blank endpoints if no prior calibration is available.
- **Probe RF frequency** endpoints start blank. Fill them in MHz around the expected line. Set **Probe Pulse › Gain** low enough to resolve nearby transitions without excessive broadening.
- For an inline pulse, **Gen ch** is the transmit generator (qubit for Probe Pulse, resonator for Readout); **RO ch** is the receiving ADC. **Waveform** sets the RF envelope (const is flat), **Length** its playback duration, **Gain** the DAC full-scale fraction, **Phase** the carrier phase. Readout **Frequency** is the RF target for transmit and demodulation, not the IF or probe sweep.
- **NQZ** selects the Nyquist zone; match it to the calibrated generator band. **Mixer freq** is the digital mixer setting, not the RF target or IF. Leave it blank only if that generator needs no mixer setting; blank does not disable an external LO.
- **Pre-delay** and readout **Trig offset** both start at the pulse segment start. They set RF playback and ADC opening respectively. **RO length** is integration duration. On both Probe Pulse and Readout, **Post-delay** is a wait after RF playback before advancing the sequence; it does not extend the ADC window. Terminal readout and flux picks use averaged IQ, not **Classifier** assignments.
- **Reps** is per RF point per round; **Rounds** is per bias. See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.

## Read the figures

- **Run:** x is DC bias; y is probe RF frequency in MHz. Each spectrum shows the magnitude of mean IQ after subtracting that spectrum's median complex IQ (a.u.). Blank cells lack data. The latest and previous bias traces help distinguish a ridge from an isolated bright cell.
- **Analyze:** same MHz axis and contrast as Run, with half flux in red and integer flux in blue. How the guesses, **Auto align** and **Align on** work is in [`zcu_lab/v2/operator-workflow.md` › Place flux lines](../../operator-workflow.md#place-flux-lines). The ridge should turn at each line and look the same on both sides of it. Around integer flux the ridge is often nearly flat, so Auto align may find half flux but not integer flux. Then turn off **Auto align** and enter both positions by eye. The lines are positions, not extra spectra or a fit, and the map has no pointwise shot SEM. The Analyze summary gives the configured **Reps × Rounds**.

## Next step

Use only two adjacent sweet spots on the same continuous ridge; symmetry alone does not label half versus integer. If one is missing, extend **DC bias** toward its position in the prior validated flux frame. Widen **Probe RF frequency** if the ridge meets an RF edge; for isolated bright cells, verify readout and probe at one bias before adding averaging or sampling more finely.

The period magnitude is `2 × |x_integer − x_half|`. See the [flux writeback rules](../../../recipes/mux-guide.md#picker-handoff-and-selected-writeback). Writeback offers period, offset and record separately. Review the Run-start contributions in the offset note. A loaded file without its settings shows device units, starts with blank guesses and proposes nothing.

For `twotone_flux_dep`, `readout_ref` takes a library key or the exact **Readout** option label. Null fails during selection, before overrides. Null **Probe Pulse › Gain**, **Reps** or **Rounds** leaves a blank rather than keeping the form value. Required blanks remaining after overrides fail readiness before Run. A cached unit mismatch or equal flux endpoints fails setup before Run.

`integer_guess`, `half_guess`, `auto_align` and `align_signal` set the four Analyze settings. An omitted guess uses this Run's calibration; null draws only the map. If Auto align fails, the recipe asks nothing, saves the data and gives the reason in `alignment_failure`. Look at the figure, then repeat only the analysis, for example `tab_analyze(tab, params={"integer_guess": …, "half_guess": …, "auto_align": false})`.
