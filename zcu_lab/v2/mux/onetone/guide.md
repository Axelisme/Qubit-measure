**Readers:** operator, agent. Sweep mux resonators with a shared frequency offset to find their resonance frequencies and linewidths.

# Mux onetone

Measure complex mean IQ for multiple resonators simultaneously. The fit gives resonance RF, full width at half maximum κ, and background parameters such as phase.

## Sequence and key settings

At each offset, apply a shared reset, then play the mux readout and acquire on the selected ADCs.

Bind the `mux` alias to a `group/mux`. Tones, resonators and ADCs in the full **Readout** match by position. You can leave qubits unbound for a resonator-only measurement. If you bind qubits, match them to the resonators in order. **Participants** uses unique original zero-based indices to set the measurement order. `[2,0]` measures R3 before R1. If the `participants` alias is absent, unbound or empty, the form starts with the full group. Editing the selection does not reset the tones.

**Frequency offset** is an offset in MHz shared by all selected tones, not an absolute frequency. In both simulation and hardware, **Open** and **Defaults** seed −10 to +10 MHz with 101 points, nominally spaced by 0.2 MHz and including 0 MHz. Check each tone's base RF. Choose a range that covers the background on both sides of the resonance. Narrow the window or increase the point count for a narrow line. Adjust the endpoints if they approach the device's sweep limits. Check frequencies and ADC identities for all **Readout** tones, including inactive tones. Before **Run**, verify the mixer, wiring, power and ADC window.

**Model type** selects hanger, transmission or auto. If **Electrical delay seed (µs; blank = auto)** is blank, each tone uses a calibrated seed that matches its generator and ADC path. With no match, it searches globally with a 100 µs cap. If you enter a finite seed, all tones use it as a starting value and still fit the delay.

In `mux_onetone`, omitted inputs keep their Form and Analyze settings. Null `participants`, `df` (clears the sweep endpoints), `n`, `reps` or `rounds` fails the pre-Run readiness check unless an override fills the missing values. Analyze rejects null `model_type`, `fit_bg_amp_slope` or `fit_bg_phase_curvature` after acquisition. Null `edelay` selects automatic seeding. See the [mux recipe inputs](../../../recipes/mux-guide.md#mux_onetone).

### Readout defaults without a slot

- Without a **Readout** slot, the form takes the generator and ADCs from group wiring and tone RFs from resonator calibrations. Gain starts at 0.1. **Mixer freq** comes from the group mixer calibration; without it the required field stays blank. **RO length** starts at 1 µs.
- The shared wait is `w = 5/(2π·min κ)` µs, with κ in MHz. **Trig offset** starts at the group flight time plus w, and **Length** starts at the trigger plus the integration window. If flight time or any κ is missing, the trigger and length stay blank. **Post delay** starts at w when all κ values are available and stays at 0 µs otherwise.
- With a slot, the form keeps its mixer and ADC window. It uses only known κ values to compute w, adds it to the original trigger, and extends the pulse if needed. **Post delay** takes the greater of the original value and w. If no κ is usable, the form adds no wait. These are starting values, not a path calibration.

## Read the figures

Live plots mean IQ magnitude, not population, against base RF plus nominal offset (MHz). Analyze drops the first and last points. The marker on the magnitude plot shows the resonance center. Check the phase and IQ plots to verify that the same model fits the complex trajectory. The spectra have no per-point shot SEM. The ± is the fit parameter error. R² is the fraction of variation explained, and normalized residual RMS is the mismatch relative to the signal span. Identify `fit_i` by original tone index because labels can repeat.

## Next step

Writeback updates the readout RF for successful tones. It also proposes the readout slot and each corresponding resonator's freq, κ, background phase and applicable path delay. Failed or unmeasured tones retain their values. If the total resonator count does not match the readout tone count, there are no per-resonator proposals. If rows share a destination, select only one. FIT requires historical cfg when loading data. Without the parameter source for that Run or Load, you can inspect the result but cannot apply proposals.

Before using this readout for heralding, start at `post_delay = 5/(2π·min κ)` µs with κ in MHz. The wait starts at the end of the readout waveform. If it is too short, residual cavity photons can make a nominal Xπ inaccurate.

In [Joint readout](../../two_qubit/joint_readout/guide.md), use the same full readout for a g,g herald. Apply nominal Xπ to the target qubit and I to the other. Sum the columns in that row where the target qubit was classified as e to get the terminal e fraction after passing herald.

Increase only `post_delay` and compare again. If the fraction still rises, adjust the wait before running heralded scans. FIT does not calibrate this wait.

For shared controls see [zcu_lab/v2/operator-workflow.md](../../operator-workflow.md).
