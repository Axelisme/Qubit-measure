# Two-qubit bring-up and CZ calibration guide

**Readers:** operator, agent. Set up two qubit positions and calibrate a microwave-activated CZ in order.

Two qubit charge lines drive the CZ at the same frequency with locked phase. The coupler sets only the DC bias. Check the first return, conditional π phase, local Z, and paired IRB separately. Each has its own observable. A high return cannot substitute for a phase or gate error measurement.

## Bind qubit positions and readout tones

Calibrate both qubits at the same operating point. For each single-qubit form, bind `qubit` and `resonator` to the components you are measuring. Start with [Lookback](../lookback/guide.md), the [resonator spectrum](../onetone/freq/guide.md), and any required [DC map](../onetone/flux_dep/guide.md). Then calibrate [qubit frequency](../twotone/freq/guide.md), [Xπ and Xπ/2](../twotone/rabi/amp_rabi/guide.md), and the relaxation wait. After switching to the operating point for both qubits at once, recheck both frequencies, pulses, and readouts. Scalar frequencies, library pulses, and module slots are independent settings. Check the actual pulse source.

- `qubit1` and `qubit2` are positions and must bind to different components. Both must appear in the ordered qubit list of the same `mux`. The resonator and readout tone at each position must belong to the same qubit. If the qubit list is Qubit2, Qubit1, the tone indices for the two positions are 1, 0. The form checks the full tone count and does not infer the order from ADC numbers or frequencies. In a notebook, supply the [tone index for each position](../../recipes/two-qubit-guide.md#shared-inputs) explicitly; notebook code does not read GUI aliases.
- **Mux readout** references `$mux.module.readout`. If the slot is missing, fill in the blank form. [Two-qubit single-shot GE](singleshot_ge/guide.md), [Idle ZZ](idle_zz/guide.md), [Idle ZZ versus coupler bias](idle_zz_flux_dep/guide.md), the four [conditional spectroscopy](conditional_spectroscopy/guide.md) entries, [Constructive phase](constructive_phase/guide.md), [Chevron](chevron/guide.md), [CZ amplitude](cz_amplitude/guide.md), both [Conditional phase](conditional_phase/guide.md) entries and both [Local Z](local_z/guide.md) entries use the saved Xπ, Xπ/2 and readout directly and block **Run** if a slot is missing. Keep the full mux, including the other tones. Both positions need circle classifiers and radii under the same readout settings. Get them from [Two-qubit single-shot GE](singleshot_ge/guide.md), which itself runs without any. Elsewhere, missing classifiers or radii, or a linear classifier, block **Run**. Recalibrate after changing the readout frequency, gain, or integration window. Both tones must come from the same shot. Do not substitute separate averaged IQ values for joint counts.
- Two-qubit single-shot GE, idle ZZ at a fixed bias, and the two conditional spectroscopy entries at a fixed bias need no `coupler` binding. The entries versus coupler bias use it for the DC source and bias range, and conditional spectroscopy versus coupler bias also writes back the coupler's flux calibration. All other entries use it as the CZ gate source or writeback destination. Check each line's generator and bias settings, even if the form is valid.

### Rebind an old point

There is no automatic migration. Back up the old point's aliases, parameters, and library, then make these changes in that point. The component name `coupler` below is an example. Substitute the component actually bound to `$coupler`.

1. Check that `qubit1` and `qubit2` are bound to the original first and second qubits. If you still use the `f1` and `f2` aliases, rename them to `qubit1` and `qubit2` without swapping components.
2. In the Library's `gates` section, create `coupler.gates.cz` and select type `gate/cz`. In `qubit1` and `qubit2`, enter the **actual component names** of the first and second qubits. Find the pulses referenced by the old `$coupler.module.cz_qubit1` and `$coupler.module.cz_qubit2` slots. Copy their full contents into `pulse_qubit1` and `pulse_qubit2`, respectively. The earlier slot names were `cz_f1` and `cz_f2`. The child pulses must be inline, not pulse keys. Their waveforms can still reference the original waveform key or arb asset. Check that both lines have the same frequency, envelope length, and pre-delay.
3. If you have `$coupler.ext.cz_phase`, check that its component names match the aliases in the same order. Copy the angles unchanged to `correction_qubit1_deg` and `correction_qubit2_deg`. Copy the old `correction_f1_deg` and `correction_f2_deg` in their original order as well. Do not swap angles or pulses to bypass validation. If no calibrated angle is available, leave it null, not 0.
4. Set `$coupler.module.cz` to the new gate's library key, for example `coupler.gates.cz`. Remove the two old slots and the old phase record. Check for other references before removing the old CZ pulse keys.
5. Reload the updated point, then open a new tab or click **Defaults** on the **Run** page. Check that **Gate** references the new key and that the component names match the pulse order. If either correction is null, calibrate with Local Z before running Paired RB.

## Herald reset and dedicated heralded entries

Leave **Reset** blank for no reset in a standard entry. In entries that support mux herald, select `reset/mux_herald` and use the same full readout as for terminal readout. The `keep` keys are zero-based positions in the full set of tones, not ADC numbers. For example, use `{'0': g, '1': g}` only if the selected positions are 0 and 1. Standard entries count terminal outcomes only for shots that pass the filter. If you select gg, **Pass fraction** is the fraction of acquired shots that pass, not the purity.

To keep multiple measured herald categories, select an entry whose name ends in `_heralded`, such as `two_qubit/rb_heralded`, from the [list of heralded entries](../README.md#保留多類-herald-的實驗). Each of them performs herald and terminal readout, so do not add another herald reset. Each entry's guide explains how to use the categories it keeps.

Start with `post_delay = 5/(2π·κ)` µs. Use the linewidth κ that [mux Onetone](../mux/onetone/guide.md) measures, expressed as FWHM in MHz. For the shared wait, use the smallest κ among the readout tones. The wait starts at the end of the readout waveform without waiting for the ADC integration window. Herald and terminal readout use the same wait. Check it with gg herald in [Two-qubit single-shot GE](singleshot_ge/guide.md#run-it-twice-then-check-the-herald-wait): double the wait and compare the diagonal of the confusion matrix. If the diagonal still rises, use the longer wait before running a heralded sweep. The diagonal is not gate fidelity.

## Shot counts and cost

The attempted shots per coordinate per branch are **Reps × Rounds**. For the total, multiply by the number of sweep points, preparation and projection branches, and seeds and arms where applicable. Mux tones are not independent shots. Optional heralding adds a readout and a wait. That does not imply twice the wall-clock time. Analysis uses the retained shots. Check the number of completed rounds. The number of points in the plot does not tell you whether all rounds completed.

## Calibration sequence from single-shot GE to local Z

| Order | What to do with the result |
| --- | --- |
| [Two-qubit single-shot GE](singleshot_ge/guide.md) | Save both qubits' classifiers, then repeat with gg herald and check the herald wait. A large center shift means that the two readouts affect each other. |
| [Idle ZZ](idle_zz/guide.md) | Compare the Ramsey frequency difference between spectator I and Xπ. |
| [Idle ZZ versus coupler bias](idle_zz_flux_dep/guide.md) (optional) | Find a coupler bias with a small idle ZZ. After moving there, recalibrate both qubits and repeat the steps above. |
| [Conditional spectroscopy versus coupler bias](conditional_spectroscopy_flux_dep/guide.md) or its [heralded entry](conditional_spectroscopy_flux_dep_heralded/guide.md) (optional) | Calibrate the coupler's integer and half flux and see where the four transitions separate. After moving to a new bias, recalibrate both qubits and repeat the steps above. |
| [Conditional spectroscopy](conditional_spectroscopy/guide.md) or the [heralded entry](conditional_spectroscopy_heralded/guide.md) → [Constructive phase](constructive_phase/guide.md) → [Chevron](chevron/guide.md) | Compare the transition frequencies from gg, ge, eg and ee and choose a CZ transition far from the other three. Set the relative phase of the two lines, then set the gate's frequency to the resonance and its length to one full turn. |
| [CZ amplitude](cz_amplitude/guide.md) ↔ [Conditional phase](conditional_phase/guide.md) or its [heralded entry](conditional_phase_heralded/guide.md) | Hold the waveform, duration, and signed gain ratio fixed. Set both gains to one full turn, then set the frequency at which each CZ adds a conditional phase of 180°. Repeat the pair until neither value changes much; three rounds were enough in Ding's thesis. The number of rounds is not an acceptance criterion. |
| [Local Z](local_z/guide.md) or its [heralded entry](local_z_heralded/guide.md) → [Paired RB/IRB](rb/guide.md) | Measure the phase that each CZ adds to either qubit on its own, and correct the logical frame by its negative. Compare the decays using paired sequences with the same seeds. |

### Save the coupler gate and remeasure local Z

The coupler selects a library gate through `$coupler.module.cz`. The gate stores two ordered component names, two inline pulses, and two local Z corrections. To try a pulse adjustment in the form, click **Convert to inline** for **Gate** first. This does not change the library.

Calibration writeback proposes two rows. One saves the full gate from this Run to `$coupler.gates.cz`, and the other points `$coupler.module.cz` to it. Check and apply both rows together so downstream experiments read the updated gate. Proposals that change the pulses keep the old corrections for reference during the next calibration. They do not establish that the old values are still valid. Remeasure local Z after changing amplitude, frequency, duration, waveform, relative phase, or bias, or after swapping positions. A Local Z proposal replaces only the two corrections in the gate from this Run.

## Open, Defaults, and manual Apply

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md). **Analyze** uses the cfg and counts from the source Run or loaded result, not the current form. Writeback requires a source capture. **Load** does not change the current form.

To open a saved Native file, use **Load** in the entry with the same name as the file's tag. Heralded Local Z files from [before its X mask](../../../docs/storage-format-history/2026-12-21-local-z-heralded-x-mask.md), including those under the [old tag](../../../docs/storage-format-history/2026-12-21-heralded-local-z-tag.md) `heralded/local_z`, no longer load. If the axis names and layout are compatible, no conversion is needed. If the cfg major version does not match, **Load** still keeps the result and metadata but does not restore the cfg. If analysis needs the original cfg, use an older version that can read it. Keep the original files for incompatible result formats, such as early IQ formats or the RB round axis, and open them in the version that wrote them. Native results save counts, not per-shot IQ. See the [two-qubit experiment list](../README.md#two-qubit-實驗清單).
