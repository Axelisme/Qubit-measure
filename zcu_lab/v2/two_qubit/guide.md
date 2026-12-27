# Two-qubit bring-up and CZ calibration guide

**Readers:** operator, agent. Go from two calibrated single qubits to a microwave-activated CZ whose fidelity is measured with RB.

Two qubit charge lines drive the CZ at the same frequency with locked phase. The coupler sets only the DC bias. Separate experiments measure the return to the starting state, the conditional phase, the local Z corrections and the RB fidelity. A high return says nothing about the phase or the gate error.

## Bind qubit positions and readout tones

Calibrate both qubits at the same operating point. For each single-qubit form, bind `qubit` and `resonator` to the components you are measuring. Start with [Lookback](../lookback/guide.md), the [resonator spectrum](../onetone/freq/guide.md), and any required [DC map](../onetone/flux_dep/guide.md). Then calibrate [qubit frequency](../twotone/freq/guide.md), [Xπ and Xπ/2](../twotone/rabi/amp_rabi/guide.md), and the relaxation wait. After switching to the operating point for both qubits at once, recheck both frequencies, pulses, and readouts. Scalar frequencies, library pulses, and module slots are independent settings. Check the actual pulse source.

- `qubit1` and `qubit2` are positions and must bind to different components. Both must appear in the ordered qubit list of the same `mux`. The resonator and readout tone at each position must belong to the same qubit. If the qubit list is Qubit2, Qubit1, the tone indices for the two positions are 1, 0. The form checks the full tone count and does not infer the order from ADC numbers or frequencies. In a notebook, supply the [tone index for each position](../../recipes/two-qubit-guide.md#shared-inputs) explicitly; notebook code does not read GUI aliases.
- **Mux readout** references `$mux.module.readout`. Every two-qubit entry plays the saved readout, Xπ and Xπ/2 as they are, lists them under **Resolved configuration**, and blocks **Run** if a slot it needs is missing. Keep the full mux, including the other tones. [Idle ZZ](idle_zz/guide.md) and [its bias scan](idle_zz_flux_dep/guide.md) accept linear, circle or centroid3 for each position. The standard [Conditional spectroscopy](conditional_spectroscopy/guide.md), [bias scan](conditional_spectroscopy_flux_dep/guide.md), [Conditional phase](conditional_phase/guide.md), and [Local Z](local_z/guide.md) also accept these classifiers and can mix them across the two positions. The other classified entries require circle classifiers with radii under the same readout settings. [Two-qubit single-shot GE](singleshot_ge/guide.md) runs without a classifier. Recalibrate after changing the readout frequency, gain, or integration window. Both tones must come from the same shot. Do not substitute separate averaged IQ values for joint counts.
- Two-qubit single-shot GE, idle ZZ at a fixed bias, and the two conditional spectroscopy entries at a fixed bias need no `coupler` binding. The entries versus coupler bias use it for the DC source and bias range, and conditional spectroscopy versus coupler bias also writes back the coupler's flux calibration. All other entries use it as the CZ gate source or writeback destination. Check each line's generator and bias settings, even if the form is valid.

### Rebind an old point

There is no automatic migration for the CZ slots. If opening the entry reports library 2.x, first [upgrade its library keys](../../../migrations/README.md#library-條目拿掉分組). Back up the old point's aliases, parameters, and library, then make these changes in that point. The component name `coupler` below is an example. Substitute the component actually bound to `$coupler`.

1. Check that `qubit1` and `qubit2` are bound to the original first and second qubits. If you still use the `f1` and `f2` aliases, rename them to `qubit1` and `qubit2` without swapping components.
2. In the Library, create `coupler.cz` with type `gate/cz`. In `qubit1` and `qubit2`, enter the **actual component names** of the first and second qubits. Find the pulses referenced by the old `$coupler.module.cz_qubit1` and `$coupler.module.cz_qubit2` slots. Copy their full contents into `pulse_qubit1` and `pulse_qubit2`, respectively. The earlier slot names were `cz_f1` and `cz_f2`. The child pulses must be inline, not pulse keys. Their waveforms can still reference the original waveform key or arb asset. Check that both lines have the same frequency, envelope length, and pre-delay.
3. If you have `$coupler.ext.cz_phase`, check that its component names match the aliases in the same order. Copy the angles unchanged to `correction_qubit1_deg` and `correction_qubit2_deg`. Copy the old `correction_f1_deg` and `correction_f2_deg` in their original order as well. Do not swap angles or pulses to bypass validation. If no calibrated angle is available, leave it null, not 0.
4. Set `$coupler.module.cz` to the new gate's library key, for example `coupler.cz`. Remove the two old slots and the old phase record. Check for other references before removing the old CZ pulse keys.
5. Reload the updated point, then open a new tab or click **Defaults** on the **Run** page. Check that **Gate** references the new key and that the component names match the pulse order. If either correction is null, calibrate with Local Z before running Paired RB.

## Herald reset and dedicated heralded entries

Leave **Reset** blank for no reset in a standard entry. To keep only the shots that start in gg, create a mux herald once and select it:

1. Open **Inspect…** and its **Modules** tab, then click **New**. Choose the template **Mux herald (keep gg)**.
2. Its readout is the one in `$mux.module.readout`, because the herald and the terminal readout must be the same. **Keep** lists the readout tones that must read g, by position in the mux, starting at 0. It starts with positions 0 and 1. If your two qubits are elsewhere, change the positions; **Resolved configuration** in any two-qubit form shows them.
3. Name the entry after the mux, for example `MG12.herald_gg`, and click **Create**.
4. In the experiment, click **Refresh** and select the entry under **Reset**. Do this in every new form. Do not bind the entry to `$mux.module.reset`: the heralded entries use that slot, accept only an ordinary reset there, and would not open.

Standard entries count terminal outcomes only for shots that pass the filter. If you select gg, **Pass fraction** is the fraction of acquired shots that pass, not the purity.

To keep multiple measured herald categories, select an entry whose name ends in `_heralded`, such as `two_qubit/rb_heralded`, from the [list of heralded entries](README.md#保留多類-herald-的實驗). Each of them performs herald and terminal readout, so do not add another herald reset. Each entry's guide explains how to use the categories it keeps.

Start with `post_delay = 5/(2π·κ)` µs. Use the linewidth κ that [mux Onetone](../mux/onetone/guide.md) measures, expressed as FWHM in MHz. For the shared wait, use the smallest κ among the readout tones. The wait starts at the end of the readout waveform without waiting for the ADC integration window. Herald and terminal readout use the same wait. Check it with gg herald in [Two-qubit single-shot GE](singleshot_ge/guide.md#run-it-twice-then-check-the-herald-wait): double the wait and compare the diagonal of the confusion matrix. If the diagonal still rises, use the longer wait before running a heralded sweep. The diagonal is not gate fidelity.

### Relaxation wait

In a standard entry, **Relaxation wait** starts at 1 µs if `$mux.module.reset` is set. Otherwise it starts at five times the longer T₁ of the two qubits, or at 150 µs if no T₁ is saved. Without that wait, excitation from one shot remains in the next and the prepared states mix. The figure does not always show this. The value is set when the form opens and does not follow **Reset**. If you select a herald or a reset by hand, shorten the wait yourself. The heralded entries always start at 1 µs, because they measure the state instead.

**Set up a reset or a gg herald before a two-dimensional scan.** With the default points and shots, the estimated times for T₁ = 100 µs are:

| Scan | Wait 1 µs | Wait 500 µs |
| --- | --- | --- |
| [Conditional spectroscopy versus coupler bias](conditional_spectroscopy_flux_dep/guide.md) | 50 minutes | 57 hours |
| [Idle ZZ versus coupler bias](idle_zz_flux_dep/guide.md) | 45 minutes | 29 hours |
| [Constructive phase](constructive_phase/guide.md) | 7 minutes | 7 hours |
| [Chevron](chevron/guide.md) | 4 minutes | 4.5 hours |

## Shot counts and cost

The attempted shots per coordinate per branch are **Reps × Rounds**. For the total, multiply by the number of sweep points, preparation and projection branches, and seeds and arms where applicable. Mux tones are not independent shots. Optional heralding adds a readout and a wait. That does not imply twice the wall-clock time. Analysis uses the retained shots. Check the number of completed rounds. The number of points in the plot does not tell you whether all rounds completed.

On a simulated chip, set **Rounds** to 1 and raise **Reps** by the same factor. The simulator repeats its calculation in every round, but more reps cost almost nothing. Leave **Reset** blank in scans there: a gg herald makes each point far slower to simulate, so a scan can stay empty for a long time.

## Calibration sequence from single-shot GE to RB

Start with both qubits calibrated one at a time at the same coupler bias: frequency, Xπ, Xπ/2, relaxation wait and readout, as described under [qubit positions](#bind-qubit-positions-and-readout-tones). The order follows section 5.3 of Leon Ding's thesis, *Novel Gates with Superconducting Fluxonium Qubits* (MIT, 2023). Each step links to the guide that explains its form, its figures and what to do when a fit fails.

### Do this in every step

- **Click Refresh in an open form after you apply a result.** Applying does not change open forms. **Refresh** reads the saved gate again and keeps your Target state, ranges and points. Ranges you did not edit follow the new gate. To start over, click **Defaults**.
- **Leave Gate as a library reference.** If you converted it to inline, **Refresh** keeps its old pulses while the scan ranges follow the saved gate. Click **Defaults** instead.
- **Choose the same Target state in steps 5, 6 and 7.** It goes back to ee in every new tab and after **Defaults**. The other steps do not ask for it.
- **Apply both gate rows together** with **Apply Selected**. One saves the gate. The other makes the next step use it. See [how the gate is saved](#save-the-coupler-gate-and-remeasure-local-z).

### Set up the readout and the bias

1. **[Two-qubit single-shot GE](singleshot_ge/guide.md).** Run without a herald and apply both classifiers. Keep the default circle for any later entry that requires it. Every later entry blocks **Run** without suitable classifiers. Then repeat with a gg herald, apply again, and check the herald wait. If one qubit's clouds shift by more than 10% when the other is in e, change the readout before you go on.
2. **[Idle ZZ](idle_zz/guide.md).** Check that the shift at this bias is small enough for your use. Nothing is written back.
3. **Look for a better bias (optional).** [Idle ZZ versus coupler bias](idle_zz_flux_dep/guide.md) shows where the shift is small. [Conditional spectroscopy versus coupler bias](conditional_spectroscopy_flux_dep/guide.md) or its [heralded entry](conditional_spectroscopy_flux_dep_heralded/guide.md) shows where one transition lies far from the other three, and calibrates the coupler's integer and half flux.

**After any bias scan, set the bias by hand.** The source stays at the last bias of the scan, and the scan does not choose one for you. Open **Devices…**, set the coupler source to the bias you want, and click **Apply Changes**. Because of hysteresis, even the old value may not restore the old operating point. Recalibrate both qubits there, one at a time, and start again from step 1.

### Choose the transition and shape the gate

4. **[Conditional spectroscopy](conditional_spectroscopy/guide.md)** or its [heralded entry](conditional_spectroscopy_heralded/guide.md). With a saved gate, the scan starts at its frequency ± 200 MHz and at half its gains. Choose the state whose transition lies far from the other three. That state is your **Target state**, and the center of its dip is the drive frequency. Nothing is written back, so note both.
5. **[Constructive phase](constructive_phase/guide.md).** Enter the frequency from step 4 in **CZ drive frequency**. Without a saved gate, also fill in each pulse's length and NQZ under **Gate**. Applying the result saves this gate with its new phase, and later forms start from it.
6. **[Chevron](chevron/guide.md).** Applying the result sets the frequency to the resonance and the length to one full turn. To see whether the drives also move another state, run the same ranges with that state as **Target state**. Do not apply that result.

### Set the amplitude and the conditional phase

7. **[CZ amplitude](cz_amplitude/guide.md).** Applying the result scales both gains to one full turn. The frequency and length must come from Chevron first.
8. **[Conditional phase](conditional_phase/guide.md)** or its [heralded entry](conditional_phase_heralded/guide.md). Applying the result sets the frequency at which each CZ adds 180°. The gains must already give one full turn. If no frequency is given, see [below](#if-no-frequency-gives-180).
9. **Repeat steps 7 and 8 until neither value changes much.** Each one shifts the other. Keep both tabs open and click **Refresh** before each Run, so that you do not have to enter a narrowed range again. In the thesis, three rounds were enough. End with step 8. If the frequency ends up far from the resonance that Chevron found, the multiplier has [an error that the figure does not show](cz_amplitude/guide.md#find-one-full-turn).

### Correct each qubit's phase and measure the fidelity

10. **[Local Z](local_z/guide.md)** or its [heralded entry](local_z_heralded/guide.md). The conditional phase must be 180°. Applying the result saves the two corrections, which are the negative of the angle that each CZ adds to a qubit on its own.
11. **[RB](rb/guide.md)** or its [heralded entry](rb_heralded/guide.md). The gate must have both corrections. RB compares random sequences without and with an added CZ and gives the CZ fidelity. Nothing is written back.

If the returns collapse within the first few Cliffords, an earlier calibration is wrong. A stale correction or one with the wrong sign does this too. If you change the gate for any reason, repeat Local Z before RB.

### If no frequency gives 180°

Try these in order:

1. **Move or widen the scan** in Conditional phase. Raise **Expts** with the range so that the step stays the same.
2. **Slow the gate.** The other transitions also add phase, and they add less when the drives are weaker. In [Chevron](chevron/guide.md), convert **Gate** to inline and lower both gains by the same factor. At half the gains, one full turn takes about twice as long. The duration scan starts with three times the saved length, which covers that. Choose your **Target state**, run, and apply. Then repeat steps 7 to 9.
3. **Choose another bias.** Go back to step 3. A slower gate loses more to decay. Once its length is no longer short compared with T1 and T2, change the bias instead of slowing it further.

### Save the coupler gate and remeasure local Z

The coupler selects a library gate through `$coupler.module.cz`. The gate stores two ordered component names, two inline pulses, and two local Z corrections. To try a pulse adjustment in the form, click **Convert to inline** for **Gate** first. This does not change the library.

Calibration writeback proposes two rows. One saves the full gate from this Run to `$coupler.cz`, and the other points `$coupler.module.cz` to it. Check and apply both rows together so downstream experiments read the updated gate. Proposals that change the pulses keep the old corrections for reference during the next calibration. They do not establish that the old values are still valid. Remeasure local Z after changing amplitude, frequency, duration, waveform, relative phase, or bias, or after swapping positions. A Local Z proposal replaces only the two corrections in the gate from this Run.

## Open, Defaults, and manual Apply

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md). **Analyze** uses the cfg and counts from the source Run or loaded result, not the current form. Writeback requires a source capture. **Load** does not change the current form.

To open a saved Native file, use **Load** in the entry with the same name as the file's tag. Heralded RB files from [before its X mask](../../../docs/storage-format-history/2026-12-21-rb-heralded-x-mask.md) no longer load. Heralded Local Z files from [before its X mask](../../../docs/storage-format-history/2026-12-21-local-z-heralded-x-mask.md), including those under the [old tag](../../../docs/storage-format-history/2026-12-21-heralded-local-z-tag.md) `heralded/local_z`, no longer load. If the axis names and layout are compatible, no conversion is needed. If the cfg major version does not match, **Load** still keeps the result and metadata but does not restore the cfg. If analysis needs the original cfg, use an older version that can read it. Keep the original files for incompatible result formats, such as early IQ formats or the RB round axis, and open them in the version that wrote them. Native results save counts, not per-shot IQ. Only [Two-qubit single-shot GE](singleshot_ge/guide.md) saves the IQ of every shot. See the [two-qubit experiment list](README.md#two-qubit-實驗清單).
