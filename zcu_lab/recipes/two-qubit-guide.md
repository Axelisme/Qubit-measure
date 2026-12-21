# Two-qubit recipes

**Readers:** operator, agent. Set up positions, sweeps, herald reset, and calibration writeback for two-qubit recipes.

## Shared inputs

| Field | Value | If omitted |
| --- | --- | --- |
| `target` | `{qubit1, qubit2, coupler, mux}`. Enter distinct component names for the first two fields. For `coupler`, enter the component name that holds this pair's CZ calibration. For `mux`, enter the group name that contains both qubits. | Use the current point's aliases. Omitting a field or setting it to null also uses the corresponding alias. |
| `reuse_tab_id` | An idle tab ID for the same adapter. The recipe resets the tab before reusing it and does not keep previous edits. | Open a new tab and Reset. |
| `overrides` | An ordered list of operations. Each takes a logical `path` array and one of `value`, `select`, or `command`. | Make no extra edits. Null is not accepted. |
| `reps`, `rounds` | Set **Reps** and **Rounds** directly in the form. | Keep the Reset values. |

`target` changes only the capture for this Open/Reset, not the point aliases. The recipe does not swap the positions or infer the mux group from the qubits.
The form does not restrict the physical subtype of the qubits or the coupler type. It still requires `group/mux` and checks the [ordered qubit and resonator bindings](../v2/two_qubit/guide.md#bind-qubit-positions-and-readout-tones). The two components must be distinct and both must appear in `$mux.qubits`. Both the bound readout and the submitted readout must have the full group's tone count. The operator still needs to check the tone order.
All recipes on this page require `$coupler`. The `singleshot_ge` and `idle_zz` experiment entries and the [two conditional spectroscopy entries](../v2/README.md#two-qubit-實驗清單) do not.
If you are using an old point, follow the [rebinding steps](../v2/two_qubit/guide.md#rebind-an-old-point) to check aliases, combine the old CZ calibration into one gate, and rebind `$coupler.module.cz`. Then open a new tab or click **Defaults** on the **Run** page. Notebook code supplies the two positions’ [tone indices](../v2/support/paired_rb_inputs.py), calibrations and labels explicitly; it does not infer them from GUI aliases. See [ADR-0069〈綁定身分留在 adapter〉](../../docs/adr/0069-experiment-core-and-frontends.md#綁定身分留在-adapter).

After Reset, the recipe applies the named fields first, then applies `overrides` in order. To try a CZ adjustment for this Run, issue `command: to_inline` at `["gate"]` before overriding child fields such as `["gate", "pulse_qubit1", "gain"]`. Both pulses are inline inside the gate. You do not need to convert them separately.
If the form still has errors, `check_ready` reports the paths to fix and the recipe does not start the Run.

## Optional mux herald

If the adapter's Reset supports `reset/mux_herald`, prepare a module of that type in the library first.
Herald and terminal readout use the same full mux readout. The module's `keep` uses the original tone positions, not ADC numbers.
For example, if the two qubits are at tone positions 0 and 1, `keep: {'0': g, '1': g}` keeps only shots where both were classified as g.

If you saved the module as `CouplerA.reset.cz_herald`, use this override to select the actual library key:

```json
{"overrides": [{"path": ["reset"], "select": "CouplerA.reset.cz_herald"}]}
```

`select: null` clears a Reset that allows null. Selecting herald reset does not change the adapter.

## Answer the writeback prompt

The recipe runs Primary Analysis after the Run. If analysis proposes writeback, the recipe stops at a prompt that lists the proposed values and destinations.
Check the plots and proposals, then reply with `answer_and_wait` using the prompt's `request_id`. To accept, set `accepted: true` and list the IDs you want to apply and any optional overrides in `selections`.
To skip, set `accepted: false` and leave `selections` empty. The recipe prompts only when proposals exist.

The recipe submits the selected IDs and overrides and checks the writeback receipt. `writeback_applied` is true only if the receipt confirms at least one successful item.
After a completed Run, the recipe still tries to save raw data and completed outputs if there is no fit, or if writeback was skipped or failed.
Use `runs` in the reply to check each Save's output and status.

## two_qubit_cz_amplitude

`two_qubit_cz_amplitude` runs `two_qubit/cz_amplitude` once.
Follow the [adapter preparation instructions](../v2/two_qubit/cz_amplitude/guide.md#prepare-the-form) to check the saved calibrations, both CZ pulses and the sweep range.
`target_state` sets **Target state** to `"gg"`, `"ge"`, `"eg"` or `"ee"`: Qubit1, then Qubit2, before the drives.
`scale_range: [start, stop]` sets **Start** and **Stop** (a.u.) for **Common CZ gain multiplier** in the form. `scale_points` sets **Expts** for that sweep. `reps` and `rounds` set **Reps** and **Rounds**, respectively.
Start the sweep at 0 and cover at least one full turn.
Omitting fields keeps the Reset values: target ee and 0 to 1.5, or less if a gain would exceed full scale. Without a saved gate, Reset leaves the endpoints blank, so supply them through `scale_range` or overrides. Run uses the saved Xπ pulses and mux readout; overrides cannot change them.

```json
{
  "target": {"qubit1": "Q1", "qubit2": "Q2", "coupler": "C0", "mux": "MG12"},
  "target_state": "ge",
  "scale_range": [0, 1.5],
  "scale_points": 31,
  "reps": 1000,
  "rounds": 2
}
```

The report uses the fields from the [full-turn fit](../v2/two_qubit/cz_amplitude/guide.md#find-one-full-turn).
`scale` is the multiplier of one full turn, if the scan covers it. `period` is the fitted multiplier per turn, and `error` is its 1σ uncertainty.
`offset` and `contrast` describe the return probability curve at multiplier 0. `fit_quality` passes through the fit diagnostics.
If the fit cannot report a full turn, `scale` is null and `reason` explains why. The report keeps any finite fit diagnostics that are still available.

If the fit finds a full turn, Primary proposes a full gate at `$coupler.gates.cz`, multiplying only the two pulses' gains by `scale`. A second row points `$coupler.module.cz` to it. Select both rows to let downstream experiments use the updated gate.
Check the [proposal destinations and apply rules](../v2/two_qubit/cz_amplitude/guide.md#next-step) before answering.

## two_qubit_local_z

`two_qubit_local_z` runs `two_qubit/local_z` once. Use `target` to bind `qubit1`, `qubit2`, `coupler`, and `mux` for this Open/Reset.
Before measuring, follow the [adapter preparation instructions](../v2/two_qubit/local_z/guide.md#sequence-and-key-settings) to check both qubits' Xπ/2 pulses and the gate referenced by `$coupler.module.cz`.
`gate_count` sets **CZ gates per shot (count)** in the form. Enter at least three consecutive nonnegative integers, such as `[0, 1, 2, 3, 4]`. Omit it to keep the Reset value. An explicit null passes through to the form for validation.
`reps` and `rounds` set **Reps (count)** and **Rounds (count)**, respectively.

The report's `qubit1` and `qubit2` each have `intercept_deg`, `slope_deg`, `correction_deg`, `slope_error_deg`, `reason`, and `fit_quality`.
`slope_deg` and its 1σ uncertainty `slope_error_deg` are both per CZ gate. `correction_deg` is the negative slope without rewrapping.
The top-level `fit_quality` is null. If the fit for either role is unavailable, its `reason` explains why and the recipe still reports the other role's result.

The recipe prompts for writeback only if both fits produce a correction. The first row updates `$coupler.gates.cz`, keeping the component names and both pulses from the same Run and replacing only `correction_qubit1_deg` and `correction_qubit2_deg`. The second row points `$coupler.module.cz` to that gate. Select both rows together. See [how to read the fit](../v2/two_qubit/local_z/guide.md#read-the-figures) and [what the proposal contains](../v2/two_qubit/local_z/guide.md#next-step).

## two_qubit_constructive_phase

`two_qubit_constructive_phase` runs `two_qubit/constructive_phase` once.
Follow the [adapter preparation instructions](../v2/two_qubit/constructive_phase/guide.md#prepare-the-form) to check the saved calibrations, the two pulses' shared frequency and the sweep ranges.
`target_state` sets **Target state** to `"gg"`, `"ge"`, `"eg"` or `"ee"`: Qubit1, then Qubit2, before the drives.
`relative_phase_range: [start, stop]` sets **Start** and **Stop** (deg) for **Qubit2 relative to Qubit1 drive phase**. `duration_range: [start, stop]` sets **Start** and **Stop** (µs) for **Common waveform envelope duration**. Both duration endpoints must be greater than zero.
`relative_phase_points` and `duration_points` set **Expts (count)** on their respective axes. `reps` and `rounds` set **Reps (count)** and **Rounds (count)**, respectively.
Omitting fields keeps the Reset values: target ee, −180° to 180°, and 0.03 µs to three times the saved gate's length. Without a saved gate or with an Arb waveform, Reset leaves the duration endpoints blank, so supply them through `duration_range` or overrides. Run uses the saved Xπ pulses and mux readout; overrides cannot change them.

`relative_phase_deg` reports the relative phase at the maximum fitted rate, in the turn nearest the middle of the scan. If the fit cannot identify a phase, this field is null and `reason` explains why.
The top-level `fit_quality` passes through diagnostics for the interference fit to the squared rates. It does not report fit quality for individual pulse-length curves.

If the fit identifies a phase, Primary proposes a full gate at `$coupler.gates.cz`, replacing only `pulse_qubit2.phase`. The new phase is the source Qubit1 phase plus the fitted relative phase. A second row points `$coupler.module.cz` to it. Select both rows together. See the [proposal destinations and apply rules](../v2/two_qubit/constructive_phase/guide.md#next-step).

## two_qubit_conditional_phase

`two_qubit_conditional_phase` runs `two_qubit/conditional_phase` once.
First follow the [adapter preparation instructions](../v2/two_qubit/conditional_phase/guide.md#prepare-the-inputs) to check both qubits' pulses and the mux classifiers.
Set `ramsey_role` to `"qubit1"` or `"qubit2"` to select the form's **Ramsey target**. The other qubit is the spectator.
The recipe's `target` object still binds aliases.
`gate_count` sets **CZ gates per shot (count)** in the form. Enter at least two distinct positive integers. The greatest common divisor of the differences must be 1.
`frequency_range: [start, stop]` sets **Start** and **Stop** (MHz) for **Common CZ drive frequency**, from low to high. `frequency_points` sets **Expts (count)** for that sweep.
`reps` and `rounds` set **Reps (count)** and **Rounds (count)**, respectively.
Omitting named fields keeps the Reset values. Reset does not prefill the frequency endpoints, so supply them through the named fields or overrides.

```json
{
  "target": {"qubit1": "Q1", "qubit2": "Q2", "coupler": "C0", "mux": "MG12"},
  "ramsey_role": "qubit2",
  "gate_count": [1, 2, 3],
  "frequency_range": [5799.8, 5800.2],
  "frequency_points": 21,
  "reps": 1000,
  "rounds": 10
}
```

`frequency_mhz` is the unique π crossing in the sweep range. If there is no unique crossing, `frequency_mhz` is null, `frequency_reason` passes through the reason from analysis, and the recipe does not prompt for writeback.
`fit_quality` is null.
If there is a crossing, Primary proposes a full gate at `$coupler.gates.cz`, replacing only the frequencies of the two pulses with the fitted common carrier. A second row points `$coupler.module.cz` to it. [Check and select both rows together](../v2/two_qubit/conditional_phase/guide.md#next-step).

## two_qubit_conditional_phase_heralded

`two_qubit_conditional_phase_heralded` runs `two_qubit/conditional_phase_heralded` once.
Use the same input fields. The gate count spacing must meet the [heralded adapter's input requirements](../v2/two_qubit/conditional_phase_heralded/guide.md#sequence-and-key-settings), for example `[1, 2, 3]`.
Each shot uses mux herald before the phase sequence. Both conditional phase adapters accept only ordinary reset in `reset`, not the mux-herald reset override above.

`frequency_mhz` comes from the [π crossing of the slope jointly fitted to all four categories](../v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures), not from the gg-only crossing.
If there is no unique crossing, the recipe likewise returns null and `frequency_reason` without prompting for writeback.
If there is a crossing, the proposals are again the gate with the updated common carrier and the slot pointing to that gate. Select both rows together.

## two_qubit_rb

`two_qubit_rb` runs `two_qubit/rb` once, measuring the reference and CZ-interleaved arms.
Follow the [adapter preparation instructions](../v2/two_qubit/rb/guide.md#before-run) to calibrate pulses, mux readout, and local Z.
Use `target` to bind `qubit1`, `qubit2`, `coupler`, and `mux` for this Open/Reset.
The form reads the gate from `$coupler.module.cz` and checks component names in `qubit1`, `qubit2` order. If either correction is missing, the experiment cannot Run.

`depths` sets **Random Clifford depths (count)**, excluding recovery.
`seeds` sets **Sequence seeds**. The two arms share sequence IDs in the range 0 to 2147483647.
`reps` sets **Reps (count)**, the shots per round at each depth. `rounds` sets **Rounds (count)**, the acquisition rounds per seed and arm.
`reuse_tab_id` specifies the tab to reuse. `overrides` applies extra form operations after the named fields.
Omitting any of the four measurement inputs keeps the form value. An explicit null goes to the form for validation and does not use the default.
The form removes duplicates and sorts both lists. Example:

```json
{"depths": [0, 2, 4, 8, 12, 16, 24, 32, 48], "seeds": [101, 102, 103, 104]}
```

### Use const waveforms for long sequences

If long sequences exhaust the waveform buffer, use `overrides` to switch to const waveforms, which do not use the buffer.
First use **Convert to inline** on the whole gate. Then select the **Inline: const** waveform for both pulses and set their lengths. This example replaces both CZ waveforms in the tab:

```json
{
  "overrides": [
    {"path": ["gate"], "command": "to_inline"},
    {"path": ["gate", "pulse_qubit1", "waveform"], "select": "Inline: const"},
    {"path": ["gate", "pulse_qubit1", "waveform", "length"], "value": 2.0},
    {"path": ["gate", "pulse_qubit2", "waveform"], "select": "Inline: const"},
    {"path": ["gate", "pulse_qubit2", "waveform", "length"], "value": 2.0}
  ]
}
```

`length` is in µs. Both CZ pulses must have the same length. After changing the waveform, use recalibrated gains and local-Z corrections.
To replace an X90 or X180 waveform, make the same edits at the `x90_qubit1`, `x90_qubit2`, `x180_qubit1`, or `x180_qubit2` pulse path and its `.waveform`.
These overrides do not change the library.

`gate_error` reports the CZ error estimate from **Analyze**. `error_ci_low` and `error_ci_high` are the lower and upper bounds of the 95% seed CI, respectively. These values, `p_reference`, `p_interleaved`, and `reference_epc` are all unitless ratios.
`n_paired_seeds` counts paired seeds and `bootstrap_successes` counts valid bootstrap fits. Both are counts. `warning` describes model limitations.
Use the [adapter's result interpretation](../v2/two_qubit/rb/guide.md#read-the-figures) to check the error and both arms' decays.
The two arms' diagnostics are in `reference_fit_quality` and `interleaved_fit_quality`. The base `fit_quality` is null.
If there is no estimate, the estimate fields are null and `reason` explains why. If analysis raises an error, the recipe reports failure and the original error.
The recipe saves after a completed Run even if analysis fails. It does not prompt for writeback.

## two_qubit_rb_heralded

`two_qubit_rb_heralded` runs `two_qubit/rb_heralded` once.
Each shot includes [herald readout](../v2/two_qubit/rb_heralded/guide.md#shot-sequence).
`reset` only accepts ordinary reset. Do not select `reset/mux_herald`.
Use the same [RB inputs](#two_qubit_rb). For long sequences, you can also use the [const waveform overrides](#use-const-waveforms-for-long-sequences) above.

The estimate fields and failure reasons are the same as for RB, but the decay comes from a [joint fit of gg, ge, eg, and ee](../v2/two_qubit/rb_heralded/guide.md#read-the-figures).
`n_paired_seeds` counts the union of valid seeds across the four groups. **Analyze** shows diagnostics for all four groups. The recipe report lists only gg and ee.
The four diagnostic fields, in order, are `gg_reference_fit_quality`, `gg_interleaved_fit_quality`, `ee_reference_fit_quality`, and `ee_interleaved_fit_quality`.
The base `fit_quality` is null. The recipe saves after a completed Run even if analysis fails. It does not prompt for writeback.
