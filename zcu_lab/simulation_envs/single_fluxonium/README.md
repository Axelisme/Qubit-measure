# Single-fluxonium demo

**Readers:** operator, lab-author. Start an offline single-fluxonium environment and supply a one-point twotone input.

This environment has one fluxonium, one DC source, one microwave line,
one fast-flux line and one readout cavity. It has no coupler, second qubit or mux.
The startup loads `../profiles/qick_216_v2.yaml` with `program.load_soccfg`
and passes it as required `soccfg=`. The caller-owned shared YAML defines the
board's channel inventory. This environment uses generators 0–2, all v6,
and readout 0, a dyn readout on ADC "20".
Board clocks and channel types stay separate from the physical settings.

`default.yaml` is the tracked physical-settings template. Each user edits
`single_fluxonium.yaml`, an untracked working copy beside the startup script.
`entry-template.yaml` contains working components, wiring and aliases. Neither
the physical settings nor the entry template supplies a calibrated pulse library.

The template background multiplies 68/44/308/52.6 MHz waves with respective
depths 0.088/0.066/0.044/0.043, 2% complex RMS roughness, a -4 dB/GHz slope
and a 3.7 GHz low-frequency edge. Existing working
copies do not update automatically. Copy the template's `background.extra_ripples`,
`roughness` and `band_edges` into each receiver in your working YAML, update the
legacy ripple/slope values too, then restart the environment. `roughness.seed`
fixes the line shape independently of the measurement-noise `numerics.seed`.
See the [ADC background contract](../../../lib/zcu_tools/simulate/adc/README.md)
for field definitions and reproducibility limits.

## Trusted startup

On first use, copy the tracked template from the checkout root:

```bash
cp zcu_lab/simulation_envs/single_fluxonium/default.yaml zcu_lab/simulation_envs/single_fluxonium/single_fluxonium.yaml
```

Startup reads `single_fluxonium.yaml` beside the script, not `default.yaml`.
If the working copy is missing, startup raises `FileNotFoundError` before
creating an entry. The error names the absolute path and gives the copy command.
It does not fall back to the template. Edit the working copy for local settings;
restart the GUI to load those changes.

Use this trusted script with the measure GUI's normal launch interface:

```python
connect(launch="new", script="<checkout>/zcu_lab/simulation_envs/single_fluxonium/startup.py")
```

`startup.py` creates or reopens `single-fluxonium-demo/initial`. It installs the
mock SoC and one fixed-unit DC FakeDevice through normal startup facets.
It reads adjacent files, not files relative to the shell cwd. No acquisition,
numeric warmup or real hardware access occurs during startup.
The script selects `max(1, (os.cpu_count() or 1) - 1)` workers through the shared
GUI startup policy. Eight CPUs select seven workers. Direct factory calls keep
`workers=1`; evolution only parallelizes when there are multiple timelines.

A new entry contains Q1 as `qubit/fluxonium`, R1 as `resonator`, and `flux_bias`
as `device/current_source`. Q1 uses generators 1 and 2. R1 uses generator 0 and
ADC 0. Aliases are `qubit: Q1` and `resonator: $qubit.resonator`.
Flux forms read `$qubit.flux_dev` on Open/Defaults without a device alias.
The template seeds simulated-truth from `default.yaml`: Q1 has
`flux: {offset: 0.5, period: {flux_bias: 0.01}}`, with offset in Phi0 and period
in A/Phi0. The component template uses `schema_version: 3`.
Existing v1/v2 documents require the explicit [upgrade command](../../../docs/parameter-upgrades.md);
startup never upgrades saved entries. R1 has total linewidth 1.1 MHz and pulse-route flight
time 0.4 us. These values are not measurement results. This environment has
no mux route, global coil or readout amplifier component.
Existing entries keep their edited values and aliases.
Missing files, invalid settings, invalid templates and partial entries raise
instead of opening another environment. Read the startup error before retrying.

The script registers backend cleanup after acquisition drains. GUI registration
transfers each accepted driver to the GUI. Backend cleanup does not close those
drivers. Untransferred drivers remain the script's responsibility. Cleanup still
attempts devices after backend failure and preserves both failures.

## One-point twotone input

Open `twotone/freq`. The entry leaves Q1 frequency and linewidth uncalibrated.
For form initial guesses, set Q1.freq to 580 MHz and Q1.kappa to 5 MHz before
opening the tab, or supply all sweep values explicitly. These are starting
values, not a measured calibration. Supply this complete physical input:

```json
{
  "reps": 100,
  "rounds": 1,
  "relax_delay": 1.0,
  "modules": {
    "reset": null,
    "init_pulse": null,
    "qub_pulse": {
      "type": "pulse", "ch": 1, "nqz": 1,
      "freq": 580.0, "gain": 0.01,
      "waveform": {"style": "const", "length": 0.5}
    },
    "readout": {
      "type": "readout/pulse", "gen_ch": 0, "ro_ch": 0, "nqz": 1,
      "freq": 7000.0, "gain": 0.1,
      "waveform": {"style": "const", "length": 1.0},
      "ro_length": 1.0, "trig_offset": 0.4
    }
  },
  "sweep": {"freq": {"start": 580.0, "stop": 580.0, "expts": 1, "step": 0.0}}
}
```

Module lengths, trigger offset and relax delay use us. Frequencies use MHz.
The 0.4 us trigger offset includes the configured 400 ns receiver delay.
A one-point acquire produces one complex mean IQ value. It does not determine
a transition frequency or support fitting a spectral line. Use a small scan
for those conclusions. Startup assembly and a framework acquire probe do not
replace a separate GUI/MCP acceptance run.

## Readout limits

This environment has no library default for readout. The one-point
`twotone/freq` example above (7000 MHz, gain 0.1, a 1 µs pulse and a 1 µs ADC
window) did not trigger the [dispersive photon-limit warning](../../../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit)
with the default physical settings.

A nonterminal readout block with an ADC trigger causes one projective read at
its pulse start. The terminal readout block still ends evolution. An earlier
readout pulse without an ADC trigger raises ValueError before evolution.
Each read starts from vacuum. Residual fields do not affect simulated IQ or
qubit evolution. If the [ADC warns about residual photons](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads), increase
`post_delay` to let the field decay.
Each projective read splits the state into DC energy-basis outcomes. ADC CTMC
jumps during that read change its IQ only, not later evolution. See
[Complete timelines](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#complete-timelines)
for trigger binding and layout rules, and [field-guide.md](field-guide.md) for
basis, bath and line assumptions.

## Debug capture

Set `numerics.debug_capture: true` and acquire again to investigate a simulation.
Use [`capture_directory()`](../../../lib/zcu_tools/simulate/evolution/README.md#capture-persistence)
to find the new acquire's `capture-*.json.gz`. It records Engine inputs, actual
routing and per-round DC values. Use the round's
`model_identity` to look up its effective settings in `metadata.effective_settings`.
If telemetry is enabled, match the manifest basename to `capture_file` in
`routing-*.jsonl` for acquire timings and family totals.
See the [environment's debug capture guide](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#debug-capture).
Keep captures out of normal GUI/RPC metadata.
