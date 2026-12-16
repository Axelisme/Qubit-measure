# Six-fluxonium demo

**Readers:** operator, lab-author, agent. Start six independent fluxonium models and prepare mux measurements without hardware.

For existing entries, move resonator and mux-group `ext.time_of_fly` to top-level `time_of_fly`. The loader does not migrate it.

This environment has six uncoupled fluxonium qubits, seven DC current sources
and six readout cavities. Each qubit has its own microwave line and local
`Qn_bias` source. Changing a local current changes only that qubit's flux.
Changing `coil_bias` changes all six. Each qubit has separate local and coil
current offsets and periods.
There are no fast-flux lines. One mux generator drives all six readout tones.
A separate pulse generator and ADC handle single-tone scans. The environment
has no coupler, qubit-qubit interaction or crosstalk matrix.

Startup loads [`../profiles/qick_216_v2.yaml`](../profiles/qick_216_v2.yaml)
through `PROFILE_PATH`, builds it with `program.load_soccfg` and passes it as
required `soccfg=`. This shared board YAML follows the port types in
`bitfiles/qick_216_v2.hwh`, not its channel count or numbering.
Q1 through Q6 use drive generators 1 through 6. Pulse readout uses gen0/ADC0;
mux readout uses gen7/ADC2..7 in Q1 through Q6 order.
All seven non-mux generators are v6. Drives need no int4 configuration or extra
`mixer_freq`; `MG123456` retains its existing 7250 MHz mux mixer setting.
Board clocks and channel types stay separate from the physical settings.

`default.yaml` is the tracked physical-settings template. Each user edits
`six_fluxonium.yaml`, an untracked working copy beside the startup script.
`entry-template.yaml` holds working components, wiring and aliases. Neither
the physical settings nor the entry template supplies calibrated pulses or a
module library. The [settings guide](field-guide.md) records units and model limits.

The template background multiplies 68/44/308/52.6 MHz waves with respective
depths 0.088/0.066/0.044/0.043, 2% complex RMS roughness, a -4 dB/GHz slope
and a 3.7 GHz low-frequency edge. Existing working
copies do not update automatically. Copy the template's `background.extra_ripples`,
`roughness` and `band_edges` into each receiver in your working YAML, update the
legacy ripple/slope values too, then restart the environment. `roughness.seed`
fixes the line shape independently of the measurement-noise `numerics.seed`.
See the [ADC background contract](../../../lib/zcu_tools/simulate/adc/README.md)
for field definitions and reproducibility limits.

Top-level `numerics.routing_cache_bytes` assigns 4 MiB of routing facts across
six sources, divided equally and rounded down. Engine preparations live within
one evolve. Single sources retain loss-independent structure and complete
preparations under their own lifetime rules. This allowance is not an RSS cap.
Remove `prepare_cache_bytes`, `result_memo_bytes` and `adc_cache_bytes` from
existing working YAML copies before restart. The loader rejects retired fields.
The [cache budget measurements](field-guide.md#cache-budget-measurements)
and [768 MiB recheck](field-guide.md#768-mib-prepare-recheck) describe the earlier
design. They do not measure this removal.

At fixed flux, `slow_envelope` specializes in single constant tones with a
carrier magnitude below 30 MHz. Nonzero carriers use full-Hamiltonian midpoint
exponentials with bath half-steps. At dissipative DC, it uses an exact constant
Lindblad generator and dispatch compares its cost with the direct `dop853`
solver, which is also the low-carrier fallback. The top-level
`numerics.slow_envelope_segments_per_period` sets the base grid for all six qubits.
The default is 20 base subdivisions per period. The kernel can use finer steps
for drive curvature and common-bath transfer. The [field guide](field-guide.md#low-frequency-drive-evolution)
records the older population calibration and its limits.

## Physical model and single-fluxonium consistency

`SixFluxoniumSource` delegates each cavity to `SingleFluxoniumSource`.
Both environments use `SingleFluxoniumModel`. It includes Purcell rates
between retained levels with detailed balance, while preserving the previous
0↔1 pair total. The model also supplies capacitive, inductive and quasiparticle
loss, flux 1/f and photon dephasing, secular evolution, and ADC readout.
Q1 has the same physical parameters as single_fluxonium. With matched settings,
its downward Purcell rate at reduced flux 0.5 is the same in both environments.

The differences are in the multi-qubit setup, not a separate physics model.
Q2 through Q6 have their own EJ, EC, EL, resonator frequencies and zero-current
flux. Each qubit receives coil and local DC contributions. There is no fast-flux
`flux_line`; cavity routing and derived RNG streams account for multiple qubits.
These differences do not change the shared physics used to validate coherence
strategies that do not use fast flux.

Before comparing runs, align physical constants in the two YAML working copies.
Both templates use g = 30 MHz, κ = 1.1 MHz and `thermal_occupation: 0`.
Those values do not define the validation range; edit the working copies for
the comparison rather than changing the tracked templates.

## Trusted startup

On first use, copy the tracked template from the checkout root:

```bash
cp zcu_lab/simulation_envs/six_fluxonium/default.yaml zcu_lab/simulation_envs/six_fluxonium/six_fluxonium.yaml
```

Startup reads `six_fluxonium.yaml` beside the script, not `default.yaml`.
If the working copy is missing, startup raises `FileNotFoundError` before
creating an entry. The error names the absolute path and gives the copy command.
It does not fall back to the template. Edit the working copy for local settings;
restart the GUI to load those changes.

Launch the measure GUI with this trusted script:

```bash
uv run --directory . --no-sync -- python -m apps.measure \
  --script zcu_lab/simulation_envs/six_fluxonium/startup.py
```

On Windows, pass the same `--script` argument to [`run_measure_gui.bat`](../../../scripts/README.md#gui-與板端-server).

For an agent's offline acceptance run, set `QT_QPA_PLATFORM=offscreen` before
launch. Use
`--no-control` to disable the remote socket when no MCP session is needed.
Pass `--project-root <existing-directory>` and set `ZCU_TOOLS_CACHE_DIR` to a
separate absolute cache path to avoid reopening another session's entry or
layout. These options do not authorize hardware access.
MCP can select the same script when it launches a new GUI:

```python
connect(launch="new", script="<checkout>/zcu_lab/simulation_envs/six_fluxonium/startup.py")
```

The script creates or reopens `six-fluxonium-demo/initial`. On first use it seeds
Q1 through Q6, R1 through R6, local current-source components `Q1_bias` through
`Q6_bias`, shared `coil_bias` and the `MG123456` mux group. Each Qi references
Ri and its own `Qi_bias`. The group references `coil_bias`. Aliases bind `mux`
to `MG123456`, `qubit` to `Q1` and `resonator` to `$qubit.resonator`.
Scalar flux forms read `$qubit.flux_dev` on Open/Defaults without a device alias.
The template uses `schema_version: 3`. Each qubit owns `flux.offset` in Phi0
and `flux.period.Qn_bias` / `flux.period.coil_bias` in A/Phi0.
Component offset is `-local_offset/local_period - coil_offset/coil_period`,
using the physical current offsets from the environment YAML. For Q1 it is 0.5.
These physical YAML input fields remain current offsets in A, not component
flux offsets. Missing device values contribute zero without deleting periods.
These simulated-truth values are not measurement results. Resonators seed total
linewidth 1.1 MHz and pulse-route flight time 0.4 us from their physical settings.
Measurement fluxdep writeback proposes the scanned device's signed period and
the scanned qubit's offset, such as `Q1.flux.period.coil_bias` and
`Q1.flux.offset`. You can accept each item independently.
It appends a raw-fit record with the Run's original frame.
Existing v1 entries require the explicit [upgrade command](../../../docs/parameter-upgrades.md).
Startup never upgrades saved entries.

The script installs a mock SoC and seven DC FakeDevices with fixed unit A. It reads files
beside the script rather than relative to the shell cwd. It calls `env.start_warmup()`
without running an acquisition or accessing hardware. The script uses the shared GUI policy,
`max(1, (os.cpu_count() or 1) - 1)` workers. Eight CPUs select seven workers.
Each cavity has its own Engine, but sources prepare one after another, so the
worker width is not multiplied by six. Direct factory calls keep `workers=1`. Existing entries keep their edited
components and aliases. To apply a changed template, use a new project root or
remove the demo directory under `result/` after saving any work you need.
Save outputs under `Database/` are independent; preserve or archive them before
reusing the demo name. Missing files, invalid settings and incomplete entries raise errors.
The script does not fall back to another environment.

The script hands the SoC to the GUI with `release=environment.close` and moves
each registered driver out of the environment; it registers no `on_close`. At
shutdown the GUI uninstalls the SoC, which releases the backend, then closes
the registered drivers.

## Migrate existing working copies and entries

Startup does not rewrite `six_fluxonium.yaml` or existing `six-fluxonium-demo`
entries. Back up your working copy and saved entry before changing them.

In your working YAML, set `mux_gen_ch: 7`, `pulse_gen_ch: 0` and
`pulse_ro_ch: 0`. Set every qubit's `readout.drive.gen_ch` to 7 and set
`readout.adc.ro_ch` to 2 through 7 for Q1 through Q6. Keep drive generators
1 through 6. Preserve physical parameters, backgrounds, seeds and local edits.

For an existing entry, set each R1 through R6 `wiring.ch` and `wiring.ro_ch`
to 0. Set `MG123456.wiring.gen_ch` to 7 and `wiring.ro_ch` to
`[2, 3, 4, 5, 6, 7]` in resonator order. Keep Q1 through Q6 drive wiring at
1 through 6 and preserve the group's mux mixer setting.
Review saved readout modules, pulse modules and form inputs for explicit old
channel IDs. Update pulse routes to gen0/ADC0 and mux routes to gen7/ADC2..7;
do not add a drive mixer setting. Restart to load the working YAML, then reopen
or choose Defaults before Run. A new project root can seed a fresh entry from
`entry-template.yaml`, but it does not migrate saved calibrations or modules.
The loader has no old-board fallback.

## First measurements

Open `onetone/range_find` and scan 6900 to 7600 MHz with 300 points to locate
six resonator dips.
The scalar resonator alias supplies pulse generator 0 and ADC 0. All six
resonators share that pulse route. The mux group instead uses generator 7 and
ADCs 2 through 7. Do not copy the pulse route into a mux readout module.
Both routes assign each frequency to the nearest bare cavity; an exact tie
between cavities raises an error. Choose a grid that avoids those midpoints.
Use the measured centers to prepare `mux/onetone`, then review its readout
module and writeback proposals. The mux group has no readout module slot until
you create or accept one. Missing-slot forms use group wiring for the generator
and ADCs when known; this does not supply a complete calibrated readout.
Documents may keep `wiring: {}`. When group `ro_ch` is unknown, each tone ADC
stays blank and required in the form before Run.

Qubit `freq` starts at null. Measure each transition before supplying frequencies
for `mux/twotone_spectrum` or calibrated excitation for `mux/t1`. Changing alias
`qubit` changes the scalar target, not the mux group's ordered six-qubit mapping.
Changing the scalar form's selected local-source current affects that qubit only. The mux group's
`coil_bias` affects every qubit. Each circuit's reduced flux equals
`(I_coil - coil_offset)/coil_period + (I_local - offset)/period`, with all
currents, offsets and periods in A. The [settings guide](field-guide.md#dc-and-control-units)
lists both sets of physical coefficients. The lines have no crosstalk.
Reopen or choose Defaults after changing its source values or aliases.
Do not treat the physical YAML's parameters as a measured calibration.

The template intentionally leaves calibration-dependent inputs incomplete.
For `range_find`, supply the absolute frequency sweep, readout waveform length
and trigger offset. The initial trigger expression has no measured
`resonator.time_of_fly` to read. Blank mux readout seeds its mixer from
`$mux.mixer_freq`, 7250 MHz in this template. Missing or null mixer stays required
and blank, independently of tone frequencies and kappa.
The group's `time_of_fly: 0.4` us corresponds to the receivers' 400 ns delay.
For `mux/onetone`, trigger starts at `$mux.time_of_fly + 5/(2π·min κ)`;
the ADC window starts at 1.0 us and pulse length at trigger plus that window.
Missing group TOF or any kappa leaves trigger and pulse length required and blank.
Other mux forms still need pulse length and ADC window. Review all six tones
and timing before Run. A readout slot keeps its mixer and existing timing rules.

This environment has no library default for readout. The Colab offscreen GUI
example ran at `8a4e14b4a` with `python measure.py six_fluxonium <output>`.
It ran `mux/onetone` for one point, 100 reps and one round with `default.yaml`.
The mixer was 7250 MHz, the offset was zero, and the tones were 7000–7500 MHz
in 100 MHz steps at gain 0.1 per tone. The ADC window was 1 µs after a trigger
offset of 0.4 µs plus five lifetimes of the narrowest cavity. The
[dispersive photon-limit warning](../../../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit)
identified level 0 of Q3 (157 photons, limit 40.9) and Q6 (133 photons, limit
26.9). No other cavity warned. At the same frequencies and settings,
set the corresponding gains to 0.051 and 0.0449 or lower, respectively.

A qubit experiment also needs valid inputs for every tone, including tones
excluded from Participants. Inspect form diagnostics before Run.

The [walkthrough settings and timings](field-guide.md#acceptance-timings) give
one acquired offscreen example. Its 64-rep qubit pilot was too noisy to establish
a response; the accepted qubit Runs used 16384 reps. Start with a short scan,
then choose averaging from the observed contrast and scatter. A finite curve
or nonzero span alone is not a calibration result.

Both the pulse and mux routes support mid-sequence projective readout. Each
mid-sequence readout block requires a matching ADC trigger. The request still
requires a terminal readout tone. The environment rejects untriggered cavity
drives before evolution. Each read starts from vacuum. If the
[ADC warns about residual photons](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads), increase
`post_delay` to let the field decay. Residual fields do not affect simulated IQ
or qubit evolution. Check the remaining constraints in the
[environment's routing and acquisition contract](../../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md#routing-and-acquisition).
The six cavities do not form a joint radiatively coupled readout model. This
environment cannot validate coupled-qubit gates or shared-line collective
cavity effects.
