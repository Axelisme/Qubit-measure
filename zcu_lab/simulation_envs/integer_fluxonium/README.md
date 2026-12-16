# Integer-fluxonium environment

**Readers:** operator, lab-author, agent. Start the offline zero-flux environment and measure transition frequencies before preparing higher states.

This environment uses the Mencia 2024 Device D circuit inputs
EJ/EC/EL = 6.78/1.47/0.22 GHz, zero flux and a 20 mK qubit bath.
They are synthetic inputs, not laboratory calibration.
The model has one fluxonium, two charge-drive lines and one cavity readout line.
The single-fluxonium backend supports terminal readout and triggered mid-sequence
projective readout. Every read starts from vacuum. If the
[ADC warns about residual photons](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads), increase
`post_delay` to let the field decay. Residual fields do not affect simulated IQ
or qubit evolution. The simulator rejects untriggered cavity drives. The model has no
fast-flux route, coupler, mux or real hardware connection.

The startup loads `../profiles/qick_216_v2.yaml` with `program.load_soccfg`
and passes it as required `soccfg=`. The caller-owned shared YAML defines the
board's channel inventory. This environment uses generators 0–2, all v6,
and readout 0, a dyn readout on ADC "20".
Board clocks and channel types stay separate from the physical settings.

## Trusted startup and working copy

From the checkout root, create your local settings file:

```bash
cp zcu_lab/simulation_envs/integer_fluxonium/default.yaml zcu_lab/simulation_envs/integer_fluxonium/integer_fluxonium.yaml
```

Edit `integer_fluxonium.yaml`, then start a new measure GUI with this trusted
script through the normal launch interface:

```python
connect(launch="new", script="<checkout>/zcu_lab/simulation_envs/integer_fluxonium/startup.py")
```

Startup reads the working copy beside the script, independent of the shell cwd.
A missing working copy raises `FileNotFoundError` with its absolute path and a
copy command before creating an entry. Startup never falls back to `default.yaml`.
Restart the GUI to load settings changes. Existing working copies do not update
when the tracked template changes.

Startup creates or reopens `integer-fluxonium-demo/initial` under the selected
project's `result/` and `Database/` roots.
A new entry receives Q1, R1, a `flux_bias` current-source component and aliases
`qubit: Q1`, `resonator: $qubit.resonator`.
The schema-version-3 template leaves Q1.freq null and supplies no pulse library.
Existing entries retain edited parameters, library contents and aliases.
Partial entries, invalid templates and invalid settings raise errors rather
than switching environments. Older component documents need the explicit
[upgrade command](../../../docs/parameter-upgrades.md).

The script installs a simulated SoC and one fixed-unit DC FakeDevice using the
same lifecycle as single-fluxonium. It calls `env.start_warmup()` without
running an acquisition.
The script selects `max(1, (os.cpu_count() or 1) - 1)` workers through the shared
GUI startup policy. Eight CPUs select seven workers. Direct calls to the
single-fluxonium factory keep `workers=1`.
The script hands the SoC to the GUI with `release=environment.close` and moves
each registered driver out of the environment; it registers no `on_close`. At
shutdown the GUI uninstalls the SoC, which releases the backend, then closes
the registered drivers.

Use a separate project root for this environment. Do not mix synthetic results
with hardware results or reuse another environment's entry as calibration.
Neither GUI nor MCP should read simulator truth, internal populations or debug
captures. Use the acquired IQ and visible spectra as measurement evidence.

## Channels and units

| Route | Generator | Meaning |
| --- | ---: | --- |
| Readout | 0 | Cavity drive, ADC 0 |
| Pump | 1 | Full charge operator, 1 GHz/gain |
| Stokes | 2 | Full charge operator, 1 GHz/gain |

Q1.wiring.ch supplies the first drive channel. Enter the second channel explicitly
in experiments that need it. The shared qubit wiring schema is unchanged.
Generator 2 is not a fast-flux channel. Pulse routing rejects a generator absent
from the working settings' `drive_lines` before evolution. Add a named charge
line to those settings and restart before using a different channel.

Physical YAML uses GHz and ns. Experiment Forms use MHz and us.
Thus a 400 ns readout is 0.4 us. The readout reference settings are 7460 MHz,
gain 0.1, a constant 0.4 us waveform, 0.4 us acquisition and zero propagation
delay. Enter these settings explicitly or save a reviewed readout module in
R1.module.readout. The generic readout Form template has its own duration and
trigger margin; it does not load this environment's physical YAML.
Cavity coupling 0.10 GHz is distinct from charge-drive calibration 1 GHz/gain.

This is an example readout, not a library default. This environment seeds no
readout library module. A one-point `onetone/freq` Run at these settings did
not trigger the [dispersive photon-limit warning](../../../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit)
with the default physical settings.

## Transition spectroscopy

1. Open `twotone/freq` from New Tab. Q1.freq is null, so Frequency Start/Stop
   remain blank and Invalid. Enter an operator-chosen search window and review
   the probe, readout, averaging and timing settings. No transition frequency
   comes from the simulator model.
2. Keep Init Pulse at None. Find 0–1 from ground, refine the line and record its
   measured frequency. Search for 0–3 from ground in a separate scan.
   Keep each transition's calibration separate.
3. Calibrate π03 using the existing Rabi amplitude or length experiment with
   the measured 0–3 carrier. Store the reviewed pulse in the library, or retain
   its frequency, gain, waveform and channel for inline entry.
4. In `twotone/freq`, change Init Pulse from None to that library pulse or Inline.
   Enter the calibrated π03 values. Keep its carrier fixed and sweep Probe Pulse
   to find 3–2 after preparation. Run plays reset, π03, swept probe, then readout.
   Init Pulse None preserves the original ground-state sequence.
5. Use measured 0–3 and 3–2 carriers for Pump and Stokes in subsequent experiments.
   Do not Apply those fits to Q1.freq as though they were the 0–1 transition.
   For a Raman center, use spectroscopy to estimate the 0–2 splitting rather
   than reading the model spectrum.

The [spectroscopy guide](../../v2/twotone/freq/guide.md) explains fitting and
writeback. After editing source parameters or library slots, Defaults recaptures
them and may replace unsaved Form inputs. Refresh preserves authored inputs.
A visible Form is not proof of a valid cfg or a calibrated preparation.

## Experiments and MCP

New Tab exposes the reference, three independent STIRAP scans and Raman:

- [Qutrit population guide](../../v2/singleshot/qutrit_population/guide.md): acquire
  g/e/f references, analyze them and Apply the centroid3 readout calibration.
- [STIRAP delay](../../v2/twotone/stirap/delay/guide.md): scan Stokes lead in us.
- [STIRAP amplitude](../../v2/twotone/stirap/amplitude/guide.md): scan independent
  Pump × Stokes signed gains in one program with two hardware sweeps.
- [STIRAP detuning](../../v2/twotone/stirap/detuning/guide.md): scan independent
  Pump × Stokes carrier offsets in MHz with two hardware sweeps.
- [Raman guide](../../v2/twotone/raman_gf/guide.md): scan a single carrier's
  two-photon frequency, area or both using a sampled envelope.

Each STIRAP Form lets Pump and Stokes independently select gauss, cosine, drag
or arb waveforms. Each waveform supplies its own duration.

Complete spectroscopy in the order above before entering their carriers.
Apply the acquired reference readout, then open the STIRAP/Raman tab or choose Defaults there so the
next Run captures it. Run requires centroid3. Analyze only uses that Run's
saved calibration. A saved scan with valid cfg and counts can show classified
fractions even without a usable matrix. Missing Run inputs stay Invalid.

MCP provides `stirap_delay`, `stirap_amplitude`, `stirap_detuning` and
`raman_gf`, each with Run, Analyze and Save. Each STIRAP recipe opens its own
adapter and Form. There are no separate diagnostic tools or qutrit-reference
recipe. These recipes do not tune controls or propose writeback.
Restart the MCP server after changing recipe declarations and inspect
`tools/list`; GUI Reload does not update that process.
Use `recipe_guide(adapter="twotone/stirap/delay")`,
`recipe_guide(adapter="twotone/stirap/amplitude")`,
`recipe_guide(adapter="twotone/stirap/detuning")` or
`recipe_guide(adapter="twotone/raman_gf")` to read the corresponding guide.
The retired combined STIRAP experiment's runs are not migrated or loadable.

## Numerical scope

The default basis is oscillator cutoff 80 with 20 retained DC eigenstates.
Raman's full-drive comparison required this increase from 15 levels.
The new default passed the five independent-seed reference readout checks
and bounded STIRAP acquisition, endpoint and sampled-peak regressions.
The historical seven reference-only basis checks used 80/15 against a finite
100/25 reference. They are not a new whole-grid validation at 80/20.
Separate STIRAP characterization records acquired preparation-label transfer,
amplitude response and basis comparisons at fixed seed and controls.
The [field guide](field-guide.md) records those values and thresholds.
It keeps the acquired-IQ results separate from lab-author-only environment
oracle comparisons of basis size, full drive and finite-time level-3 samples.
Operators, GUI and MCP use acquired IQ, never those oracle populations.

The STIRAP evidence applies only to its recorded working points, controls,
seeds, times and numerical budgets. It does not establish convergence over
an entire scan grid, at stronger drives or for Raman, and it does not measure
experimental gate fidelity. The field guide separately records Raman's
12-point acquired-IQ and full-drive numerical limits, plus single-point
80/15 and 80/20 acquisition wall times. Existing working YAML files do not
inherit a changed template; review their basis and restart after editing.
The fixed circuit's synthetic f03 is about 7.24 GHz rather than the literature's
6.86 GHz. Do not retune the circuit to match that number, and do not copy it
into a Form or entry as calibration.
