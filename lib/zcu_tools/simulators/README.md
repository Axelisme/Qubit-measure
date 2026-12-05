# Physical simulator models

**Last updated:** 2026-12-04, standalone environments and startup source logging

**Readers:** framework-dev, lab-author, agent. Build and own offline environments. Locate model configuration and numerics.

[ADR-0072](../../../docs/adr/0072-module-boundaries.md) defines model placement and framework dependencies.
[ADR-0078](../../../docs/adr/0078-evolution-module-boundary.md) governs evolution integration and preparation lifetimes.
[ADR-0084](../../../docs/adr/0084-simulation-integer-time-base.md) defines integer request times.

`simulators` composes framework mechanisms into three physical environments.
Each model owns its topology, YAML schema and environment assembly.
Import the builder from its `environment` package and the YAML loader from `config`:

```python
from zcu_tools.program import load_soccfg
from zcu_tools.simulators.ftf.config import load_ftf
from zcu_tools.simulators.ftf.environment import ftf

settings = load_ftf(model_path)
environment = ftf(settings, soccfg=load_soccfg(board_path))
```

The caller supplies separate model and board YAML paths. `load_soccfg` reads the board
without creating a SoC or selecting a model. A caller that already has a decoded
mapping can use `program.build_soccfg` instead.
Model YAML explicitly supplies RNG seeds, bath occupations, projection weight floors and
existing numerical controls. A null root seed chooses once at startup; a null
bath occupation uses the circuit temperature. Every receiver supplies background
period and pivot, even when zero depth and slope disable the effect.
Off/identity defaults remain optional. Missing required fields report dotted paths.
| Model | Configuration | Environment | Model numerics |
| --- | --- | --- | --- |
| FTF | [config](ftf/config/README.md) | [environment](ftf/environment/README.md) | [physics](ftf/physics/README.md) |
| Single fluxonium | [config](single_fluxonium/config/README.md) | [environment](single_fluxonium/environment/README.md) | Reuses `simulate.fluxonium` |
| Six fluxonium | [config](six_fluxonium/config/README.md) | [environment](six_fluxonium/environment/README.md) | Composes six independent single sources |

Model roots do not load environments. Configuration can be imported without loading runtime composition.
There are no compatibility imports at the former `experiment`, `resources` or `simulate.ftf` locations.

## Framework boundary

`simulate` retains evolution, ADC sampling, baths, dephasing, numeric drift,
source-line response and component Hamiltonians. `simulators` owns the environment
bundle, white-noise factory, warmup and shared readout planning.
`resources.simulation_schema` and `resources.yaml` retain neutral records and YAML decoding.
`framework-no-simulators` forbids framework imports of `simulators`.
`simulator-environments-no-host` forbids `simulators` from importing Experiment or GUI.
C9 also checks top-level import cycles. C16 prevents models from importing lab definitions.

Startup scripts and caller-owned model YAML live in
[`zcu_lab/simulation_envs`](../../../zcu_lab/simulation_envs/README.md).
`startup.install_simulation_soc` runs the caller's install and source log in one
session-owner command. The caller supplies the logger and paths. Environment
factories never log GUI provenance. See [source handoff](../../../zcu_lab/simulation_envs/README.md#查核目前的模擬來源).

## Environment ownership

`SimulationEnvironment` carries `soc`, its matching `soccfg`, the `devices`
manager and a description. Its `create_device(type_name, address)` retrieves an
explicitly addressed startup `FakeDevice` without resetting its value. It rejects
unknown types and addresses. The environment keeps address metadata, not a second
instance registry. Anonymous devices have no reconnect identity.

Reuse the bundle for later acquisitions, including across Notebook cells.
Acquisition does not close the backend. After all acquisitions finish, call
`environment.close()` to wait for any startup preparation and release the backend.
This does not cancel acquisition or close devices. Do not start another acquisition
on the closed environment. Close is a no-op for white noise, which has no backend
resources to release.

Standalone callers also close the device manager. In scripts, put the device
cleanup in a `finally` block so it runs if the backend cleanup raises:

```python
try:
    environment.close()
finally:
    environment.devices.close_all_devices()
```

GUI startup closes the backend and any devices it did not transfer. The GUI closes
devices it accepted. Builders remain responsible for cleanup before they return.

`zcu_tools.simulators.environment.white_noise(soccfg, *, std_adc, seed, routes)`
uses independent Gaussian I/Q samples with standard deviation `std_adc` in ADC units.
Routes are `(generator, ADC)` pairs or `"all"`. Use an integer seed to replay the
same acquisition sequence, or `None` to choose a random root once. This factory
binds `simulate.white_noise` to Program's acquisition formats and models no pulse response.
See the [white-noise example](../../../zcu_lab/simulation_envs/white_noise/README.md).

`zcu_tools.simulators.environment.load_environment(path)` runs a trusted Python file
and calls its zero-argument `build_environment()` once. It requires a returned
`SimulationEnvironment`. It neither discovers files nor sandboxes the builder.

## Shared readout planning

`readout_plan.py` owns shared QICK drive/readout waveform conversion without
settings or circuit physics. `drive_track` converts compiled start and duration
ticks separately, so identical duration ticks give identical durations at any
onset. The track ends at `start_ns + duration_ns`, which can differ by one ulp
from converting the absolute end tick. The readout planner converts absolute
start and end ticks separately. Neither path resnaps to 2 ns. All three
environments share this timing, carrier-phase and envelope contract.
See [ADR-0084](../../../docs/adr/0084-simulation-integer-time-base.md#時間契約).
`classify_readout` separates terminal blocks, triggered nonterminal projective
reads and untriggered cavity drives at each point. Projective reads group the
coherent tones and bound receiver triggers at one projection time. The planner
uses the ADC conversion to subtract the receiver's flight time from the window
endpoints without moving the sample grid. A block's pairing interval starts at
emission and includes ringdown until the next block starts or the point ends.
The planner records each window's intersecting blocks separately. The last
intersection sets its owner. At one point, windows with the same ADC and owner
share one event and one pulse history: the union of their intersecting blocks,
once per block. An earlier member pulse can leave a field in a later window that
does not intersect that pulse's block. Membership never comes from another ADC
or owner. ADCs observing the same event share the CTMC path, not pulse lists or
receiver noise.

A window entirely before the first block produces only its receiver baseline.
It uses an existing event without field grids for that ADC at that point.
Across points the planner first fills the per-event grid counts set by field
windows. Remaining baseline grids use an event with no field grids at any point,
preferring terminal. The planner neither mixes baseline and field grids nor adds
a projection. It rejects an unrepresentable placement with the ADC, trigger and
reason.
`ReadoutPartition.terminal_pulses` retains terminal tones even when no ADC observes
them. Projective block counts and each ADC's per-event grid counts must match
across points.
`read_event_contents` detaches each trigger's matched pulses and grid.
`readout_contents` detaches terminal pulses and ADC grids without pairing.
Callers can opt in to `allow_receiver_only` on `classify_readout` and
`readout_contents`. If the selected generator has no active pulses at any point,
classification returns no pulse blocks and contents retain the bound ADC grids
with empty pulses. Each point's first trigger supplies its endpoint. Missing
terminal pulses at only some points still raise `ValueError`.
Both content functions pass each trigger's demodulation frequency and phase to
its sample grid. `logical_event_contents` retains chronological physical events
and each grid's original channel-local trigger column. `map_readout_events` localizes phases,
expands point/event contents and supplies the per-content output permutation.
Single and FTF share this mapping; six uses single's preparation interface.
The shared planner converts common-origin carrier phases to pulse-local phases. Environment planners supply
`ReadoutDrive` calibration and retain responsibility for receiver binding,
physical models, evolution and sampling.

Before evolution or sampling, each environment also requires equal projective
counts and per-ADC/event grid counts across templates in one numeric preparation.
Conflicts name the templates and layouts. Six applies this rule per routed
physical source, not across independent cavities. Single's public `preflight`
validates a cavity's complete ADC observation set; `prepare_readouts` builds one
shared projection chain. Six preflights all routed sources before preparing any.
All ADCs retain the same logical-event axis, using empty grids for events they
do not observe. No ADC must observe terminal, but each must observe some event.

Environment runtimes apply rank-1 DC energy projections at the start of each
triggered nonterminal readout block. FTF resets the cavity field to vacuum at
each projection and continues each DC state whose probability meets the floor
once per point and layer. ADC samples one chain per shot for raw
and trace, keeping herald and terminal reads paired. Compact integrated bins
encode per-event state counts, not a physical joint across events. Program uses
single-shot IQ for masks, classification and reducers when those require shots.
ADC CTMC jumps during herald affect IQ only, not later density evolution. The
projective model excludes MIST, IQ-clustered projection and data-dependent
feedback for active reset.
Pruning thresholds and diagnostics belong to the
[single](single_fluxonium/environment/README.md#complete-timelines),
[six](six_fluxonium/environment/README.md#routing-and-acquisition) and
[FTF](ftf/environment/README.md#cavity-drives) settings/runtime contracts.
Templates without projective reads retain their existing raw, integrated and
decimated outputs.

## Acquire telemetry

`simulators.telemetry` owns `RoutingTelemetry`, `TelemetrySettings` and the shared
acquire-summary types. FTF, single and six use this writer. It writes one main
row per admitted acquire, including numeric failures. Six aggregates all sources
and routed groups before writing; individual sources do not write rows.

Call `RoutingTelemetry(directory).write(summary, paths=paths)` once at the acquire
boundary. `AcquireTelemetry` supplies the fields through `capture_file`.
`RoutingRecord` adds the writer fields and encodes the stage measurements.

| Field | Meaning |
| --- | --- |
| `acquire_id` | Opaque identity for matching deferred work to this acquire. |
| `points` | Request grid size, excluding shots and rounds. |
| `rounds` | Captured attempts, including failed attempts. |
| `wall_s` | Admitted acquire wall seconds, including pacing and excluding telemetry I/O. |
| `compile_wall_s` | Compilation wall seconds from the binding's frozen `AcquireOutcome`. |
| `evolve_wall_s` | Sum of every `Engine.evolve` call's wall seconds across rounds and continuations. |
| `readout_wall_s` | Sum of ADC/readout wall seconds, including preparation and integrated or decimated sampling. |
| `materialize_wall_s` | Wall seconds spent generating and detaching raw shots within the acquire, from `AcquireOutcome`. |
| `complete` | `true` when the acquire body and cleanup returned normally, including a partial Stop result. `false` when an exception escaped. |
| `extras` | Simulator-prefixed keys with JSON values, or `{}` when absent. |
| `capture_file` | Capture basename, or `null` when recording is off or publication fails. |
| `timestamp` | Writer-generated UTC ISO timestamp. |
| `commit` | Checkout revision supplied when the caller starts the capture, or `null` if not supplied. |
| `dirty` | Caller-supplied checkout modification flag, or `null` if not supplied. |
| `frontend_cpu_s` | Geometry and work-plan calling-thread CPU seconds. |
| `estimated_cost_unit` | `relative scheduling units`, the label for family scheduling costs. |
| `families` | Engine family names mapped to merged routing counters, CPU seconds and optional OpenCL detection error. |

`wall_s` is always numeric. The four stage durations include elapsed time through
an exception and retain measured zeros. For stages never entered, pass `None` in
`AcquireTelemetry`. The writer records `null` if `complete=false` and `0.0` if
`complete=true` because that stage was not needed. `complete` comes from the binding
and does not mean every requested round ran. FTF measures cavity-memory spans and
projective continuations. Single and six also include projective prefixes and
continuations. Unmeasured parts of `wall_s` include environment preparation,
pacing and host shot processing.

When a later getter produces retained raw shots and returns successfully, the
same writer appends a separate JSONL record:

```json
{"event":"materialize","acquire_id":"opaque-acquire-id","materialize_wall_s":0.25,"timestamp":"2026-11-21T10:15:00+00:00","commit":null,"dirty":null}
```

Match it to the original acquire by `acquire_id`. The supplemental duration
is outside that acquire's `wall_s`. It does not count as another acquire and
cannot change the original row or completion status. A failed getter or an
access to cached shots appends nothing. The same retention budget
applies to both record kinds; the matching acquire row can be absent if pruned.
Older acquire rows may have neither `acquire_id` nor `materialize_wall_s`.

Use extras keys such as `ftf.projection_continued_states`; the prefix names the simulator's
extension, not a row identity. Required extras keys are indexed directly by their
consumer. The writer projects only declared fields and never modifies the caller's
summary. It stores no numerical inputs or simulator identity.
Each family entry contains `rows`, `duration_ns`, `prepare_cpu_s`, `apply_cpu_s`,
`actual_cpu_s`, `cache_hits`, `rejected_rows`, `estimated_cost`, `estimated_cpu_s`,
`prepare_builds`, `admission_rows`, `opencl_rows` and `opencl_detection_error`.
These fields use the [Engine report's aggregation rules](../simulate/evolution/README.md#routing-telemetry).
The writer lists the fields explicitly so new Engine diagnostics do not add JSONL keys.
Acquire logs have no per-row method field and do not store the Engine's `dp54_rows`
or `dop853_rows` endpoint counts. Family CPU excludes ADC, sampling and routing
bookkeeping. It is not wall time.

`numerics.telemetry.enabled` defaults to true in all three environments.
Their default `numerics.telemetry.directory=null` selects the same project-root
`.sim_telemetry` directory. Set `commit` and `dirty` on `TelemetrySettings` at
capture startup to copy those values to every main and supplemental row. The
writer does not query Git. To analyze environments separately, set a different
`telemetry.directory` under each environment's `numerics`, then run the analyzer
once per directory. Passing multiple directories to one invocation merges them
into one report. No path, filename, family or backend version identifies a row's
simulator.

Files use UTC dates in `routing-YYYYMMDD.jsonl`. Before appending, the writer deletes
oldest owned files by modification time, breaking ties by filename, until the new
line fits within the 50 MiB directory budget. It may remove and recreate today's
file. It leaves unrelated files alone and does not write a line larger than the
budget. Each writer instance serializes its writes. Filesystem or serialization
failure emits at most one `RuntimeWarning` per instance and never changes the
acquire result, even when warnings are configured as errors.

The [routing analyzer](../../../tools/README.md#routing-telemetry-analysis) reports
wall totals under `normal_return`, `raised` and `unknown`, using only `complete`.
Missing or null `complete` is unknown. Missing or null wall fields are unmeasured.
Only rows with numeric `wall_s` and all three numeric stages contribute wall totals
and the remainder, including unknown rows. Each observed group reports `included`
and `excluded`; their sum across groups equals `records`. Absent groups mean zero
rows. Every valid main row contributes family statistics, even if wall times are
unmeasured. Supplemental records contribute neither acquire counts nor family
statistics. Non-null `complete`
must be a JSON boolean. Non-null wall fields must be JSON numbers, not booleans or
numeric strings. Wrong types skip the entire row, including its family counters,
and produce a file/line warning and a `skipped` count.

## Debug capture

Set `numerics.debug_capture: true` in FTF, single or six settings to record
Engine inputs and actual routes. The default is false. Six's top-level switch
owns one buffer for all six sources; nested qubit switches do not publish files.
One admitted acquire creates one buffer and passes it to every evolve.
After return or failure, on_end publishes one manifest before building telemetry.
A compile failure publishes a manifest with no Engine inputs. Readiness or on_begin failure
does not call on_end and leaves no capture. A later acquire failure does not
change the complete flag of an earlier successful evolve.

Recording works with `numerics.telemetry.enabled: false` and writes no JSONL row
in that mode. Otherwise the row's `capture_file` contains the successful
manifest basename. Off and failed publication both produce null. Older rows
without the key have no associated capture; the routing analyzer does not use it.
The binding has already measured `wall_s` before either writer runs.

Use `zcu_tools.simulate.evolution.capture_directory()` to locate files.
It returns `<user-cache-root>/simulator-debug/v3`, shared across worktrees and
tasks using the same physical codec. `ZCU_TOOLS_CACHE_DIR` overrides the shared root with a non-empty absolute
path. The [capture writer](../simulate/evolution/README.md#capture-persistence)
defines atomic publication, codec failures and retention.

Open the gzip JSON manifest. Its `inputs` list holds frozen Engine inputs,
actual families and candidate decisions. The [capture inspector](../../../tools/README.md#simulator-capture-inspection)
summarizes those routes and matches the telemetry row by `capture_file`.
FTF and single also write a top-level `metadata` object:

- `rounds`: attempted rounds in order, including failed execution after a
  successful snapshot. Each entry has its zero-based `index`, `dc_values`
  by source name in the units declared in the settings, and `model_identity`.
- `effective_settings`: the settings captured for each observed round
  `model_identity`. Direct FTF callers can supply detached round snapshots. If
  the capture did not observe a round's identity, `rounds` still lists the round
  but `effective_settings` has no entry for it. Drift-enabled settings contain
  the sampled losses and `drift: null`. Changes after the final round do not appear.
- `admission_settings`: the effective settings at admission if the outcome has
  no round snapshots, such as after a compile failure. In that case
  `effective_settings` is empty. Otherwise `admission_settings` is null.
- `sampling`: the actual `root_seed` and acquire `sequence` from the request.
  A null configured seed still produces a root seed. `sampling` is null
  if the outcome has no round snapshots.
- `complete`: acquire return status, distinct from each evolve's status.
  A normal partial Stop is true; an escaping exception is false.

For FTF projective continuation, [FTF capture metadata](ftf/environment/README.md#debug-capture)
links Engine rows to their round, original point, span, source event and DC energy state.
Captures contain numerical inputs and model settings. Keep them out of ordinary Run metadata and Git.

## Test owners

`tests/simulators/<model>/config/` owns YAML validation.
`tests/simulators/<model>/environment/` owns public planning and acquisition behavior.
`tests/simulators/ftf/physics/` owns joint-model physics and its simulation marker.
`tests/simulators/test_telemetry.py` owns shared summary serialization, file rotation
and warning isolation. `tests/simulators/test_capture.py` owns the shared capture
lifecycle through public acquire with non-evolving Engine collaborators.
Writer/codec publication belongs to `tests/simulate/evolution/test_capture_writer.py`.
FTF telemetry integration stays with the FTF environment tests.
Generic engine, ADC, bath and source-line tests stay with their framework owners.
