# FTF environment composition

**讀者：** framework-dev、agent。FTF 環境的組裝接縫、數值接線與 acquisition 契約。

`ftf(configuration, *, soccfg, acquisition=None, workers=1, warmup=False, time_scale=None, history=None, families=None)`
builds the same `SimulationEnvironment` for GUI startup and Notebook callers. It creates fixed-unit V/A `FakeDevice` sources in one
`DeviceManager`, uses each source name as its explicit FakeDevice address,
applies initial values at environment construction and binds the caller's required
`soccfg`. The caller builds that board from independent YAML with `program.load_soccfg`.
The builder does not infer channel counts from wiring. `FTFSource` and
`plan_template` require the same acquisition profile for numeric PFB carrier selection. The returned manager owns cleanup. A
builder failure closes its resources and preserves both startup and close errors.
Startup, Notebook calls and caller-owned YAML setup belong to
[simulation environments](../../../../../zcu_lab/simulation_envs/README.md#ftf-startup-與-yaml-設定).
Field units and entry wiring belong to the [FTF field guide](../../../../../zcu_lab/simulation_envs/FTF/field-guide.md);
schema and validation belong to [FTF config](../config/README.md).

See the [simulator optimization index](../../../../../docs/simulator-attempts/INDEX.md) for attempts and historical measurements.

Pass `history=RoutingHistory()` from `zcu_tools.simulate.routing` to retain
caller-controlled routing history across acquires and model rebuilds. The source
borrows it and does not clear it on close. After acquires drain, `history.clear()`
forces the next acquire to solve again without resetting sampling streams,
simulated time or model caches. `families={"t4", "dop853"}` restricts every
span, including projective continuations. FTF passes this allowlist to
`routing.evolve` and `routing.reuse`, not to `Engine`. Unknown names raise at
construction. Routing never falls back outside the allowlist. If no allowed
candidate can run, acquire raises; a checked but executable accuracy refusal
can still run with a warning. Omitting both keywords keeps default routing and
source-owned history. The FTF factory does not expose per-segment instructions;
these controls do not belong in physical YAML or program cfg.

## Contents

- [Round pacing](#round-pacing)
- [Cooperative Stop](#cooperative-stop)
- [Debug capture](#debug-capture)
- [Routing telemetry](#routing-telemetry)
- [Numeric source](#numeric-source)
  - [Acquisition clock and loss drift](#acquisition-clock-and-loss-drift)
  - [Workers and engine budget](#workers-and-engine-budget)
  - [Physical facts and conditional readout](#physical-facts-and-conditional-readout)
- [Startup preparation](#startup-preparation)
- [Acquisition and numeric composition](#acquisition-and-numeric-composition)
  - [Dimension selection](#dimension-selection)
  - [Preparation reuse](#preparation-reuse)
  - [Control conversion](#control-conversion)
  - [Flux pulses](#flux-pulses)
  - [Cavity drives](#cavity-drives)
  - [Readout and sampling](#readout-and-sampling)
  - [Projective migration evidence](#projective-migration-evidence)
  - [Known approximations](#known-approximations)
  - [Physical applicability](#physical-applicability)

## Round pacing

Set `numerics.time_scale` in FTF's environment YAML. It is a finite nonnegative
multiplier for both acquisition modes and defaults to 1.0. Use zero to skip
waiting without disabling the [acquisition clock](#acquisition-clock-and-loss-drift).
The [Program binding's round pacing contract](../../../program/v2/simulation/README.md#round-pacing)
defines the wait budget and what integrated and decimated acquisition return
when Stop interrupts pacing.

Profiling overrides and the caller's board-loading example belong to
[environment setup](../../../../../zcu_lab/simulation_envs/README.md#關閉補等與-telemetry).

## Cooperative Stop

FTF checks Stop before building each projective transition layer and before
advancing each node in a span. An observed Stop cancels the preparation without
publishing a partial result.
[Evolution](../../../simulate/evolution/README.md#accuracy-failures-and-lifecycle)
checks during geometry and WorkPlan construction and at execution boundaries.
When the current integrated round requires raw shots, [ADC](../../../simulate/adc/README.md#projection-readout-and-sampling)
checks while sampling and before handing the shots back. The
[program adapter](../../../program/v2/simulation/README.md#numeric-contract-and-extension-points)
handles publication and retains completed rounds on Stop.

[ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md#ftf-stop-用合作式檢查點設計上-5-秒內)
sets five seconds as the design target between checks under normal parameters,
not a deadline or a gate. Waiting for startup warmup does not check Stop and
can take longer with empty caches. Cold raw sampling can also exceed the target
between the first event check and the first point-group check. A single-point
sample does not establish Stop latency for larger sweeps or more nodes.

## Debug capture

`numerics.debug_capture` defaults to false. Enable it to publish one frozen
Engine-input and route manifest after each admitted acquire, including failure.
Every evolve in that acquire shares the same buffer. Telemetry can remain off.
Open the `capture-*.json.gz` manifest to read `inputs` for Engine inputs and per-row
routes. In `metadata`, use a round's `model_identity` to look up its settings
in `effective_settings`. Each attempted round retains its DC values, even if
execution failed after its snapshot. If no snapshot was taken, read
`admission_settings` instead. `sampling` shows the actual seed and sequence
when a round snapshot exists.

FTF owns `metadata.ftf.projective_spans`. Look up an input record's Engine
`capture_id` to find the original C-order acquisition `point`, absolute
`span_ns`, software `round_index`, and zero-based source `event_index`.
The entry's `nodes` maps decimal-string Engine row IDs to DC energy-state
indices. Before the first projection, both the event index and the node's
state are `null`. The same row ID can appear in several spans and rounds,
so use the capture ID first. Recorded failed calls use the same lookup.
A reused preparation issues no new evolve and adds no entry.

When telemetry is enabled, use `capture_file` in `routing-*.jsonl` to match the
manifest to its acquire row. The row shows family totals, stage timings,
continued-state counts and identity weights. Capture writes run before summary
construction and outside binding's measured wall time.
See the [shared switch contract](../../README.md#debug-capture) for empty
captures, retention and the cache directory.

## Routing telemetry

`numerics.telemetry.enabled` defaults to **True**. Each admitted acquire writes
one main JSON line, including all software rounds and partial work after a failure.
`numerics.telemetry.directory` defaults to `null`, selecting
`<project root>/.sim_telemetry/routing-YYYYMMDD.jsonl`. Dates and timestamps use
UTC. Relative explicit directories resolve at environment startup. The GUI and
experiment acquisition calls need no changes.

YAML switches and `settings.with_telemetry(...)` setup belong to
[environment configuration](../../../../../zcu_lab/simulation_envs/README.md#關閉補等與-telemetry).

Each main line contains `timestamp`, `points` (request grid, excluding shots),
`rounds` (captured attempts), `wall_s` (admitted acquire time including pacing,
excluding telemetry I/O), `frontend_cpu_s` (geometry and WorkPlan calling-thread
CPU), `estimated_cost_unit` and `families`. Failed calls
before a captured request have zero points and empty families.
Rows and hits sum across rounds. Noiseless reuse contributes logical rows and
cache hits but zero kernel CPU, rejections and estimated work. Actual CPU excludes
ADC, sampling and routing bookkeeping; wall includes those operations.
Numeric templates contain no program/experiment identifier, so `experiment` is
omitted rather than guessed from controls or caller frames.

The [shared telemetry contract](../../README.md#acquire-telemetry) lists the
persisted family fields and defines the common summary and directory settings.
`FTFSource.finish_acquire(outcome)` receives the binding's `AcquireOutcome` and
projects its builder-only `compile_wall_s`, in-acquire raw-shot
`materialize_wall_s` and `complete`.
`complete` means the acquire body and cleanup returned normally, including partial
Stop results. An escaping error is false.
`evolve_wall_s` sums each `routing.evolve` call, including dimension pilots,
cavity-memory spans and projective node continuations across software rounds.
`readout_wall_s` sums cavity field propagation, population conversion, conditional
ADC preparation and integrated or decimated sampling. These scopes do not overlap
evolution. A failing call contributes time through its exception. The writer
follows the shared contract above for stages never entered. Reusing a
preparation adds no evolution wall, but still counts fresh round sampling. Preparation and pacing remain in total wall's
remainder. If a later getter materializes retained raw and returns successfully,
the writer appends a [supplemental timing record](../../README.md#acquire-telemetry).
The supplement carries the original `acquire_id` and materialization time, not
`points` or `families`.
FTF records one dimension decision per acquire in `extras`, not per round.
See [Dimension selection](#dimension-selection) for the cases that skip the pilot.

| Field | Meaning |
| --- | --- |
| `ftf.selected_dimension` | Selected dimension N, or `null` if selection did not finish. |
| `ftf.dimension_reused` | `true` when N comes from an earlier acquire of the same content, even if this acquire needs to evolve again. Otherwise `false`. |
| `ftf.pilot_point` | Pilot timeline's zero-based index in the whole acquire grid flattened in C order, not its position in a template. Later rounds keep this index. It is `null` if no pilot completed. |
| `ftf.pilot_drop` | `drop(N)`, the largest magnitude of an upper-reference density entry outside the selected block. It is zero when a pilot selects the upper basis, or `null` if no pilot completed. |
| `ftf.pilot_error` | Maximum absolute density difference between the upper reference and the zero-padded verification, even if verification rejects the smaller basis. It is `null` if no verification completed. |
| `ftf.pilot_wall_s` | Pilot selection wall time in seconds, including elapsed pilot work on failure. It overlaps `evolve_wall_s` and is `0.0` when the pilot does not run. |
| `ftf.pilot_verify_price_skipped` | `true` when the estimate ruled out a smaller-basis check, including break-even. Otherwise `false`. |
| `ftf.pilot_candidate_dimension`, `ftf.pilot_candidate_drop` | Smaller basis k and `drop(k)` before verification. These describe the candidate even when N falls back to the upper basis. |
| `ftf.pilot_upper_dimension`, `ftf.pilot_upper_wall_s` | Upper basis size and measured wall seconds c for the isolated upper solve. c excludes locating the pilot and checking discarded density entries. |
| `ftf.pilot_timelines`, `ftf.pilot_workers`, `ftf.pilot_remaining_waves` | First-round timeline count T, configured host worker width W, and remaining waves R. |
| `ftf.pilot_estimated_verify_s`, `ftf.pilot_estimated_savings_s` | Estimated wall seconds for one smaller solve and the wall seconds it could save over the remaining waves. |

The estimate fields are `null` if no smaller candidate was priced and reported.
An upper-only candidate has a pilot point but no estimate.
A price skip has an estimate and no error. An accuracy rejection has an estimate
and a completed verification error above `1e-3`. A reused N carries no pilot estimate
from the earlier acquire.

Projection diagnostics live in `extras` for the latest solved round. Both
arrays are indexed by flattened C-order point and then by transition in
logical-event order, including the transition to the terminal event.

- `ftf.projection_continued_states` counts the DC source states actually solved
  at each transition. Reused rows do not count as new solves.
- `ftf.projection_identity_weight` sums the source marginal assigned to identity
  rows for that transition. FTF does not discard this weight.

Both arrays are empty for terminal-only templates or when no solve completed.
Reused preparations retain these values. The counts exclude the pre-projection
prefix and do not count semiclassical cavity branches.

The writer caps its `routing-*.jsonl` files at **50 MiB**. Before each append it
deletes oldest files by modification time, breaking ties by filename, until the
line fits. Today's file can be removed and recreated. Unrelated files remain.
A filesystem or serialization failure emits at most one warning per environment
and never aborts acquire, even with warnings configured as errors. Local files
are gitignored. `tools/analyze_routing_telemetry.py <directory or files...>` reports
wall stages and their remainder by normal return, escaping error or unknown
outcome, family usage shares, rejection counts, CPU per relative cost unit, and
weighted `(actual - estimated) / estimated` error where CPU estimates exist.
These statistics use main rows only.

## Numeric source

`FTFSource.snapshot` reads live DC values before each round. It checks units and
limits without restoring startup values. Source identities survive session
registry disconnects and name changes. Reconnection retrieves the original
class-retained driver, preserving V/A units and current values.
`execute` consumes detached templates. FTF routes their generator events using
its configured drive, fast-flux and readout lines.

### Acquisition clock and loss drift

`FTFAcquisitionOptions(clock=None, truth_log=None)` selects
one environment clock and the private drift truth log. Pass it as `acquisition=` to
`ftf` or `FTFSource`, not as separate builder/source keywords. An omitted clock
creates one per environment. A caller-owned clock must not be shared between
independent environments. The builder shares it between acquisition admission and
completed-round duration accounting; no hardware clock is read or changed.

FTF uses that clock for the elapsed time between drift updates. Even at
`time_scale=0`, the [Program binding credits completed rounds](../../../program/v2/simulation/README.md#completed-round-credit)
using their unscaled physical duration.

Optional `settings.drift` freezes independent f1, coupler and f2 log-OU losses
at `begin_acquire(seed=...)`. Root seed and loop key derive separate streams.
F1/f2 select q_cap, xqp and aphi; the coupler selects only q_cap and aphi.
Every selected chip loss must be positive. `sigma` is the stationary standard
deviation in ln(loss), with log mean ln(the configured chip loss). `tau_s` is the
positive correlation time in seconds. The first acquisition uses chip initial
values. Later begins transition by elapsed simulated seconds. All points and
rounds use the same effective settings, with `drift=None`. Omitted or null loops
and targets stay constant; q_ind never drifts. A seed alone does not fix the
wall-clock time sequence. The commented YAML example and configuration limits
are in the [Drift guide](../../../../../zcu_lab/simulation_envs/FTF/field-guide.md#drift跨-acquisition-損耗漂移).
Direct `open_acquire` callers need not call begin; open samples once when no
admission is pending. A new begin invalidates the previous session. Enabled drift
rebuilds physical facts and clears complete preparations each acquisition.
Conditional ADC solvers are request-local and need no source-level invalidation.
Omitted/null drift leaves sampling streams and numerical outputs unchanged.

Each enabled acquisition appends three loop rows to the private truth log.
`truth_log=None` selects `~/.local/state/zcu-tools/simulation/ftf/<session>/truth.jsonl`.
Each begin writes rows with `qubit` keys `f1`, `coupler`, `f2`, a session UUID,
simulated seconds, UTC wall time and effective q_cap/q_ind/xqp/aphi.
The coupler has JSON null q_ind/xqp. An explicit `truth_log=Path(...)` selects
another file; relative paths resolve from cwd. Enabled drift creates parent
directories and appends; callers own truth-log retention.
A new source or environment restart creates a new session starting at chip values.
Disabled drift writes nothing. Truth-log serialization and filesystem failures
propagate before request construction.
Routing telemetry remains a separate YAML-controlled policy. Keep truth logs
and debug captures out of ordinary Run, GUI and MCP metadata.

### Workers and engine budget

The segment engine's fast algorithms are the default numeric path.
One source owns one `Engine` with a 4 MiB routing-facts allowance.
Numerical preparations live within one evolve. The source's complete preparation
LRU remains separate from Engine and does not retain noisy outputs.
The keyword `workers` selects the engine's sole parallel width; direct callers
use one worker by default, including tests, benchmarks and research.
GUI startup reserves one host CPU, with at least one worker. The Notebook
reserves two CPUs. Both pass `warmup=True` to start CPU and GPU preparation.
The shared GUI worker policy is
`gui.app.measure.startup_context.simulation_workers(cpu_count)`, defined by
[ADR-0069](../../../../../docs/adr/0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境).
Startup instructions belong to
[FTF startup](../../../../../zcu_lab/simulation_envs/FTF/README.md#演化與除錯).
Evolution limits
native BLAS to one thread for the entire call. Overlapping evolves share a
process-level reference count: the first sets the limit and the last restores
it. Do not independently change threadpoolctl limits while an evolve is active.
Empty work, one timeline, and `workers=1` run serially without a joblib pool.
Other calls own a threading pool only during `evolve`; no idle pool survives.
`FTFSource.close()` clears preparations, remembered dimensions and the engine's routing facts.
It clears source-owned routing history but preserves caller-borrowed history.
Dropping the environment also releases this in-memory state; no disk cache is involved.

### Physical facts and conditional readout

The source retains at most one snapshot's `FTFModelFacts` across acquires.
The exact key includes full settings, the entire snapshot and backend/numeric
revisions. Facts own the joint projection, Gibbs/source, DC eigen/bath memo and
neutral readout model. All templates share these physical inputs. The photon
limit and Purcell bath use the same numeric R1/R2 resonators and the joint's
retained DC charge couplings.
Evolved densities remain acquire/template data. Each preparation constructs
`ConditionalReadout` for its current numeric model, receiver and tolerances.
The complete preparation LRU retains conditional sums, not the ADC solver.
Pulse/grid timing, carrier phases, demodulation and opaque callback identity
keep their existing meanings. Every round still samples IQ.
Settings, snapshot or numeric changes replace physical facts and invalidate
complete preparations. No projected operators or rates cross flux points.

## Startup preparation

Callers select startup work with `ftf(..., warmup=...)`:

- `False` (default) starts no background work.
- `True` prepares common CPU paths, then the OpenCL DOP853 program for the model's
  `retained_levels`. It skips the GPU item if pyopencl is absent or `families`
  excludes `dop853`. If detection finds no usable GPU, the item completes
  without a solve. Otherwise `routing.evolve` runs a synthetic solve using a
  disposable Engine. Routing selects CPU for unsupported dimensions. If the
  solve uses OpenCL, preparation leaves the program in the disk cache.
- An explicit `EnvironmentWarmup` runs only the caller's items.

GUI and Notebook policy belongs to
[environment setup](../../../../../zcu_lab/simulation_envs/README.md#workers-與-startup-preparation).
Environments requesting identical items share a future. Within one process,
each CPU item runs once and each dimension gets at most one GPU warmup.
The GPU item uses a disposable Engine and fills the existing device-check and
program disk caches. Preparation never samples
or changes the live devices, binding seed, acquire sequence or resident Engine.
Startup overlaps compilation with other work; it does not reduce its total cost.

`env.warmup` is an `EnvironmentWarmup`, or None when disabled. Its immutable
`status` reports `state` (pending/running/ready/failed), `completed` item names,
`current`, `total` and an optional `error`. Poll it for progress.
`env.warmup.start()` returns the same non-cancellable future on every call;
callbacks receive the terminal status and must marshal GUI updates to the owner
thread. `env.wait_ready(timeout=None)` waits for completion and returns the terminal
status, or None when disabled. A timeout raises `TimeoutError` without cancelling
work. A CPU preparation error stops the manifest before the GPU item. An error
after successful GPU detection stops the GPU item. Both errors appear in the
failed status. Acquire still uses on-demand compilation or CPU fallback when
needed. An eligible acquire reports detection and build failures through routing
diagnostics.
The worker exits after completion. The environment needs no cleanup: garbage
collection or process exit releases the Engine, and process exit waits for
running preparation. Optional `env.close()` waits for preparation, releases
the Engine and closes the source drivers at once. See [environment ownership](../../README.md#environment-ownership).

Acquire automatically waits after binding admission and before consuming its RNG
sequence or constructing its request. Call `env.wait_ready()` **before starting a
caller-owned timer** to exclude startup work from that timer. A timer wrapped
around an immediately invoked blocking acquire necessarily includes its wait.
No frontend timer or status display is installed by this backend API.

The coverage manifest in `warmup.py` covers shaped carrier families (>9 carriers),
shaped direct integration, covariant single-tone (including restored-mask
coefficients) and simultaneous gate playback,
Dyson gain batches, constant-tone block RWA, sampled and dual-constant multitone
RWA, dense Floquet periods, idle `t4` with a populated coherence transfer block,
ADC integrated/decimated/mux responses and compact statistics validation for
writable and readonly borrowed arrays.
Multitone inputs exercise immutable model data and owned mutable Fourier/mask
working arrays, so admission coverage follows array signatures as well as routes.
It does not promise every possible signature or kernel. New routes require
updating the representative inputs and checking
real acquire compile events with an empty scratch `NUMBA_CACHE_DIR`.

## Acquisition and numeric composition

### Dimension selection

`numerics.truncation.retained_levels` sets the upper joint basis. Acquires with
fewer than eight timelines or an upper basis of at most twelve states use that
basis directly. A projective read or an early cavity pulse also uses the upper
basis: its continuation is not one terminal-only pilot evolution.

For an eligible acquire, FTF selects one pilot from the first round. It takes
the largest sum of absolute in-play drive areas scaled by the port matrix
elements. Ties take the largest carrier detuning from the active port's
strongest ground transition, then the first C-order point. The upper model
evolves that timeline once. FTF finds the smallest integer dimension of at least
twelve for which the largest magnitude of any discarded row or column entry is
at most `5e-4`. If that dimension k is smaller than the upper basis, FTF estimates
the cost of checking it. Let c be the isolated upper solve's wall time, r be
k divided by the upper basis size, and R be `ceil((T - 1) / W)` for T timelines
and configured worker width W. FTF uses linear scaling: the check costs `r * c`
and could save `R * (1 - r) * c` over the remaining timelines. FTF skips the check
and keeps the upper basis unless the expected savings strictly exceed the cost.
The decision does not require telemetry to be enabled.

If the check pays back, FTF evolves the pilot once at k. It accepts k only when
the zero-padded density differs from the upper reference by at most `1e-3` in
every entry. This checks accuracy on the pilot, not on untested sweep points.

The reduced model projects the initial state onto the energy prefix and
renormalizes it. The first successful selection fixes the batch dimension across
software rounds. Each round builds its model from that round's live DC snapshot.
In the pilot round, FTF uses the isolated upper solve for the pilot point and
solves the rest as one batch at the selected dimension. The smaller verification
never supplies output. Later rounds solve all points together at the selected
dimension. FTF pads smaller densities with zero rows and columns before ADC.
Isolated pilot solves do not add to the production source's routing history.
See [Preparation reuse](#preparation-reuse) for when a later acquire can reuse
the selected dimension independently of the prepared result.

### Preparation reuse

`open_acquire(request)` starts a session for a fixed request. Its
`sample_round(snapshot, index)` reuses the preceding round's noiseless event
populations and conditional response when the snapshot and solve shape match.
The split pilot round does not supply a preparation for the next full batch.
Every round draws a new stream.
Opening another acquire invalidates the old session and drops its references.
Projection continuation densities exist only during span preparation. At a single
point, two interior cells can share solved source-state rows: both must start in
vacuum and have one span, constant flux, and the same single flat cavity tone
apart from phase. Span duration and pulse support must match exactly. Any
nonempty, declared active microwave track that overlaps the half-open cell
blocks reuse, even at zero gain. Each cell applies the floor to its own marginal
and solves only selected sources without a reusable row. The terminal cell is
solved separately to retain its full density. A later shot, round or acquire does
not inherit a preceding outcome's terminal state or sampled herald result. Immutable outcome weights,
event populations and conditional sums follow the complete-preparation reuse
rules below. See [ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime).
On a preparation build or refresh, FTF lends the same [sampled RWA probe memo](../../../simulate/evolution/README.md#workplan-and-cache-ownership)
to every evolve, including any dimension pilot and projective continuations.
Each evolve still records its own routing usage and capture. FTF closes the
memo when preparation returns, raises, or is cancelled. Neither the complete
preparation nor the acquire session retains it.
A source-owned 4 MiB LRU retains owned, read-only probabilities, conditional sums,
content mappings, path diagnostics and deferred raw inputs across acquires.
The acquire session owns the [ADC raw plan memo](../../../simulate/adc/README.md#integrated-raw-shots).
It retires that memo on batch invalidation, managed acquire exit, matching
direct finish, a new acquire or close. The binding's completion callback
retires the memo even when telemetry and debug capture are both disabled.
It runs finish diagnostics only if either is enabled. A preparation cache hit
in a new acquire starts without a raw plan.
A later acquire can reuse either a pilot round's split preparation or a full-batch
preparation. Both retain the N chosen by [Dimension selection](#dimension-selection).
A separate 256-entry LRU remembers N for that same content after the
preparation is evicted. On a preparation miss with a remembered N, FTF skips
the pilot and evolves the full batch at N.
The key still reads full current C1 content, layout, mode, reps and readout
values, including absolute phase origins. Physical settings, snapshot or numeric
changes, engine replacement, failed preparation and close clear both caches.
A later round at a changed snapshot keeps its session's N and can reuse that
round's preparation locally. A new acquire at that snapshot runs its own pilot. These caches never retain request seeds,
acquire sequences, noisy IQ or round results. Hits update
numeric-use identity and repeat report-only accuracy warnings through evolution's
`PathDiagnostics.warn_exceeded()`. Hits call `routing.reuse` with the same family allowlist to resolve the current
selection from immutable inventory and pricing facts. FTF neither inspects
cumulative source counters nor infers history sensitivity from count increments. An unchanged
selection returns the saved preparation without template conversion, geometry,
WorkPlan construction, numerical preparation, population conversion or cache put.
A changed route or evicted routing facts calls `routing.evolve` and refreshes
populations and paths while retaining ADC channels. A prior N still applies, so
this refresh evolves the full batch without a pilot. The split and full shapes
register separate routing facts against the stable model source for their N. Content keys exclude
cumulative counts, so growing usage does not force a preparation-cache miss.
Evolution counts each distinct acquire content's complete row inventory once;
identical repeats do not invent additional numerical playback to amortize a gate.
Equal consecutive full-batch software rounds remain one preparation. The public
`source.preparation_cache` reports cumulative `builds`, `hits` and `resident_bytes`.
Its `max_bytes` can be adjusted between calls; zero disables preparation
residency without discarding the separate N records. The budget
counts Python containers/keys and whole ndarray allocations, including bases of
views. Active/caller references are separate from resident budgets.
Conditional ADC solvers are request-local. A separate source-owned
32 MiB `envelope_encoder` retains a domain-separated SHA256 fingerprint for each
resident immutable `PulseEnvelope`. The full binary content (types, dtypes,
shapes, sample times and complex values) is hashed once on a miss. Each outer key
occurrence hashes only a domain tag and the 32-byte fingerprint. Equal content
produces equal keys with or without an encoder; identities only select resident
reuse. These keys stay in process-local caches. The budget
includes the full retained envelope, numeric objects, fingerprints and Python
containers. It reports cumulative `builds`/`hits` and `resident_bytes`;
`max_bytes` is adjustable between calls and zero disables
residency. The capacity covers the full 101-length Gaussian host-scan working set,
not just a short scan. Borrowed request arrays are reread on every key lookup.
Generation changes still invalidate preparations; immutable fingerprints contain
no generation data. Eviction or disabled residency recomputes the complete
fingerprint without changing keys. Source close releases the fingerprints and
envelopes too. Every round still captures a live snapshot and samples the
original stream. The binding serializes calls;
direct author callers must do the same.

### Control conversion

`plan_template` accepts optional matching `FTFModelFacts` for shared physical
inputs; standalone calls build their own facts. `FTFSource.model_facts` supplies
the source-owned latest facts and rejects calls after close.
`plan_template` requires the originating request's `time_base` keyword.
It converts QICK ticks/MHz/degrees into ns/GHz/radians with point arrays.
`TimeBase.ns` converts drive start and duration ticks separately without
resnapping, so equal duration ticks give equal durations at any onset. The
drive ends at `start_ns + duration_ns`, within one ulp of the converted absolute
end tick. Readout converts absolute start and end ticks separately without
resnapping. ADC grids are built in ticks before conversion. Preparation keys
include the clock. The shared `drive_track` converter preserves signed gains,
complex sampled envelopes and the common carrier origin for evolution. See the [evolution input contract](../../../simulate/evolution/README.md#public-entry-points)
for the signed carrier and pulse support in `DriveTrack`, `EnvelopeSpec.values`
interpolation, and the I/Q operators in `SecularDrive`.
Readout converts the program's common-origin phase to ADC's pulse-local phase
by subtracting `2*pi*(f-f_ref)*pulse_start_ns`, with frequencies in GHz. When pulses are
present, the first terminal carrier sets the model reference and its phase
stays unchanged. The existing
`phase_reference_ticks` contribution, converted through `TimeBase.ns`, stays part of the common-origin phase.
ADC demodulation keeps its absolute-time grid and phase at shot time zero.
Each ADC trigger uses the physical frequency from its named config, including
static PFB configs.
An isolated addressed carrier's conditional IQ center is invariant under a
common pulse/grid time shift. Mux ADCs select incident carriers by the supplied board's PFB channel
before demodulation. The caller's board YAML determines Nyquist folding,
PFBv4 channel spacing, offset and passband. Changing its ADC clock ratios or
decimation changes carrier selection.
Different-channel carriers are excluded, including when only one carrier is
incident. If an observed event has no in-channel carrier, planning retains its
grids with empty pulses. Acquisition emits receiver background offset and noise
without a cavity response.
An addressed single carrier retains its previous output bits. Carriers
in the same channel still superpose, so their finite-window leakage can depend
on readout start. This ideal selection does not model FIR response, filter
transients or anti-alias filtering.
The model owner supplies a round-DC `ModelSource`. Charge and small-signal flux
controls evolve to the terminal pulse start, or to the receiver's first trigger
when the template has no active readout pulse. Each drive line selects full
charge n or the derivative of the existing
fixed-coordinate Hamiltonian at that round's DC point. Omitted operator means
charge. Charge calibration uses GHz/gain; flux calibration uses Phi0/gain and
multiplies the derivative in GHz/Phi0. Signed complex crosstalk uses
`Re[c*z] = Re(c)*Re(z) - Im(c)*Im(z)` for either operator. FTF's `drive_sources`
builds both quadrature operators. The shared [quantum resonator builder](../../../simulate/README.md#quantum-resonator-mode)
drives through the real envelope component only and sets the imaginary
quadrature operator to zero. Flux drives keep that linearized DC operator throughout the round, including
secular energy-basis rotations. They do not activate the shared engine's
large-amplitude flux controls, filtering or flux-tail paths. Version 2 settings
group physical values, named DC/drive lines, readout and numerics. Version 1 is
not accepted.

### Flux pulses

Optional `flux_lines.f1`, `flux_lines.coupler` and `flux_lines.f2` each bind one
generator to one loop. A pulse on that generator contributes signed gain times
`flux_phi0_per_gain` in Phi0. The caller's board profile must include those
generator channels. Line display names may repeat across loops. Pulses on
unbound generators still fail. With no flux lines, the existing fixed-DC batch
and microwave controls remain unchanged.

`plan_template` converts flux slots to `FluxTrack` inputs for the FTF numeric
owner's `schedule` and `flux_waveform`. Each source passes through its own
`delay_ns`, base `tau_ns` and signed `distortion_terms` before entering its loop.
Complex envelopes and carrier phases form the real lab-frame signal before
filtering. Nonzero flux carriers also select the continuous waveform.
The numeric owner samples continuous waveforms every 2 ns and interpolates
linearly. Pulse endpoints round independently to nearest 2 ns, ties even.
Delayed pulse endpoints, sampled-envelope knots and actual interpolated plateau
edges join cavity boundaries in `segment_boundaries`. Plateau edges follow the
sampled waveform even when a line delay falls between DAC nodes.
The snapshot still supplies the round's DC flux and Gibbs
state. Pulses never change the snapshot or rebuild the fixed-DC projection.

Bath levels round midpoint offsets from that DC to integer multiples of
1e-3 Phi0, ties even. Offsets smaller than 5e-4 Phi0 snap to DC. Equal adjacent
levels merge. Filtering retains tails until their conservative absolute sum is
below 5e-4 Phi0 per loop, then appends DC. Signed cancellation does not shorten
that bound. Evolution stops at the readout endpoint even if a tail continues.
The terminal ADC model always uses the snapshot DC, including when the pulse
has not settled. Sequences that need DC readout must allow settling first.

Ideal constant baseband platforms with zero tau and no distortion omit the
continuous waveform. Without microwaves they use `t4`, with sudden basis changes
between levels. Filtered or varying sampled envelopes provide a continuous
waveform. Without microwaves, continuous varying spans use `adiabatic_map`.
The kernel applies population relaxation, coherence decay and common-bath
coherence transfer at each row's quantized flux level. It keeps the dynamical
and geometric phases from the continuous waveform. It does not model
nonadiabatic transitions or check the physical adiabatic condition.
With microwaves, continuous flux rows use [Evolution's `flux_dop853`](../../../simulate/evolution/README.md#flux-dop853).
It integrates the continuous `H(flux(t))` with a fixed secular bath for each row
at that row's quantized flux level. There is no separate sudden/adiabatic switch.

The Hamiltonian uses the existing exact flux expansion inside the retained
fixed-DC projection. Large excursions can leave that subspace. Users must check
local and retained-level convergence for their excursion and ramp; these routes
do not certify reset fidelity or nonadiabatic accuracy. Small-signal
`DriveLine.operator: flux` remains a separate fixed-DC derivative control.
The [fixed-DC flux benchmark](../../../../../docs/discussions/2026-10-28-ftf-fixed-dc-flux-benchmark.md)
provides bounds only, not certification. M16 is the largest successful run, not
a converged reference; M24's first point and the M32 reference fail phase/gauge
quadrature. The other five M24 candidates were not run. Neither the excursion
range nor device reset fidelity is certified.

#### Reset interpretation

A reset sequence ramps to a park flux, holds there, returns to the snapshot DC,
and starts terminal readout after the return. Disable drift when comparing hold
times. Compute park Gibbs weights from `JointModel.eigensystem(park_flux)` at the
configured temperature. Adiabatic return follows the ordered energy labels
back to DC. Relaxation can change their populations during the return; the
change depends on the bath rates and time spent at each row's flux level.

The continuous `adiabatic_map` ramps can contribute to reset. A truly constant
park span uses `t4`. In a two-state model, that hold approaches park equilibrium with
`T1 = 1 / (rates[0,1] + rates[1,0])`. Read `rates_per_ns` from the secular
model at the park level to include both intrinsic and Purcell rates.
A larger park gap alone does not guarantee a shorter T1. Check the rates too.
A filter tail can relax populations, but it is not a hold at the park bath.
To use the park-equilibrium estimate, allow settling into a constant park span.
Allow settling back to DC before DC readout. The planner separates
constant plateaus at the sampled waveform's motion boundaries. A merged row
that still contains motion can remain `adiabatic_map` even if its quantized
level is constant.

`tests/simulators/ftf/environment/test_flux_reset.py` checks synthetic templates through
`plan_template` and `routing.evolve`, observing the density at terminal readout
start. Observing before the return shows long constant holds approach park
Gibbs populations, including when line delays fall between waveform samples.
The return comparison distinguishes adiabatic energy-label following from the
basis-rotated park density produced by sudden steps.
The short ramps do not establish physical adiabaticity. These small-model checks
also do not certify local/retained-level convergence, ADC reset fidelity, or
large-excursion device accuracy.

### Cavity drives

At each point, the latest active readout-channel block is terminal. The planner
classifies earlier blocks with ADC triggers as projective reads and earlier blocks
without owned windows as cavity drives. For pairing, the shared planner uses
ADC's `adc_to_device_time_ns` to subtract
[`Receiver.time_of_flight_ns`](../../../simulate/adc/README.md) from the window
endpoints. The ADC keeps the original grid for demodulation.
A block's pairing interval includes ringdown up to the next block or the point end.
The planner records each window's intersections. The last intersecting block
owns that window. Neither pairing nor sharing pulse history moves pulse emissions,
projections or ADC grids.
The timeline compiler still rejects overlapping windows for successive
timeline triggers on the same ADC
([ADR-0083](../../../../../docs/adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)).

`FTFTemplatePlan.projective_reads` retains each point's ordered projection times,
incident pulses and bound triggers. The numeric batch includes projection starts
as segment boundaries. Planning does not project or evolve densities.
Projective block counts and each ADC's per-event grid counts must match across
points. Planning rejects a difference with the point and differing counts.
Before evolution or sampling, request preparation also compares all templates'
projective counts and each ADC's per-event grid counts. A difference raises
`ValueError` naming both templates and layouts, even when total reads match.
This check belongs to environment preparation, not the program frontend.

<a id="projective-chain-construction"></a>

FTF projective acquisitions build a `ProjectionChain` for
[ADC projection-chain sampling](../../../simulate/adc/README.md#projection-chain-sampling).
The first projection uses the normalized diagonal of the incoming DC density.
At each projective start, FTF checks for a reusable transition row for each
selected DC energy state. On a miss, FTF evolves the state's rank-1 density
from vacuum with the projective cavity pulse. FTF uses the normalized diagonal
at the next event start as that state's transition row. The state axis uses retained
physical energy levels, not IQ classification groups. ADC starts each readout
event from vacuum too. Its herald CTMC jumps affect that event's IQ and do not
feed back into the quantum transition rows. The model excludes active reset and
measurement-induced state transitions.

`N_occ` refers to the number of occupied DC energy levels at a point and event.
The old `ftf.projection_outcomes` diagnostic counted retained outcome histories,
which the chain does not enumerate. In [routing telemetry](#routing-telemetry),
`ftf.projection_continued_states` counts the source levels actually solved at
each transition, excluding reused rows.

FTF applies `numerics.projection_weight_floor` when building transition rows.
The setting is required and accepts finite values in `[0, 1)`. The standard
[FTF preset](../../../../../zcu_lab/simulation_envs/FTF/default.yaml) sets it to `1e-5`.
At each point and transition, a source state with current marginal below the
floor skips evolution and gets an identity row. FTF keeps that weight in the
same state without redistributing or renormalizing it. Even an all-identity
layer keeps all probability. At floor zero, every source, including zero-weight
states, gets a solved or reused transition row instead of an identity substitute.
The terminal transition still solves each selected source separately to keep the
full DC density.

In the Markov model, six same-seed comparisons of the template floor against floor zero, including the original first point of chain amp_rabi, found maximum differences of 6.921e-6 in the full final density and 6.964e-6 in per-readout populations (commit cc6b252c0). This checks the floor within the model, not accuracy against an independent reference.
The removed experiments last existed at commit `f38c8a925`.

`FTFModelFacts.joint` supplies the fixed-DC model for the cavity calculation.
`simulate.adc` solves the linear, state-conditioned cavity fields. The incident
amplitude uses the same `input_per_gain` conversion as terminal readout.
For state s and resonator r, the photon number is `n[s,r] = |alpha[s,r]|²`.
The Stark energy shift in GHz is `sum_r chi[s,r] * n[s,r]`, where chi is the
joint model's state-dependent cavity frequency minus its bare frequency.
Differences between state-conditioned outgoing fields cause photon-shot-noise
dephasing, including shared-line interference and independent internal losses.
These driven contributions are separate from residual thermal-photon dephasing.

FTF queries evolution's final spans with [`segment_spans`](../../../simulate/evolution/README.md#public-entry-points),
then advances density and cavity memory sequentially. The first span and each
projection start from vacuum. Otherwise, all state-conditioned branches inherit
the previous main branch's final field. Each span passes its starting field and
absolute start time to ADC through
[`initial_field` and `initial_time_ns`](../../../simulate/adc/README.md#readout-model).
Fields retain ringdown after pulse switch-off. See
[Cavity drive composition](../physics/README.md#cavity-drive-composition)
for how `CavityDrive.advance` selects the main branch.

Production FTF uses semiclassical state-conditioned fields for cavity memory
and [readout](#readout-and-sampling), without adding photon states to the
evolution space. [ADC's Joint-Fock validation limits](../../../simulate/adc/README.md#joint-fock-validation-limits)
describe the opt-in `JointFockDiagnostic` prototype, not an acquisition backend.
To build a model with explicit photon states, call
[`build_resonator_mode`](../../../simulate/README.md#quantum-resonator-mode)
separately. The builder does not connect the model to FTF acquisition.

FTF averages Stark energy shifts and driven dephasing over each span and passes
neutral `SegmentShift` values to evolution in `TimelineBatch.segment_shifts`.
See [Common-frame guard diagnostics](../../../simulate/evolution/README.md#common-frame-guard-diagnostics)
for the guard query and capture entry point. Evolution propagates only that span
from the preceding output density, without normalizing or clipping it. Absolute
control coordinates, carrier phases and pulse-local envelopes keep their common
origin. Within a span, evolution uses the averages rather than instantaneous
fields. Templates with neither cavity drives nor projective reads retain their
original single-evolve path.

FTF batches the nodes of one point and event layer in one `routing.evolve`
call per span. A node's Engine row ID identifies the original point, source
event, and DC energy state. FTF checks for collisions within the preparation
and matches returned densities by row ID, independent of Engine row order.

`FTFNumericUse.projective_spans` lists each solved span's event and row-to-state
mapping, Engine path class membership, and Stark inversions. Aggregate path
classes and Stark warnings refer to the original point. If `routing.evolve`
raises `NoValidKernel`, FTF reports the original point, absolute span, source
event, and rejected states, with the routing exception as its cause. Other
evolution exceptions retain their type and get a note with the batch context.
See [ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)
and [Debug capture](#debug-capture).

Each cavity-driven preparation retains all span reuse keys. Cache hits check
every key through `routing.reuse` with the same allowlist. Projective span keys include the node row
IDs, initial densities and span shifts. A failed or cancelled batch publishes
no partial preparation.

One ADC `CavityAverageCache` serves each cavity span composition. FTF sets a
512 MiB budget per composition. Its g/e points share the owner; different bias
models do not. ADC's library default remains 64 MiB.
Both projective and non-projective paths call `CavityAverageCache.span`.
An exact key match reuses flat second moments and all-state endpoint fields.
On a miss, ADC uses closed-form mode integrals for well-conditioned flat
two-cavity spans with at most one active tone per subinterval, including
ringdown from inherited fields. Overlapping or shaped pulses retain the general
solvers.
FTF selects the main branch, builds each `SegmentShift`, and passes the selected
field to the next span. Projective continuation does these steps separately
for each node, without a second memo. Neither path caches shaped inputs. ADC owns
keys, arrays and admission. Composition clears all entries on return or
exception; Engine and the long-lived source do not retain the owner.

The [span cache capacity measurements](../../../../../docs/discussions/2026-11-21-projective-span-reuse.md#結果)
cover the earlier history-based projective route and a MIST Run. The projective
prefix measurements do not describe node-based continuation.

When a cavity-drive Stark shift reverses two adjacent state energies, FTF
continues with the same dispersive calculation and keeps the original state order.
At acquire completion, it emits one `UserWarning` per reversed pair, naming the
states, first point and segment, and total affected points and segments. Repeated
observations of the same segment across rounds or projection nodes count once.

The warning gives the tightest upper limit on a common multiplier of the configured
cavity-drive gain magnitudes. It holds gain ratios and the observed cavity histories
fixed, including ringdown. Results above the limit are outside the dispersive
model's validity. The model has no measurement-induced state transitions and does
not model MIST onset.

### Readout and sampling

For a projective acquire, `evolve_projection_chain` builds the
[projection transition rows](#projective-chain-construction) and
`_readout_distribution` hands ADC a `ProjectionChain`. With no projections,
`_readout_distribution` uses the single-event `ProjectionReadout.unprojected`.
`evolve_projective_plans` is the historical outcome-history enumerator. It
remains in the module, but acquisition does not call it. See [ADR-0078's Markov chain decision](../../../../../docs/adr/0078-evolution-module-boundary.md#projective-read-的-markov-chain-表示).

Readout uses the DC model and populations in its energy basis. Terminal-only
preparations call ADC's `normalize_populations` once after `batch_populations`,
before conditional responses or sampling. Projective preparations normalize
the first-event diagonal and each solved transition row, including rows into
the terminal event. ADC owns the 1e-6 row-sum tolerance, clipping of negative
entries and row normalization. Invalid rows fail without sampling. For
terminal-only population validation failures, FTF records the count in
`FTFNumericUse.rejected_rows` alongside the solve diagnostics and re-raises
`PopulationValidationError`. Successful preparations record zero rejected
rows. Normalization does not modify the evolution densities.
Drive-line controls evolve up to the terminal pulse start, including earlier
control portions after a herald. With active pulses, the pulse path requires
exactly one terminal pulse per point, including mutually exclusive slots. If
its readout generator has no active pulse anywhere in the template, the bound
ADC's first trigger sets the evolution endpoint at each point. This path uses
the neutral 0 GHz model reference and retains the ADC grids without creating a
carrier. Missing terminal pulses at only some points still raise `ValueError`.

Mux readout permits 1..8 coherent incident tones with a common pulse start.
Each mux ADC observes only the shared-line carriers in its PFB channel through
its own demodulation, calibration, delay and sample grid. The first terminal
carrier before PFB selection sets the rotating reference for every ADC. Logical
events select independently when an ADC retunes between reads. Multiple grids
within one event must address the same PFB channel; planning raises `ValueError`
if they span different channels. The tones are not assigned to individual
resonators. Multiple terminal readout blocks are not supported.

Both an observed mux channel with no in-channel carrier and a receiver-only
pulse-path event retain their read columns. With no incident field, the ADC
emits only the receiver's configured offset and noise, without CTMC or cavity
propagation.
Constant readout envelope values
fold into amplitude with `envelope=None`, enabling the exact field solution.
Nonconstant samples become ADC `PiecewiseLinearEnvelope` inputs without changing
knots, interpolation, final-value hold, gain or phase. Conditional responses are
solved once per distinct content, not per shot.

`plan_template` passes `readout.adc.time_of_flight_ns` to the numeric receiver
and the ordered r1/r2 `mismatch_phase_rad` values to `ReadoutModel`. All default
to zero. Delay does not move evolution's endpoint, pulse support or ADC grids.
ADC owns the causal output shift, absolute carrier delay phase, per-resonator
scattering phase and conjugation to microwave I+iQ before calibration/noise.

`FTFReadoutConfig(pulse, mux=None)` is the detached author configuration below
settings. `pulse` is one `FTFReceiverConfig`; its generator and incident amplitude
calibration remain in `settings.readout.drive`. The optional
`FTFMuxReadoutConfig(gen_ch, input_per_gain, receivers)` binds a separate generator
and 1..8 unique receivers, disjoint from the pulse ADC. `readout_configuration`
adapts the single `readout.adc` object and optional `readout.mux` section without
changing calibrations. Omitting mux disables only that path. The removed
`readout.drive.kind` field raises a field-path error at YAML loading. Generator
and receiver indices are nonnegative integers with no fixed upper bound.
Active readout generators select the pulse or mux path. With neither active,
the planner uses the pulse path. Each readout window must use a receiver and
generator from that path. `FTFSource.open_acquire` rejects
pulse and mux generators anywhere in one request's templates and names both
indices. Standalone `plan_template` rejects mixing within its template too.
Separate acquires can select different paths in the same environment.
The caller supplies the board profile independently of model wiring. Runtime
uses that profile without inferring channel counts or selecting a mock profile;
only the configured pulse and mux readout paths route to ADCs, while drive and fast-flux lines are declared as DACs only.
`plan_template` and `FTFSource` accept an explicit `readout=` override. Plans expose
`readouts`, an ordered tuple of `FTFReadoutPlan(channel, batch)`, not a singleton.
Each batch retains the same chronological logical-event axis. At one point,
grids with the same ADC and owner share the union of their intersecting pulse
blocks, once per block, subject to mux PFB selection. An early member pulse
can leave a field in a later grid that intersects only the owner block. A
different ADC can have different pulse members for that event. The ADCs share
the event's CTMC path, not each other's pulse lists or noise.

A window entirely before the first block can use an existing event without
field grids for that ADC at that point. The planner places baseline grids where
the per-event grid counts can match across points. The baseline produces only
receiver offset and noise without adding a projection or solving a cavity field.
If the layout cannot represent that window, planning reports the ADC, trigger
and reason.

Empty grids mean the ADC does not observe the event or emit a read column.
For example, a terminal-only ADC skips the herald columns and keeps the
terminal's original logical event index. If no ADC observes the terminal event,
FTF still evolves to its start and includes its transition and marginal in
compact counts. No ADC gains a terminal column. Each ADC must still observe at
least one event. Projective plans retain point-local event contents.
Terminal-only plans deduplicate when every point
has just its owner block or every point has empty pulses. Earlier members or
mixed field and baseline membership require point-local rows. Integrated flat,
common-start mux batches use ADC's carrier-wise linear sums. Each carrier keeps
the guarded direct-sum or constant-field/full-exponential route. Delay, mismatch,
ringdown and per-receiver offset remain part of ADC's response contract. Shaped
mux batches use ADC affine-input convolution propagation for known numeric
envelopes. Opaque callbacks and unsupported timing retain the field solver. Flat common-start
decimated batches superpose vacuum-start carrier fields through the same line,
then calibrate once per receiver. Single-carrier fast paths and evolution are unchanged.

The receiver takes one two-sided white noise PSD in ADC²·ns. At ADC sample
period `dt_ns`, independent I and Q samples each have variance `PSD/dt_ns`.
Receiver gain does not scale noise.

<a id="compact-statistics"></a>

Integrated acquisition returns `IntegratedRound` with compact
`RoundStatistics` and a separate ADC-owned `RawShots` source.
For FTF projective reads, ADC draws one set of transition flows per point.
The `state_counts` partition that point's reps over shared cumulative-count
bins that encode each logical event's marginal histogram. These bins do not
encode the joint distribution over herald history and terminal state.

For each ADC read, `conditional_sums` gives the noiseless per-shot I/Q mean of
that read's event state in each bin. Multiply each bin's mean by its
`state_counts` and sum over bins to get that read's noiseless total, before
receiver noise and rounding variance. The shared flow draw preserves
correlations between these totals due to event occupancies. The bins do not
encode paired IQ shots, CTMC trajectory variance, or cross-read receiver-noise
covariance. See [ADC integrated chain statistics](../../../simulate/adc/README.md#integrated-chain-statistics)
for how ADC builds the bins and the [Program statistics contract](../../../program/v2/simulation/README.md#compact-timelines-and-statistics)
for how acquisition uses them.

Raw and decimated sampling each draw a projection chain per shot. The
herald and terminal reads stay paired at the same shot index. Each event has
its own CTMC path; the event's carriers, ADCs and grids
share it, while receiver noise is independent. ADC samples these shots
separately from compact counts. There is no mapping from a shot to a compact
bin. Herald selection, IQ classification, masks, thresholds, reducers, and raw
getters still use the existing single-shot IQ path when they need shots. A
matching seed does not guarantee the same shots as the old history sampler.

ADC retains the round's noiseless model, pulses, grids and sampling identity
for delayed raw, even after later rounds, preparation eviction, or
`FTFSource.close()`. Preparations hold no sampled paths or noisy outputs. The
program getter uses its own retained round without capturing devices or
rerunning evolution or readout preparation. Decimated acquisition uses the same
physical inputs and returns `RoundSignals` in QICK loop order. ADC owns raw
sampling and rounding. Program owns detached buffers and acquisition averaging.
There is one output array per ADC in program declaration order, which is mux
tone order rather than sorted channel index. There is no extra tone axis.

### Projective migration evidence

Four reduced workloads compare the chain at floor `1e-5` with the prior
vacuum-reset route and with the same chain at floor `0`. For both comparisons,
the maximum absolute differences in final density and per-event populations
are within the `1e-2` migration bound for candidate commit `e602f0dc6`.
Floor zero removes the chain's floor approximation. It is not an independent
accuracy reference. Independent comparisons for the same four reduced workloads
passed at both floors for 41 of 75 keys (read populations or full final
density). The remaining 34 keys were not independently verified. The reference
checks cover only the frozen inputs in the vacuum-reset model, not other
points, larger basis sizes or ADC classification.

These comparisons do not establish IQ classification agreement or validate
pre-reducer compact statistics across versions. The comparisons have only one
shared root seed. The earlier heralded conditional-phase run lacks matched
per-event compact means and totals before reduction. The classification
comparison rules are not yet fixed and the counts remain unopened.
Reduced workloads do not establish complete-Run speed or latency.

### Known approximations

- **Vacuum at event start.** ADC readout propagates the event's member pulses
  from vacuum. It does not inherit residual field from earlier events. The
  cavity field carried between evolution spans does not initialize ADC readout.
  Preparation calls the [ADC residual-field diagnostic](../../../simulate/adc/README.md#residual-field-between-reads)
  once with acquire point numbers and the physical owner tones before PFB
  selection. Residual fields do not affect simulated IQ or qubit evolution.
- **One state per event before ADC jumps.** FTF initializes the whole window
  with the owner block's state, even for samples emitted before that block's
  projection. The projection still occurs at the pulse start. ADC can model
  jumps within an event, but does not switch states at the projection boundary.

The table compares noiseless I/Q sums on the same ADC grids and phases. It uses
ADC 0 and the `ftf-demo/initial` R1 readout. The board, point and FTF settings
are the historical `tools/data/experiment_wall_time/` files at the report
candidate `a8ece4a3d7089a9dca7abce793ffc0e9ea86dbea`, not the current wall-time
fixture. See the [original comparison](../../../../../docs/discussions/2026-11-21-ftf-readout-device-time-pairing.md)
for scope and provenance. The receiver flight time is 400 ns, and R1's photon decay rate is
`κ = 2π × 1.1 MHz`. Each comparison uses four fixed predecessor/owner histories
from the same two DC states, `joint-0` and `joint-2`, corresponding to F1 g and e
with the coupler and F2 in their ground states. These are conditional simulations
without qubit evolution, ADC jumps, sampled noise or rounding.
The removed experiments in the table last existed at commit `f38c8a925`.

| Comparison | Worst history | ΔI | ΔQ | \|ΔIQ\| | Reference g/e distance | Single-shot noise RMS | \|ΔIQ\| / distance | \|ΔIQ\| / noise |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chain/t1`, second read, `post_delay = 0 µs` | g→g | +355.3 | −767.6 | 845.8 | 22,572 | 3,961 | 3.75% | 0.214 |
| `chain/t1`, second read, `post_delay = 5/κ ≈ 0.723 µs` | g→g | −23.5 | −65.4 | 69.5 | 21,168 | 3,961 | 0.328% | 0.0175 |
| `rpi_length`, first sweep point with the original fixed 0.11 µs margin, 62 windows crossing a projection | e→g, column 61 (zero-based) | −250.9 | +1,099.6 | 1,127.9 | 117.2 | 1,774 | 9.62× | 0.636 |

The signed differences are approximation minus reference. The table gives the
largest Euclidean I/Q difference in each comparison. Signal, difference, g/e
separation and noise all use ADC sample-sum units. The separation compares
owner g and e in the reference while fixing the predecessor. Noise is the
receiver-only RMS of the integrated I/Q vector, `sqrt(2 × N × PSD / dt_ns)`,
for `N` independent samples. It excludes state mixture, jumps and rounding.

The `chain/t1` comparison (R5) changes only the field at the start of the
second event. The approximation starts that event from vacuum. The reference
carries in the first read's complex field after free decay over 1.91 ns or
725.03 ns. Each 0.99 µs nominal window has 304 samples. Neither window crosses
a projection.

The `rpi_length` comparison (G3) changes the state at the projection in the
reference and uses the owner state throughout the window in the approximation.
Both sides use the same pulses and start from vacuum. The comparison uses the
original fixed 0.11 µs length margin, not the readout-seeded margin used later.
Each 0.2 µs nominal crossing window has 25 samples before projection
and 36 at or after it. The other two windows cross no projection and serve as controls. The ratio exceeds
one because the short post-projection segment gives a small g/e separation in
this fixture.

Neither comparison measures the contribution of block 62's pulse to column
63's I/Q when the terminal event shares the pulse union. The numbers do not
estimate hardware error or apply to other timings or calibrations.

- **No dynamic TLS.** The [FTF bath](../physics/README.md) includes circuit loss
  and Markov dephasing only. Within an acquisition, it models no two-level
  system (TLS) telegraph switching, bursts, discrete frequency jumps or extra
  loss at a TLS resonance. Optional `settings.drift` updates selected losses
  between acquisitions with a log-OU process and holds them fixed within each
  acquisition. See [Acquisition clock and loss drift](#acquisition-clock-and-loss-drift).
  `FloquetWithTLSBranchAnalysis` is a standalone Floquet analysis with static
  TLS coupling. Neither FTF model facts nor readout use it. Simulated readout
  results omit TLS-induced jumps and dephasing and do not capture TLS-driven
  T1 fluctuations.
- **Ideal microwave DAC.** As described in [Control conversion](#control-conversion),
  evolution uses the programmed complex envelope, carrier and calibration
  coefficients. With the envelope and calibration coefficients fixed, drive
  amplitude is proportional to the event's
  [normalized compiled gain](../../../program/v2/simulation/README.md#output-amplitude-scale)
  (`EventSlot.gain`). The model omits DAC sinc attenuation, Nyquist images, gain
  changes across Nyquist zones and output compression. These omissions matter
  for near-Nyquist microwave and CZ drives and broadband short pulses. FTF
  misses extra excitation from DAC images that land on nearby transitions. It
  also misses shifts in Rabi and CZ amplitude calibrations caused by DAC gain
  variation or compression.
  Fast-flux controls take a separate path with their own 2 ns DAC grid,
  quantization and filtering (see [Flux pulses](#flux-pulses)). This entry
  covers the transmit side; [Control conversion](#control-conversion) covers
  the receive-side (ADC) limits.

### Physical applicability

The model assumes weak dispersive readout, independent weak-coupling Markov
secular baths and exponential echo-characteristic dephasing. Truncations and
numerical tolerances remain user choices. Direct conditional means include
multilevel relaxation. Direct-mean variance includes initial-state mixture,
receiver noise and the integrated rounding term.
Physical raw and traces additionally resolve continuous jump times and cavity
memory. They need only agree with direct means in expectation, not realization.

For each cavity R1 or R2 and retained DC level `k`, the critical photon
number is `n_crit,k = min over j≠k, ± of (E_j - E_k ± f_r)² / (4 |G_jk|²)`.
Here `f_r` is the bare cavity frequency and `G_jk` is the matrix element of
the signed sum of the F1, coupler and F2 charge operators, weighted by that
cavity's charge coefficients in GHz. Both rotating and counter-rotating
terms count. Transitions with zero coupling do not set a limit.

For each isolated tone at frequency `f_d`, the conditional steady-state
estimate is `n_bar,k = (κ_ext/2) |A|² / ((κ/2)² + (2π (f_d - f_r,k))²)`.
Here `κ = κ_ext + κ_int` is in 1/ns, `f_r,k` is the dressed cavity frequency
in GHz, and `A` is the calibrated peak incident amplitude, including the
gain and envelope. Both cavities see the physical tones on the shared line,
regardless of ADC channel selection. The estimate does not add tones or
cavities and does not model pulse transients or inherited fields.

FTF checks terminal reads, heralds and untriggered cavity drives. At each
pulse start, it checks only joint levels with at least 1% population. For
each such level `k`, it compares `n_bar,k` with `n_max,k = c_k × n_crit,k`.
The [mechanism catalog](../../README.md#dispersive-readout-photon-limit)
lists each cavity's calibrated `c_k` values. A level without a calibrated
value uses `c_k = 1`. Receiver-only events do not count.

If any checked level has `n_bar,k > n_max,k`, acquire end emits one
`UserWarning` per exceeding cavity. It names the cavity (R1 or R2) and the
joint level with the largest `n_bar,k / n_max,k` across the acquire. It
reports that level's photon count, limit, strictest neighboring level and
gain scale `sqrt(n_max,k / n_bar,k)`. It also lists the peak population of
each joint level that reached 1% at a readout start. The Stark energy-order
warning remains independent.
