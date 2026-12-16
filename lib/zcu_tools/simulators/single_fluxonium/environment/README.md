# Single-fluxonium acquisition

**Readers:** framework-dev, lab-author, agent. Compose complete fluxonium timelines with one physical readout cavity.

`single_fluxonium(path_or_settings, *, soccfg, workers=1, clock=None, truth_log=None, history=None, families=None, readout_preset="single_fluxonium")` returns the normal
`SimulationEnvironment`. It creates one fixed-unit DC FakeDevice, a mock SoC,
one route per named microwave line, an optional fast-flux route and one readout generator/ADC route.
All generators bind to that ADC for transport admission. Only the configured
readout generator supplies physical readout pulses. No real hardware or numeric
warmup runs at construction. The caller builds required `soccfg` from its own
board YAML with `program.load_soccfg`. Board channel counts and clocks are not
inferred from model wiring or stored in the physical settings schema.

The returned environment needs no cleanup. Garbage collection or process exit
releases the backend once nothing references it. Optional `environment.close()`
releases it and closes the DC driver at once after acquisition drains. See [environment ownership](../../README.md#environment-ownership).

Pass `history=RoutingHistory()` from `zcu_tools.simulate.routing` to borrow
one routing history across acquires and rebuilt model sources. Backend close
leaves that history intact. Call `history.clear()` only after acquires drain;
the next acquire solves again without resetting sampling streams, simulated time
or model caches. `families={"t4", "dop853"}` limits every evolution span,
including projective continuations. The source passes this allowlist to
`routing.evolve` and `routing.reuse`. Unknown names raise at construction.
Routing never falls back outside the allowlist. If no allowed candidate can
run, acquire raises; a checked but executable accuracy refusal can still run
with a warning. Omitting both keywords keeps default routing and source-owned
history. The factory does not expose per-segment instructions. Neither control
belongs in physical YAML or program cfg.

`workers` selects the Engine's parallel width across timelines and defaults to 1.
Values below 1 raise `ValueError` through Engine. Construction starts no worker
pool. Empty work, one timeline or one worker runs serially. GUI startup explicitly
reserves one host CPU, using at least one worker, and calls `env.start_warmup()`.
Tests, benchmarks, research and other direct callers keep the serial default and
do not start background compilation unless they opt in.
The startup policy is defined in [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#gui-simulation-workers).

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
When telemetry is enabled, use `capture_file` in `routing-*.jsonl` to match the
manifest to its acquire row. The row shows family totals and stage timings. Capture writes run before summary
construction and outside binding's measured wall time.
See the [shared switch contract](../../README.md#debug-capture) for empty
captures, retention and the cache directory.

## Acquire telemetry

`numerics.telemetry.enabled` defaults to true. The environment writes one
bounded `routing-*.jsonl` row after each admitted acquire. Set `directory` to
choose the output directory; null selects project-root `.sim_telemetry`.
Direct evolution and every projective continuation call `routing.evolve` with telemetry enabled.
The row contains compile, evolution, ADC/readout and in-acquire raw materialization
time, including elapsed time through failures. See the shared contract below
for unentered stages. Successful materialization from a later raw getter appends a
[supplemental timing record](../../README.md#acquire-telemetry).
`complete` comes from the binding's `AcquireOutcome`: normal partial Stop is true,
while exceptions are false. Writer I/O failures warn once and do not change the
acquire result. Disabling the policy suppresses writes; evolution still collects
its per-call diagnostics. The shared fields, common default directory, separate
analysis setup and file budget are described in the
[telemetry contract](../../README.md#acquire-telemetry).

## Complete timelines

`plan_template(settings, snapshot, template, *, time_base, readout_kind="pulse", receiver_delays_ns=None)` returns a `SingleFluxoniumPlan`.
`readout_kind="mux"` accepts coherent terminal tones on the same physical cavity.
A null or omitted `settings.flux_line` keeps flux fixed at the live DC value.
It binds no fast-flux generator and rejects foreign controls.
Each `drive_lines` generator maps to its own named track, including overlapping events on different generators. Each source multiplies the full charge operator by its own complex calibration. Readout, fast-flux and microwave generator bindings must be distinct. Generator count is the largest bound index plus one; holes remain unbound. Unknown event generators fail in preflight with their event path and channel.
Pass the originating request's `time_base` to interpret integer tick arrays.
The planner converts QICK ticks/MHz/degrees into ns/GHz/radians. Without
resnapping, `TimeBase.ns` converts drive start and duration ticks separately,
so equal duration ticks give equal durations at any onset. The drive ends at
`start_ns + duration_ns`, within one ulp of the converted absolute end tick.
Readout converts absolute start and end ticks separately. Readout grids combine
trigger and sample offsets in ticks before conversion. Plan and preparation
caches include the clock.
Shared
`simulators.readout_plan.drive_track` preserves signed gains, complex envelopes
and the common carrier origin. Each template remains one `TimelineBatch`.
`routing.evolve` segments and selects work; `Engine` executes it.

With a configured flux line but no active point on any fast-flux track, the
planner keeps flux at the live DC value and skips flux-history sampling.
Active tracks retain the causal response and passive tails described below.

Fast flux uses `simulate.lines.FilteredFlux` with one loop. The planner samples
its complete causal response until terminal readout, including passive tails.
A 2 ns grid, delayed event sides and the endpoint define the continuous waveform.
Bath levels use interval-midpoint flux on the configured bath grid, quantized
relative to live DC in 1e-3 Phi0 steps. Equal adjacent levels merge.
Ideal constant pulses use abrupt schedule levels without a continuous waveform.
The planner never forces the endpoint back to DC.

A nonterminal readout block with an ADC trigger causes one projective read at
its pulse start. Repeated triggers on that block share one projection and CTMC
path. The shared [readout planner](../../README.md#shared-readout-planning)
uses each receiver's calibrated flight time to pair its window with intersecting
block intervals, including ringdown after pulse end. The last intersecting
block owns the window; its start is unchanged.
`SingleFluxoniumPlan.read_events` retains projective blocks followed by
terminal, with common-origin phases and channel-local grids. An unobserved
terminal block has empty grids but still ends evolution and contributes its
state to integrated counts. Untriggered earlier blocks remain `cavity_drives`;
execution rejects them before evolution. The source does not approximate their
Stark shifts, cavity memory or backaction. All readout uses the DC model even
when flux has not returned to DC.

`SingleFluxoniumSource.prepare` projects into rank-1 states in the retained
DC energy basis. It returns a `ProjectionChain` with first-event populations
and one source-to-target transition table per later read, including terminal.
It does not enumerate outcome histories. Each span evolves required source
states through `routing.evolve`. ADC CTMC jumps during a read affect its IQ only,
not later density evolution. This approximation does not group states by IQ
distinguishability and does not add MIST or active reset. Within one preparation,
templates must have equal projective counts and per-event grid counts.
Conflicts raise `ValueError` naming templates and layouts before evolution or sampling.

`numerics.projection_prune_floor` controls continuation at each point.
A source state whose approximate probability is below the floor at that point
uses an identity transition row there, approximating it as staying in that state.
The finite range is `0 <= floor < 1`; the example supplies `1e-9`.
Zero gives the exact chain, including transitions from zero-probability states.
No probability is discarded or renormalized by this approximation.
Path total variation from the exact chain is at most the sum of that point's
`uncontinued_probability` across transitions.

`SingleFluxoniumPreparation.projection_diagnostics` reports `continued_states`
and `uncontinued_probability` per point and transition. Each row has reads−1
entries, excluding prefix and anything after terminal. `continued_states`
counts adopted solver rows, even when the solver returns identity.
`uncontinued_probability` sums the source marginal on non-adopted rows.
`evolution_calls` counts actual calls including prefixes. Adopted row counts
cannot determine calls, because a row solved for another point may remain unused
at this point. Span reuse digests include continuation densities and absolute
time bounds. `routing.reuse` must validate every span before the source reuses
its preparation, following ADR-0078. Six-fluxonium uses this runner for each cavity.

Without projective reads the source keeps its terminal-only evolution and ADC
sampling path, including RNG consumption.

## Physical and ADC composition

`SingleFluxoniumSource(settings, devices, *, readout_kind="pulse", runtime=SingleFluxoniumRuntimeOptions())` captures the
startup driver object. `snapshot()` reads its current A/V value and checks the
fixed unit and inclusive limits. Registry removal or renaming does not restore
startup values. `model_facts(snapshot)` builds the retained projection, Gibbs
initial density, full-charge drives, directional baths and one physical ADC model.
The charge calibration uses `Re[c*z] = Re(c)*Re(z) - Im(c)*Im(z)`.

Evolution returns densities in DC energy coordinates. The source supplies
explicit `Basis` records to `batch_populations`, then calls
`normalize_populations` as the sole probability repair. Readout state order is
the retained DC energy order. Cavity frequencies include the model owner's
dressed shifts at that DC point. The scalar receiver PSD divided by the sample
interval in ns gives the variance of each independent I/Q component. One
scattering phase is always supplied explicitly.

`preflight(request, snapshot, receivers=...)` plans the complete observation set
of one physical cavity. Pass every ADC's `resources.simulation_schema.Receiver`
calibration in request order. Omitting `receivers` selects the configured
standalone ADC. Classification uses all triggers, even when an ADC observes
only terminal or only herald. Each ADC keeps empty grids for unobserved events.
Preflight checks every template's projective count and each ADC's event/grid
layout without building a model, evolving a density or solving an ADC response.
Conflicts name the ADC, templates and layouts.

`prepare_readouts(preflight)` evolves one common projection chain, or a terminal-only
`ProjectionReadout`, and returns
all `channels` and `raw.batches` in receiver order. ADCs observing the same event
share its CTMC path in raw and decimated sampling. Their receiver noise remains
independent. `ConditionalSums.event_indices` retains original logical event IDs,
so a terminal-only ADC does not relabel terminal as event zero. Preflight binds
the current settings and snapshot. Changing source settings before preparation
raises `ValueError`; request arrays must remain unchanged between those calls.

Standalone `prepare(request, snapshot)` uses the same owner with one receiver.
Its `channel` property returns that receiver. Multi-ADC callers use `channels`;
asking for `channel` when several receivers exist raises `ValueError`.
No terminal marginal can replace `raw.readout` when sampling projection histories.

Integrated rounds use ADC `round_statistics` and `PreparedRawShots`.
Decimated rounds use ADC `sample_traces`. All three paths start each read from
vacuum. New preparations run the
[ADC residual-field diagnostic](../../../simulate/adc/README.md#residual-field-between-reads)
once on the physical line. It reports request point numbers unless the caller
supplies an acquire point map. Residual fields do not affect simulated IQ or
qubit evolution. No environment-owned random sampler,
synthetic second cavity or alternate IQ generator exists. QICK owns averaging
and round hooks. The binding paces each round to
`time_scale * reps * sum(point timeline duration + relax_delay)`.
`numerics.time_scale` defaults to 1.0 (physical time); zero disables waiting.
For integrated acquisition, the engine checks Stop at cooperative evolution
checkpoints and the binding checks it during pacing. Acquisition discards the
interrupted round and retains completed rounds. ADC sampling remains synchronous.

### Readout photon limit

At the current DC point, the model supplies the retained energies `E_k` and
the dimensionless charge matrix `n_jk`. The critical photon number for
level `k` is `n_crit,k = min_(j≠k,±) (E_j − E_k ± f_r)² / (4 |g n_jk|²)`.
The minimum uses the bare cavity frequency `f_r`, the full-charge coupling
`g`, and both rotating and counter-rotating terms. Zero couplings do not set
a limit. All frequencies in this formula use GHz. Single and integer fluxonium
share this calculation but calibrate `c_k` separately for each level in each
preset. A level without a calibrated value uses `c_k = 1`. The integer startup
passes `readout_preset="integer_fluxonium"` to select its R1 warning name and
calibration. There is no YAML field for `c_k`. See the [mechanism catalog](../../README.md#mechanism-catalog).

At each readout start, check only levels with at least 1% population.
Each such level `k` has its own limit `n_max,k = c_k × n_crit,k`. Compare
it with that level's steady-state photon count
`n_bar,k = (κ_ext/2) |A|² / ((κ/2)² + (2π(f_d − f_r,k))²)`.
Here `A` is the calibrated, compiled incident amplitude, `f_d` is the
drive, `f_r,k` is the dressed cavity frequency, and `κ = κ_ext + κ_int`
in ns⁻¹. Shaped readout uses its peak supported amplitude. The diagnostic
compares tones separately. It does not re-solve the field or change the
returned IQ.

If any checked level has `n_bar,k > n_max,k`, acquire end emits one
`UserWarning` per exceeding cavity. It names the cavity and the level with
the largest `n_bar,k / n_max,k` across the acquire. It reports that level's
photon count, limit, strictest neighboring level and gain scale
`sqrt(n_max,k / n_bar,k)`. It also lists the peak population of each level
that reached 1% at a readout start.

## Coherence drift and simulated time

`zcu_tools.simulate.drift.LogOU` owns the numeric log-OU transition and accepts
only numeric parameters and an RNG. This environment's `drift.CoherenceDrift`
composes loss streams, freezes acquisition settings and writes private truth.

The optional top-level YAML `drift` section selects independent log-OU processes:

```yaml
drift:
  q_cap: {sigma: 0.15, tau_s: 3600.0}
  xqp: {sigma: 0.3, tau_s: 7200.0}
  aphi: {sigma: 0.1, tau_s: 3600.0}
```

Omit `drift`, or set it to null, to keep constant losses and disable truth I/O.
Each selected loss must be positive. Omit an individual parameter to keep it
constant. `sigma` is the stationary standard deviation of ln(loss), and `tau_s`
is correlation time in seconds. The stationary log mean is ln(the YAML loss),
not a promise about its linear arithmetic mean. Every new environment starts
at the YAML losses. The first acquisition fixes the OU time origin and uses
those values. Later acquisitions use the exact transition over elapsed time.

One environment owns one `SimulationClock`. Its time is monotonic wall seconds
plus a nondecreasing offset. After each completed round, the clock adds
`max(0, unscaled physical duration - actual wall duration)`. Actual duration
includes snapshot, computation and pacing sleep. Cancelled or failed rounds add
no offset. Idle wall time advances the clock. `time_scale=0` skips sleep without
losing physical time. A new environment resets the offset to zero.

The binding calls `begin_acquire` at admission, before request construction.
`open_acquire` consumes that preparation without resampling. Standalone source
callers can call `open_acquire` directly to sample once. All sweep points and
rounds share the acquisition's effective losses, while live DC snapshots still
refresh each round. Independent streams derived from the acquisition root seed
do not consume ADC sampling randomness. Repeatability requires the same time
sequence as well as the same root seed.

Enabled drift writes one JSONL row per acquisition to
`~/.local/state/zcu-tools/simulation/single-fluxonium/<session>/truth.jsonl`.
Builder `truth_log=Path(...)` selects another file. Standalone sources use
`runtime=SingleFluxoniumRuntimeOptions(clock=..., truth_log=...)`. Each row contains
`session`, `sim_now` in seconds, UTC ISO `wall_time`, `q_cap`, `q_ind`, `xqp` and
`aphi`. Session UUIDs distinguish restarts even when a caller reuses a file.
I/O errors propagate. The log stays on the simulation side, outside Run, GUI,
MCP and Labber metadata. `clock=SimulationClock(...)` provides a wall-clock
injection point for offline callers.

`drift.LossRow` and `drift.write_truth` own the shared single/six/FTF JSONL format
and append operation. The optional `qubit` key identifies a named circuit or FTF
loop. Loss rows allow null q_ind/xqp for circuits without those channels; a
standalone single source omits the qubit key. Each environment owns its session
and path. The writer creates parent directories and propagates serialization
and filesystem failures.

## Reuse and lifetime

`open_acquire(request)` invalidates the preceding session. `sample_round` and
`execute` propagate numeric and ADC errors without partial results.
Invalidated sessions and closed sources raise `RuntimeError`. Direct callers
serialize source methods. `close()` clears structure, models, plans and routing facts,
invalidates the session and leaves caller-owned drivers untouched.

A standalone source uses an Engine with 4 MiB of routing facts.
Composing environments pass an exclusive Engine through immutable
`SingleFluxoniumRuntimeOptions(engine=...)`. The source closes that Engine.
The six-cavity environment divides its environment-wide routing allowance
through this entry point. Conditional ADC solvers live only for the current
preparation. The standalone acquire session owns the
[ADC raw plan memo](../../../simulate/adc/README.md#integrated-raw-shots).
It retires that memo on batch invalidation, managed acquire exit, matching
direct finish, a new acquire or close. The binding's completion callback
retires the memo even when telemetry and debug capture are both disabled.
It runs finish diagnostics only if either is enabled. Six-fluxonium binds
without a plan memo.

The source retains one loss-independent structural generation and one complete
noiseless preparation. The structural key excludes q_cap, q_ind, xqp, aphi and
drift configuration, but includes all other settings, DC values and numeric
versions. The physics owner retains the Hamiltonian projection, eigensystems
and dressed readout frequencies. Loss changes close the old ModelSource and
discard full models, plans and preparation. Rates are rebuilt from the current
acquisition's frozen losses. Temperature, DC, truncation or other structural
settings changes discard structure too. No dissipative propagator or density
survives a loss change through this reuse. See [ADR-0078’s preparation lifetime](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime).
Keys include settings, the full snapshot, backend/numeric versions, layout,
all borrowed control/readout arrays and every waveform sample/time. Buffers are
reread on each lookup. `routing.reuse` checks the same allowlist used to evolve the spans.
Noise, counts, round identities and measured IQ are never cached.
Projection continuation densities exist only while preparing the spans of one
timeline. No later shot, round or acquisition starts from a previous outcome's
terminal density. Reuse of immutable projection chains, unprojected populations and
conditional sums follows the complete-preparation rules above. It does not
carry forward a sampled herald result.
Reassigning `source.settings` to validated settings changes the snapshot's
settings identity and clears preparations on the next lookup. It does not
replace the startup driver or reset its value.
Delivered raw sources retain their own immutable inputs after another acquire,
cache eviction or source close. Repeated materialization returns fresh arrays.
