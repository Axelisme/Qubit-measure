# Six independent fluxonium cavities

**Readers:** framework-dev, lab-author, agent. Build and acquire six independent cavities through the normal simulation SoC.

[ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#真實-acquire-與模擬邊界) keeps
simulation admission in the Program mixin. Six validates the compiled generator
events and ADC routes against [its own wiring](#routing-and-acquisition).
[ADR-0078’s preparation lifetime](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime) covers routing history and preparation; [ADR-0094’s raw boundary](../../../../../docs/adr/0094-simulation-readout.md#integrated-raw) covers raw sampling.
[ADR-0084](../../../../../docs/adr/0084-simulation-integer-time-base.md) defines integer request timing and physical-time conversion.

`six_fluxonium(configuration, *, soccfg, workers=1, clock=None, truth_log=None, history=None, families=None)` accepts `SixFluxoniumSettings` or a YAML path and
returns `SimulationEnvironment`. The builder creates seven addressed FakeDevices
in A, `Q1_bias` through `Q6_bias` and `coil_bias`. Each local line affects only
its own circuit. The shared coil affects all six, with each circuit's own
current offsets and periods. There is no local-line crosstalk, joint Hilbert
space or fast-flux input. Construction does not evolve states, warm numeric
caches or open hardware. Required `soccfg` comes from caller-owned board YAML
through `program.load_soccfg`. It supplies the mux and ordinary channel
capabilities independently of the physical model settings.

Every round captures all seven native currents without changing the devices.
The six owner computes `(I_coil - coil_offset)/coil_period +
(I_local - offset)/period` for each circuit. It passes that fixed reduced flux
as the corresponding `SingleFluxoniumSource`'s `offset_phi0`, with zero
`flux_per_unit` and a single-value local-current snapshot. The single backend's
schema and physics stay unchanged. Its preparation keys include the resulting
settings and local snapshot, so changing either contribution refreshes physics.
The outer `EnvironmentSnapshot` retains all seven raw currents and the full
six-system settings identity. Bound drivers survive registry removal or rename;
no acquisition restores startup currents.

The environment needs no cleanup; see [environment ownership](../../README.md#environment-ownership).
Optional `env.close()` after acquisitions finish releases the six backends and closes all seven DC drivers. Delivered raw sources retain their
noiseless ADC inputs after later acquisitions and backend close.

Pass `history=RoutingHistory()` from `zcu_tools.simulate.routing` to lend one
history to all six model sources, including rebuilt sources. Closing the backend
does not clear borrowed history. With `history=None`, each source owns a separate
history. After acquires drain, `history.clear()` forces fresh solves without
resetting sampling streams, simulated time or model caches.
`families={"t4", "dop853"}` restricts every cavity's evolution spans, including
projective continuations. Each single-cavity source passes the allowlist to
`routing.evolve` and `routing.reuse`. Unknown names raise at construction.
Routing never falls back outside the allowlist. If no allowed candidate can
run, acquire raises; a checked but executable accuracy refusal can still run
with a warning. Omitting both keywords keeps default routing. The factory does
not expose per-segment instructions. Neither control belongs in physical YAML
or program cfg.

`workers` selects each cavity Engine's parallel width across timelines and
keeps the direct-call default of 1. Values below 1 raise `ValueError` through
Engine. The six sources prepare one after another, not in parallel; worker pools
exist only during multi-timeline evolution. No sixfold worker pool runs at once.
GUI startup reserves one host CPU, uses at least one worker, and starts
[background compilation](../../README.md#background-compilation).
Tests, benchmarks and research keep the serial factory default. The startup
policy is defined in [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#gui-simulation-workers).

## Debug capture

`numerics.debug_capture` defaults to false. Enable it to publish one frozen
Engine-input and route manifest after each admitted acquire, including failure.
Every evolve in that acquire shares the same buffer. Telemetry can remain off.
When enabled, telemetry stores the published basename in `capture_file`,
or null when capture is off or publication fails. Capture writes run before
summary construction and outside binding's measured wall time.
See the [shared switch contract](../../README.md#debug-capture) for empty
captures, retention and the cache directory.

## Acquire telemetry

`numerics.telemetry.enabled` defaults to true. The environment writes one
bounded `routing-*.jsonl` row after each admitted acquire. Set `directory` to
choose the output directory; null selects project-root `.sim_telemetry`.
All six sources, routed groups and projective spans contribute to one row.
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

## Cache budgets

Top-level `numerics.routing_cache_bytes` sets the environment-wide routing-facts
allowance, required in YAML. The example uses 4 MiB. Each Engine receives one sixth, rounded down, with at
most five bytes unused. Zero disables routing retention. The value is a
nonnegative integer without a fixed upper bound. Routing reuse also requires
the same source instance.

Engine numerical preparations and ADC solvers are local to their current work.
Single sources retain loss-independent structure and their complete preparation
under the [single-source lifetime contract](../../single_fluxonium/environment/README.md#reuse-and-lifetime).
Models, complete preparations, scratch and GUI/native allocations are outside
the routing cap. It is not a process RSS limit.

## Routing and acquisition

The YAML mux generator binds the six configured mux ADCs. Each qubit's
microwave generator controls only that qubit. The YAML pulse generator binds
its separate pulse ADC for single-tone sweeps. All other channels stay unbound.
At every point, each incident tone and ADC trigger selects the nearest bare
cavity by absolute frequency difference. Distances tied within 1e-9 MHz raise
`ValueError`; the tolerance covers floating subtraction only.

Routing follows frequency, not ADC index or tone declaration order. A pulse sweep
can cross all six cavity partitions. Multiple coherent tones assigned to one
cavity enter its existing single-cavity ADC model together. ADCs observing the
same cavity at the same point share state populations and jump histories.
Independent cavities draw separate streams. QICK retains ADC declaration order,
normalization, software-round averaging and companion sums from decimated traces.

A request uses either the pulse route or mux routes. All reads of one ADC at one
point must select the same cavity. Untriggered cavity drives, missing terminal
tones, unbound controls and ambiguous frequency assignments fail before evolution.
Triggered nonterminal blocks follow their tones into each cavity's complete
observation set. Single's public `preflight` owns classification and validates
every ADC/template layout. Six completes preflight for all routed sources
before any density evolution or sampling. A source requires equal projective
counts and per-ADC/event grid counts across its templates. Conflicts name the
ADC, templates and layouts. Different sources may have different topologies.

Each cavity prepares one complete projection history through single's public
`prepare_readouts`. An ADC may omit herald or terminal observations without
losing their logical event identity. ADC starts every read from vacuum.
The [ADC residual-field diagnostic](../../../simulate/adc/README.md#residual-field-between-reads)
runs once per cavity preparation and reports original acquire point numbers,
not cavity group row numbers. Residual fields do not affect simulated IQ or
qubit evolution.
ADCs observing the same event share its
CTMC path. Independent cavities keep separate histories and sampling streams.
Projection uses rank-1 DC energy states, not groups inferred from IQ separation.
ADC jumps during herald affect IQ but do not feed back into later evolution.
This does not add MIST or data-dependent feedback for active reset. The shared
[readout planner](../../README.md#shared-readout-planning)
pairs each ADC window with block intervals using that receiver's calibrated
flight time.
Each qubit's `numerics.projection_prune_floor` controls continuation at each point.
It requires a finite `0 <= floor < 1`; the example supplies `1e-9`.
A source state below the floor at a point uses an identity transition row there,
approximating it as staying in that state. Zero gives the exact chain.
No probability is discarded or renormalized. Path total variation from the exact
chain is at most the sum of that point's `uncontinued_probability` across
transitions, reported by single's projection diagnostics.
The pulse ADC uses Q1's receiver gain, offset, phase, time of flight and noise PSD.
Its physical cavity and incident-field calibration follow the frequency route.
Q1's seed selects the environment root stream. The largest per-qubit
`numerics.time_scale` multiplies the round's physical duration, computed from reps
and every point's timeline plus relaxation. All six default to 1.0 (physical
time); all must be zero to disable waiting. Stop interrupts pacing at 10 ms checkpoints.

### Readout photon limit

Each routed cavity uses the same
[critical and steady-state photon formulas](../../single_fluxonium/environment/README.md#readout-photon-limit)
as single fluxonium, evaluated at its own DC point. At each readout start,
check only levels with at least 1% population. For each such level `k`,
compare `n_bar,k` with its own limit `n_max,k = c_k × n_crit,k`. Each cavity
has its own per-level calibration `c_k`, not a YAML option. A level without a
calibrated value uses `c_k = 1`. A mux acquire does not add photon counts from
different cavities or count a cavity again for another ADC.

If any checked level has `n_bar,k > n_max,k`, acquire end emits one
`UserWarning` per exceeding cavity. It names the cavity (Q1–Q6) and the
level with the largest `n_bar,k / n_max,k` across the acquire. It reports
that level's photon count, limit, strictest neighboring level and gain scale
`sqrt(n_max,k / n_bar,k)`. It also lists the peak population of each level
that reached 1% at a readout start.

## Independent coherence drift

Each `qubits.Q1..Q6.drift` section accepts the single-fluxonium log-OU settings.
For example, `qubits.Q2.drift.q_cap: {sigma: 0.15, tau_s: 3600.0}` varies only
Q2's capacitive quality factor. Sigma is the stationary standard deviation of
ln(loss); tau_s is correlation time in seconds. Selected YAML losses must be
positive. Omit a parameter to keep it constant, or omit/null the section to
disable that qubit's drift. Drift-off preserves the existing sampling streams.

The environment derives separate drift streams from its Q1 root seed and stable
Q1..Q6 identities, regardless of YAML mapping order or ADC routing. Per-qubit
seeds do not override that root. Each environment starts at the YAML losses.
Admission samples every enabled qubit at the same simulated time, before request
construction. All points, routed receivers and software rounds then use that
acquisition's frozen losses. The public `SixFluxoniumSource.sources` tuple follows
Q1..Q6 order and exposes the effective settings sent to each physical source.

One `SimulationClock` serves the environment and all six sources. Only the outer
binding credits a completed round's unscaled physical duration, once per round.
The credit is `max(0, physical seconds - elapsed wall seconds)`, including pacing
in elapsed time. Idle wall time advances naturally. Zero time scale skips waiting
without losing physical time. Cancelled or failed rounds add no credit.
Builder `clock=SimulationClock(monotonic=...)` injects wall seconds for offline use.

Enabled qubits append one truth row each per acquisition to
`~/.local/state/zcu-tools/simulation/six-fluxonium/<session>/truth.jsonl`.
Builder `truth_log=Path(...)` selects another file. Rows include the shared session,
`qubit` identity, `sim_now` in seconds, UTC `wall_time`, and effective losses.
Truth I/O errors propagate at admission. No truth enters Run, GUI, MCP or Labber
metadata. Drift-off writes nothing. A new environment resets its clock offset and
drift state. Equal roots and acquisition time sequences reconstruct each qubit's
trajectory.

## Bounded statistics

The backend partitions only routing patterns present in the request. It prepares
independent cavity histories and ADC responses on those point subsets.
Integrated mode represents each cavity with a marginal category axis whose
counts sum to reps. Categories need not represent physical shot paths.
The ADC owner's `cumulative_count_bins` preserves each sampled marginal count
on shared sorted cumulative-count boundaries in at most
`1 + sum(axis_sizes - 1)` bins. Each axis size is the maximum category count
width for that cavity, with its retained level count as the minimum.
Without projections, six 21-level circuits still use 121 bins, rather than
`21**6` joint states. This summary represents marginal moments,
not a cross-cavity joint quantum state or a physical joint-shot sample.
Raw retains the complete independent sources through `IndependentRawShots`.
Raw and decimated draws use the ADC owner's physical samplers, not that histogram.
Terminal-only raw, integrated and decimated numeric outputs remain unchanged.
