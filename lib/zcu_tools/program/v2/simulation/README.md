# Explicit acquisition environments

**讀者：** framework-dev。模擬 acquisition 的 request、round 與 raw source 契約。

[ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#真實-acquire-與模擬邊界) separates hardware acquisition, simulation binding and physical environment validation.
[ADR-0094](../../../../../docs/adr/0094-simulation-readout.md#integrated-raw) assigns the RawShots interface to program and raw generation to numeric owners.
[ADR-0083](../../../../../docs/adr/0083-program-macros-and-timelines.md) defines compiled snapshots and the simulation frontend boundary.
[ADR-0084](../../../../../docs/adr/0084-simulation-integer-time-base.md) defines the common integer request time base and pacing conversion.

For a native QICK 0.2.436 `AveragerProgramV2`, import `SimulationAcquireMixin`
from `zcu_tools.program.v2.simulation` and list it before your program base:

```python
class SimulatedProgram(SimulationAcquireMixin, ExistingProgram):
    pass
```

Keep the native constructor, sequence and `acquire` or `acquire_decimated` call.
Pass the environment's paired `soccfg` to the constructor and its `soc` to acquire.
A `SimulationSoc` admits one synchronous call, builds one `AcquireRequest`, and
supplies numeric round data to the acquisition pipeline. An ordinary SoC uses
QICK's original transport. Stepped simulation is not supported.

Native simulation uses QICK's resolved uniform sweeps and acquisition layout,
including reps. After `acquire`, `get_raw()` returns the last completed software
round in ADC declaration order. Each array contains unnormalized integer I/Q
sums with the axes `(*loop_dims, reads, 2)`, including individual reps.

`with binding.acquire(cancel=cancel) as sequence:` admits one call and yields its
zero-based integer sequence. Pass the current Stop query or omit it. Reentry or concurrent entry raises before consuming a sequence.
`SimulationBinding` optionally accepts `SimulationCallbacks(wait_ready=callback)`.
Admission calls readiness with this acquire's optional Stop query, then calls
`on_begin`, before consuming the sequence or constructing a request. Either
failure releases admission and propagates without calling `on_end`. If the
wait observes Stop, the framework acquire raises `StoppedPartialAcquireError`
without consuming a sequence. The environment owns background compilation and
its fallback. To exclude startup time, call `env.wait_warmup()` before timing.

<a id="round-pacing"></a>

`SimulationBinding(..., timing=SimulationTiming(time_scale=0.0))` optionally paces each round to
`time_scale × request_round_time_s(request)` seconds. The helper in [`round_time.py`](round_time.py)
sums template durations and relaxation as Python integers, multiplies by reps,
and converts the total to seconds once via `TimeBase.seconds`. Aggregate totals
may exceed int64 and the per-request ns bound without rejecting a long acquisition.
Timeline durations include readout, pre/post delays and pending ADC activity.
For native QICK, the executed shot tail sets a lower bound on each point's total
because QICK may schedule against a pulse that a jump skips. The total also
covers the physical outputs and body plus one quantized relaxation interval.
If QICK emits no tail delay, there is no separate native relaxation interval.
Structural templates cover every scan point once. The binding subtracts snapshot
and execution wall time, then sleeps only for a positive remainder. Startup
preparation, program construction, raw materialization and round hooks are
outside this budget. Failures during snapshot capture or execution do not wait.
Pacing checks the same Stop query as the backend at intervals of at most 10 ms.
If Stop interrupts pacing after numeric execution returns, integrated acquisition
discards that round and decimated acquisition keeps its trace. Neither starts
another round.

A finite nonnegative `time_scale` of 1.0 follows physical time, 0.1 is ten times
faster, and zero disables pacing. Without an injected clock, zero also skips
round clock reads. The environment builder owns this default, not the GUI.
Generic bindings default to zero; single- and six-fluxonium environments default
to 1.0. See [FTF's round pacing settings](../../../simulators/ftf/environment/README.md#round-pacing).
For a 2 us timeline with zero relaxation, 100 reps and 10 rounds target 2 ms
total. For 25 points averaging 20 us plus 500 us relaxation, 100 reps target
1.3 s per round. Actual wall time can exceed the target when numeric work dominates.

`SimulationBinding(..., callbacks=SimulationCallbacks(on_end=callback))` optionally observes each admitted
acquire after all software rounds, including partial or failed acquisitions.
The callback receives one frozen `AcquireOutcome`. Its `rounds` tuple contains
captured inputs in execution order, including a failed round's input. `wall_s` includes pacing and mixin cleanup, but excludes
readiness, `on_begin` and observer work. The mixin wraps only
`build_compiled_request` in `binding.compiling()`; its elapsed seconds accumulate
in `compile_wall_s` even if construction raises. Installation and execution do
not contribute to compile time. No entered compile scope gives `None`.

<a id="raw-materialization-timing"></a>

`materialize_wall_s` sums the seconds spent generating and detaching raw shots
inside the acquire, including failed calls. It is `None` when no materialization
was attempted. It excludes downstream shot processing. Both fields preserve
measured zeros.
If a later getter materializes retained shots, optional
`SimulationCallbacks(on_materialize=callback)` receives the originating
`acquire_id` and elapsed seconds. `get_shot_result()` publishes only after building
the result successfully; a failure after raw materialization does not publish.
A direct `get_raw()` publishes on materialization as before. The binding measures
both paths without counting mask or result construction. Program has no
knowledge of the telemetry writer or file format. Both callbacks use the same
warning policy.

The binding's acquire body includes request release and active-marker cleanup.
It sets `complete=True` only when that body returns normally. A Stop that returns
partial results is true; zero completed rounds that raise
`StoppedPartialAcquireError` are false. This field does not certify that every
requested round ran. An outer exception handler does not affect the result.
The observer runs after this decision and before admission releases. Ordinary
observer `Exception`s warn at most once and cannot mask acquisition failures,
even under warning-as-error filters. Observer `BaseException`s propagate and
retain an original acquire error as context. Admission releases in either case.
An omitted `on_end` avoids acquire stage clock reads. An omitted
`on_materialize` avoids timing deferred access.
Callers do not supply simulation-only wiring requirements to acquire.
Physical environments route compiled generator events using their own wiring.
Other SoC objects use the original path. Integrated simulation configures the
compiled program and readouts without serializing DAC/weight arrays for
transport. Requested uploads validate int16 envelope and weight dtypes and
require each envelope's sample address plus length to fit the caller's generator
`maxlen`. Equality is allowed. `load_envelopes=False` skips upload validation.
Decimated capture requires each window length to be strictly smaller than the
caller's readout `buf_maxlen`, matching QICK's buffer driver. QICK still checks
the total sample count across reads and executions. Integrated readout length is
not limited by raw-buffer capacity. QICK retains first-compilation ownership.
Hardware and decimated paths keep their original configuration. Shot processing,
hooks, normalization, averaging and Stop still belong to that pipeline.

<a id="completed-round-credit"></a>

`SimulationBinding(..., timing=SimulationTiming(clock=SimulationClock(...)))` optionally tracks physical
time independently of pacing speed. One environment shares one clock. Credit
is `max(0, unscaled physical round seconds - elapsed wall seconds)`. The elapsed
window covers snapshot capture, execution and pacing. Raw materialization and
host processing stay outside that window. For integrated rounds requiring raw,
the binding applies credit only after transport validation, raw materialization
and the final Stop check. Failed or cancelled raw work adds no credit. Between
rounds and acquisitions, wall time advances naturally.
The clock's `monotonic` callable can supply synthetic wall seconds. Generic
bindings do not create a clock; single-fluxonium environments own one. See
[FTF's acquisition clock](../../../simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)
for how that environment supplies and uses its clock.
`SimulationCallbacks(on_begin=...)` runs after readiness and before request
construction. Single-fluxonium uses it to freeze losses once per acquisition.
Preparation failures propagate and release admission without consuming a sequence.
Hardware acquisition does not call the binding or this clock.

## Compiled request builder

`simulation.compiled.build_compiled_request(prog, mode, binding, sequence, routes=soc.routes)`
reads a `CompiledStream` and returns detached numeric slots without calling a backend.
The framework supplies its pre-optimization IR snapshot. Native QICK supplies
resolved instructions and labels with zero-word annotations for the body, loops
and named control. Native `label()`, `jump()` and `cond_jump()` in `_body` use the
same forward jump checks as the framework. Raw ASM does not supply those markers.
QICK builds the sequence once; observation does not change the emitted ASM or binary.
The builder predecodes the stream once and evaluates scan points as independent
array lanes. `LOOP_START` provides resolved register/wave start and step words.
Its `tables` map associates WMEM word addresses and field indexes with rotated
DMEM offsets. Its `register_tables` map associates canonical register addresses
with `offset` and ordered integer `values`. The builder applies each point's
wave fields and time-register values from these definitions.
The metadata shape is owned by the [IR snapshot contract](../ir/README.md#pre-optimization-compile-snapshot).
The builder checks the definitions against the compiled initial words and loop
shells; missing keys or inconsistent metadata raise before request construction.
Reps remain request metadata and are not executed. Marked shot-local loops iterate across lanes with `index < n` masks,
including zero and register-driven counts, without expanding the instruction stream.
A static live-in guard rejects registers or memory that a shot reads before
initialization and also writes across points/reps, even for equal-valued or
unobserved updates. Reading the outer reps counter in the shot is also an
unsupported live-in; sweep indices and shot-local counters remain supported.
Prologue-only constants and shot-local initialization remain supported.
Declared table registers are supported live-ins when their initial values and
closing-shell loads match `register_tables`; arbitrary cross-shot writes remain
unsupported.
The builder also rejects unresolved readout routes. An ADC without a wired
generator route receives an explicit missing-route diagnostic with read and time.
Content after the terminal self-jump is rejected, including unreachable NOPs;
body, cleanup and loop NOPs remain supported.
For a runtime-controlled ADC, the configuration effective at each window start
determines the demodulation frequency. A named config supplies its compiled
physical frequency as the reference for decoding the DDS word. Edits and sweeps
of a wave loaded from that config retain its named source through WMEM and
`r_wave`. If the word effective at a trigger has no named source, the builder
raises `ValueError` with the ADC channel and trigger time. The raw word does not
identify a physical DDS image. Use a named ADC config for that window. No pulse
carrier is needed for frequency decoding; the route checks still apply.
Static-config ADCs retain the full frequency from the shared QICK
`calc_ro_freq` adapter. An omitted or undeclared matched generator contributes
zero mixer offset; the explicit wiring still determines the route.
Wave writes dispatch by `(port, tmux_ch)` across the program's declared generators
and tProc-controlled readouts. For a port with tmux selectors, conf bits 8–15
select the registered user with `(conf >> 8) & 0xFF`. Active lanes must select the same user;
lane-dependent selectors or an unregistered port/selector raise `ValueError`.
A user without `tmux_ch` owns its port alone and ignores these bits for dispatch.
Duplicate keys and mixing users with and without selectors on one port raise
`ambiguous wave output port`. Mux tone masks still use conf bits 0–7.

`DPORT_WR` triggers only declared `dport` readouts whose port and mask bit match.
`TRIG set` triggers each declared `tport` readout on its port. `TRIG clr` records
no read. Both trigger paths use `machine.ref` plus explicit TIME or register
`s14`, and feed the same read registration and per-shot trigger-count checks.
Lane-dependent trigger ports raise `ValueError`.

Runtime readout WPORT commands are instantaneous config updates.
Each readout channel's FIFO uses the maximum of the command timestamp and its
previous effective time, without
wave duration or pipeline delays. Each read uses the last update effective at its
window start. An update inside the open window raises before request construction
if it changes the DDS frequency word or phase word. The comparison uses hardware
words, not the named physical frequency image. An equal-word update is accepted.
Missing start-time config also raises. Shot-local configuration writes must supply every read on that port and
drain before the next shot. A port configured only in the prologue can remain
constant. A read cannot use a prologue or previous-shot config once its port is
mutable in the shot, even when later updates have equal values. Pending FIFO
updates cannot carry across points/reps.
This timing rule is a simulation model, not a sample-exact hardware claim.

`SimulationAcquireMixin` calls this builder for native and framework programs,
passing the bound SoC's routes. Only `SimulationSoc` triggers request conversion.
The core interpreter supports register ALU operations, Z/S flags, DMEM/WMEM and
native sweep/reps shells, marked inner loops and register-selected branches.
Body boundaries distinguish acquisition axes from body-local Repeat counters,
including loops emitted during Module lowering after QICK loop discovery.
Inner iterations produce separate slots and retain their nested coordinates.
Branch dispatch follows compiled register/flag effects and only enters its selected
marked case.

At a top-level `CONTROL_JUMP`, the builder uses the compiled TEST and JUMP
condition to select active lanes. An unconditional jump selects all active lanes.
Each selected lane waits until its own target `CONTROL_LABEL`; other lanes keep
executing. Only active lanes change registers, memory, readout config FIFO,
outputs and reference time. At a label, the live-in check keeps only definitions
shared by every incoming path.

Before building a request, the frontend checks that markers are outside
body-local loops and branches, each author label is unique and at a machine
label, and each marked jump matches its immediate direct or `s15` sequence,
condition and later target. It rejects inconsistent positions, unmarked body
jumps (even in skipped blocks), unknown markers, external flag tests `F` and
`NF`, and conditions that read measurement results.

Each ADC must execute its declared static trigger count in every point/shot;
matching scan totals cannot compensate for a per-shot mismatch. A mismatch raises
with ADC channel, static count and actual count before returning a request.
A declared ADC with no trigger is rejected before request construction; the builder
does not drop the ADC or invent a generator route.
Table lookups and runtime timeline arithmetic use the same register/memory effects,
including selected waveform ends, timeline maxima, floors and reference debits.
ARITH uses signed A/D27, B18 and C32 inputs and rejects pre-adder overflow.
Its bounded result fits signed46; s3 exposes low32 and the configured core source
exposes low/high32. DIV uses unsigned32 quotient/remainder and rejects zero division.
These are simulation models, not claims about unconfirmed DSP or divider boundaries.

Ordinary axis_signal_gen_v6 commands start at the maximum of their timestamp and
the previous command's end on the same generator. Same-timestamp flat-top segments
therefore play consecutively. Generators keep independent schedules. This model
omits dispatcher/CDC/pipeline delays and does not claim sample-exact DAC edges.
Mux commands use their own tone/mask contract instead.
Ordinary zero-output commands emit no event but still occupy their command duration.
DDS output uses a unity envelope. Input output selection, periodic mode and phase
reset raise before request construction. Holding the final sample is accepted only
when that envelope sample is exactly zero. Phase reset would affect later commands,
which requires DDS phase state outside the current numeric event contract.
Do not infer support for every control form or registered experiment from this builder.

### Output amplitude scale

`EventSlot.gain` and materialized `PulseEvent.gain` are the signed compiled gain
word divided by the generator's `maxv`. QICK has already applied its style-specific
gain quantization. DDS output uses `envelope=None`, meaning unity.
Product output stores signed complex I/Q table samples divided by **65536** in
`PulseEnvelope.values`. The samples retain their sign and relative size;
they are not peak-normalized. Multiplying event gain by an envelope sample gives
complex output relative to direct DDS full scale, before carrier phase.
The frontend puts product attenuation in the samples because every physical
consumer already multiplies gain by the envelope. DDS events stay unchanged.
The binding-owned envelope pool includes this sample divisor in its content key.

For ordinary v4/v5/v6 generators, `maxv=32766` and `maxv_scale=1`.
A full envelope peak is `32766/65536 = 0.499969482421875` relative to DDS.
At equal compiled gain words, the DDS/product ratio is
`65536/32766 = 2.0001220777635353`. This is a continuous amplitude model;
it does not emulate each hardware multiply's integer truncation or interpolation
filter transient. Flat-top plateaus and ramp peaks agree within gain-word
quantization, not necessarily bit-for-bit.

The following firmware references use QICK commit
[`d0e456793b77b8ffb741545f9c1a0078921e017a`](https://github.com/openquantumhardware/qick/tree/d0e456793b77b8ffb741545f9c1a0078921e017a/firmware/ip).
Paths in the table start at `firmware/ip/`.

| Generator | Product sample divisor; factor versus the former sample/get_maxv | Firmware source |
| --- | --- | --- |
| `axis_signal_gen_v4` | 65536; `get_maxv/65536` | `axis_signal_gen_v4/src/signal_gen.v:419-435`, product bits `[31:16]` |
| `axis_signal_gen_v5` | 65536; `get_maxv/65536` | `axis_signal_gen_v5/src/signal_gen.v:328-343`, product bits `[31:16]` |
| `axis_signal_gen_v6` | 65536; `get_maxv/65536` | `axis_signal_gen_v6/src/signal_gen.v:341-376`, product bits `[31:16]`, direct DDS selection, shared gain stage |
| `axis_sg_int4_v1`, `axis_sg_int4_v2` | 65536; `29489/65536 = 0.4499664306640625` for driver defaults | Each `axis_sg_int4_vN/src/signal_gen.v:346-374`, product bits `[31:16]` before interpolation |
| `axis_sg_mux4_v1` | No envelope; no additional factor (1) | `axis_sg_mux4_v1/src/dds_top.v:100`, direct DDS |
| `axis_sg_mux4_v2`, `axis_sg_mux4_v3` | No envelope; no additional factor (1) | Each `axis_sg_mux4_vN/src/dds_top.v:113-118` (v2), `108-110` (v3), DDS × tone gain uses `[30 -: 16]` |
| `axis_sg_mux8_v1`, `axis_sg_mixmux8_v1` | No envelope; no additional factor (1) | Each `axis_sg_[mix]mux8_v1/src/dds_top.v:111-116` (mux8), `115-120` (mixmux8), DDS × tone gain uses `[30 -: 16]` |

QICK **0.2.436** `asm_v2.py:1788-1802` halves flat-top plateau gain,
multiplies that half by `maxv_scale`, and applies `maxv_scale` to const gain.
`drivers/generator.py:13,126-147,327` defines `maxv=32766` and the int4
interpolation headroom `maxv_scale=0.9`. `qick_asm.py:946-962` computes
`get_maxv=floor(maxv*maxv_scale)`, so int4's default envelope limit is 29489,
not 32766. The frontend must not apply that headroom again.
`asm_v2.py:1845-1847` adds an int4 flat-top FIR-flush dummy command;
nonzero held final samples still fail the existing steady-output guard.
Amplitude scaling does not add support for that command or model FIR transients.
Other generator types are **未對照**; they are outside QICK 0.2.436's
`QickProgramV2.gentypes` map (`asm_v2.py:1993-2003`). This change does not
add their support or invent coefficients.

Simulation acquisition has one frontend. `build_compiled_request` reads the
compiled stream, including supported instruction effects from native QICK and
framework Module lowering. This does not imply support for every native
operation. There is no runtime frontend selector or fallback. Module lowering
remains part of program construction; acquisition does not interpret the Module tree.

## IR pass behavior

The hardware compiler optimizes IR after capturing the stream consumed by
simulation. These pass rules describe compiler output, not a second simulation
frontend. Pass conditions, compiler output and optimization guards are documented
in the [IR pass reference](../../../../../docs/reference/ir-pass-behavior.md).

## Build and own an environment

An environment file is trusted Python, not a sandbox or a configuration DSL.
For example, save this as `noise_environment.py`:

```python
from pathlib import Path

from zcu_tools.program import load_soccfg
from zcu_tools.simulators.environment import white_noise


def build_environment():
    soccfg = load_soccfg(Path(__file__).with_name("profile.yaml"))
    return white_noise(soccfg, std_adc=1.0, seed=27, routes="all")
```

The caller imports the builder and owns the returned environment. GUI startup
scripts can install its board and register its built drivers through public
facets. The GUI does not load or select an environment or report the board's
simulation identity.

Notebook callers import the same builder and use its returned objects:

```python
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from noise_environment import build_environment


env = build_environment()
readout = PulseReadoutCfg(
    gen_ch=0, ro_ch=0, nqz=1, freq=100.0, gain=0.1,
    waveform=ConstWaveformCfg(length=0.1), ro_length=0.1,
)
builder = TimelineBuilder(env.soccfg, reps=4)
builder.emit(readout.build("readout"))
prog = builder.build()
averaged = prog.acquire(env.soc, rounds=2, progress=False)
raw = prog.get_raw()
```

`SimulationEnvironment` returns `soc`, matching `soccfg`, `devices` and a public
`description`. The builder owns cleanup before successful return. After return,
the environment needs no cleanup: garbage collection or process exit releases it
once nothing references it. `env.close()` optionally closes everything earlier: the backend, then the drivers.
See [environment ownership](../../../simulators/README.md#environment-ownership).
GUI startup hands the board to the GUI with `ctx.soc.install(..., release=env.close)`
and transfers each accepted driver's lifetime to DeviceService; rejected candidates
stay in the environment and close with it. See
[ADR-0064](../../../../../docs/adr/0064-process-startup.md#啟動腳本交付的資源歸-gui). After callbacks and
operation drain, the GUI tries every registered driver once. Failed closes stay
registered with an error; they do not prevent GUI exit or trigger automatic retry.

## Compact timelines and statistics

Each sweep point has one interpreted timeline per acquire, not one per shot.
The adapter interprets the pre-optimization compiled stream over independent
scan lanes and emits numeric templates. Reps and rounds repeat
the same controls. A timeline that depends on rep index fails fast with no
per-shot fallback.

FTF reuses a complete preparation across rounds with the same environment
snapshot. If a round uses the pilot's upper-dimension result for one point, the
next round evolves the whole batch before it can reuse a full-batch preparation.
A changed snapshot requires a new evolution. See [FTF preparation reuse](../../../simulators/ftf/environment/README.md#preparation-reuse).
Each readout state's conditional mean response is computed once per distinct
readout content; populations combine these means linearly.

Integrated statistics carry category counts in `RoundStatistics`. The counts
sum to reps at each point and retain projection noise, but categories need not
represent physical shot paths. Each read and category has noiseless per-shot sums.
Gaussian receiver noise uses the covariance of the sum over reps. Environments
deliver an independent `RawShots` source with retained noiseless inputs and a local
round identity. A joint IQ distribution across reads uses I/Q values paired by
shot index from `RawShots`, not the compact counts or per-read sums.
Requesting shots calls that source without rerunning evolution or the backend.
For ADC-backed rounds, retaining the round inputs does not keep the acquire-local
plan memo active. A getter that needs raw shots can rebuild the plan after the
memo retires. See [ADC integrated raw shots](../../../simulate/adc/README.md#integrated-raw-shots)
for the sampling contract and plan lifetime.
Raw ADC values remain int64, and round indices select distinct sampling streams.
See [FTF compact statistics](../../../simulators/ftf/environment/README.md#compact-statistics)
for the environment's output and [ADC integrated chain statistics](../../../simulate/adc/README.md#integrated-chain-statistics)
for how the event marginals become category counts and conditional sums.

Python loop counts do not grow with shots or sweep points. Template construction,
grouping and sampling use NumPy arrays or numba kernels for point-dependent work.
Python iterates over structural templates and unique content, not individual
points or reps.

## Numeric contract and extension points

`simulate.boundary` owns immutable numeric records. No Module, driver, GUI object
or callback crosses this boundary; `RoundRequest.cancel` is a read-only `is_set()`
query, not a callback. Every request time is an integer tick in its required
`TimeBase`. Array times use int64 without changing point/read shapes. Frequency
is MHz, phase is degrees and gain is normalized DAC amplitude. The builder gathers
tProc, declared generator fabric/envelope and declared ADC output clocks from
soccfg. Undeclared channels do not participate. TimeBase belongs to the request;
adding a declared heterogeneous clock may change tick units, but must preserve
the original channel's physical time grids and output.
Start, duration, trigger, phase origin and sample periods remain integers through
serialization, FIFO admission, window overlap and body-end accounting. Relax delay
uses QICK's compiled tProc-cycle rounding before mapping to the common clock. The frontend accepts supported instruction effects
from native operations, Module lowering and raw assembly, including NOP hooks.
It rejects measurement-dependent jumps, unmarked jumps, body waits/resyncs,
tProc clock reads and cross-shot state carry before backend execution.
Errors identify the instruction class, pre-optimization position and available
loop, case and source context.

Supported controls are Pulse, PulseReadout, MuxReadout, Delay, SoftDelay, DelayAuto,
LoadValue, native repeat/branch, ComputedPulse,
and the existing reset wrappers. Parallel sequences use native
fork/join and preserve compiled emission order. Their register effects follow the
same shot-local and live-in rules as other instructions. Reset wrappers emit
actual pulses only; they do not reset a quantum state. LoadValue compression
does not affect semantic values.

The frontend predecodes the compiled stream once over a NumPy grid of non-reps
points. `AcquireRequest.templates` covers that grid with numeric slots.
Each event slot has point arrays for quantized timing, carrier, phase, signed gain,
envelope selection and activity. Marked inner loops execute with active-lane masks
and retain nested iteration coordinates. Branches select lanes using compiled
registers and flags. Generator and per-read ADC routing checks use these templates.
Reps remain request metadata; their shell cannot update other shot state.

`materialize_point(point)` expands one point into a detached `PointTimeline` for
diagnostics. `PulseEvent` retains signed gain, carrier MHz, phase degrees, source,
nested iteration coordinates and a common phase origin of zero. A nonconstant
`PulseEnvelope` owns immutable complex samples on the actual DAC sample clock.
Consumers interpolate linearly, hold the final sample through pulse end and use
zero outside the event. No per-pulse peak normalization or solver grid is imposed.
Const uses a unity envelope (`None`). Compiled waveform commands determine event
durations and envelope samples. Flat-top ramp and plateau commands retain their
compiled playback order. Template grouping is not a public waveform
decomposition guarantee.

MuxReadout lowers the real compiled mixmux tones into simultaneous EventSlots
on one generator, with one static PFB ADC slot per declared tone. DDS, gain,
phase and demodulation rounding come from QICK's compiled parameters. Tone order
is ADC declaration order; channels are not sorted. The fixed mux compile profile
comes from caller-owned YAML through `program.build_soccfg`, with 1..8 explicit
ADC routes per mux block. Numeric environments
must separately bind every requested route and supply any physical mux response.
For ordinary `Pulse` overlap rules, see [Program: Native operations and named timelines](../README.md#原生寫法與具名-timeline).

`ReadoutWindow` keeps ADC sample counts and integer sample periods independent
of generator duration. Per-point
windows retain trigger emission order, explicit demodulation frequency in MHz,
phase in degrees and the generator association for each read.
The acquire-level windows specify fixed ADC shapes; new consumers use template
arrays for point-dependent timing and demodulation.
`materialize_point` expands one detached point for diagnostics, excluding reps.
Readout plans and environment templates convert integer tick grids to ns through
`TimeBase.ns`; frequency conversion to GHz remains with the physical consumers.
Neither planner resnaps compiled generator support. Drive converts start and
duration ticks separately, keeping equal durations at any onset. Its end is
`start_ns + duration_ns`, within one ulp of the converted absolute end tick.
Readout converts absolute start and end ticks separately.
Physical planners receive the request's TimeBase, and plan/preparation cache keys
include it.

ComputedPulse follows the selected compiled waveform and timestamp effects. The frontend does not pad a selected event to the longest
candidate. `add_table_sweep(name, values)` uses the same top-level axes as
`add_sweep(name, spec)`, with per-point wave fields or time-register values instead
of linear increments. Multiple tables on one loop keep their independent values.
The named loop's closing shell prepares the next values after every iteration,
including shots that do not play that waveform.
The last update restores table entry zero for the next outer loop or repetition.
Each point follows the corresponding scalar program's hardware words.
Linear/table parity additionally requires exact scalar re-encoding of the linear
sweep's actual floats. Truncating fields such as gain can differ by one least unit
on re-encoding; see [program table sweeps](../README.md#查表掃描).
Register and template state belongs to one frontend preparation and is not shared
with another acquire.
The binding retains detached immutable DAC envelopes in a 32 MiB LRU pool across
acquisitions. Every preparation checks current DAC content, normalization, clocks
and flat-top duration; names and program identities are not cross-acquire keys.
The budget includes keys, Python samples and containers. Eviction releases only
pool references, so existing requests keep their immutable envelopes unchanged.
Normal hardware compilation and the native timeline timing policy are unchanged.

- `AcquireRequest` fixes C-order `loop_dims`, `avg_level`, non-reps `point_dims`
  and `point_names`, `reps`, point templates, declared ADC order, trigger-order
  windows and private sampling identity. Every active generator and every per-read
  ADC route must be bound.
- `EnvironmentSnapshot` contains numeric native-unit device values and retained
  model/calibration identity. The environment captures it immediately before
  each round, not in getters or preparation. A successful round hook may change
  the next snapshot. It cannot change this acquire's controls or layout.
- `SimulationBinding(capture_snapshot, execute, backend_version=..., seed=...)`
  coordinates admission and retains `last_request` and `rounds` privately in
  memory. `execute(RoundRequest)` returns `IntegratedRound(statistics, raw)` for
  integrated mode or `RoundSignals` for decimated mode. Mode/result mismatches raise.
  `statistics` is a pure boundary `RoundStatistics`. The raw source implements
  the program-owned `RawShots.materialize(reps, avg_level)` protocol. It may also
  implement `CancellableRawShots.materialize_cancellable(reps, avg_level, cancel=...)`.
  The caller passes a read-only Stop query only for required raw work in the
  current round. Sources do not retain it. A two-argument source still works,
  but cannot check Stop during its synchronous call.
- Integrated statistics contain per-point totals over reps, shared category
  counts that sum to reps, noiseless per-shot sums per read and category, and
  receiver covariance. Categories need not represent physical shot paths.
  The adapter validates and detaches these arrays. Each SimulationSoc retains
  at most 64 KiB of successful
  conditional-sum/covariance validation certificates, keyed by shape, dtype and
  exact bytes, not borrowed array identity. Counts, layout and noisy totals are
  checked each round, and every returned array is detached even on a certificate
  hit. Certificates live with the SoC and do not cross the acquisition/backend boundary.
  Fixed request layouts and integrated normalization metadata are prepared once
  per acquire; this never freezes snapshots or certifies later backend values.
  <a id="raw-materialization"></a>Without registered shot masks, a reducer or a
  threshold, it divides totals by reps and readout length, removes QICK offsets
  and moves reads first without allocating `acc_buf`. Program requests raw shots
  for thresholding, registered shot masks or a reducer. Masked rounds use the same
  [host masked average](../../README.md#registered-shot-masks) as hardware.
  Hooks receive the running mean of completed rounds. `acquire_summed` uses the
  same stateful reducer as hardware. Each completed round supplies visible ADCs as
  float64 `(points, reps, reads, 2)` IQ without offset subtraction, along with
  the bool `(points, reps)` keep mask. Compact totals alone do not determine
  either the normalized per-shot IQ or the mask.
  Herald and terminal reads retain paired outcome histories. Read-axis labels
  and classifiers follow the [program contract](../../README.md#summed-acquisition).
  Round hooks and the Schedule converter receive reducer outputs without averaging.
  Readout optimization uses the same `acquire_summed` path with third-order IQ sums.
  Getters for completed rounds reuse cached shots or materialize from the
  retained source without the active Stop query, even in a round hook. The
  environment owns signal, noise, rounding and loop layout. Every source call returns fresh arrays with
  shape `(*loop_dims, reads, 2)`, keyed by requested ADC indices. Sources retain
  their noiseless inputs beyond backend borrows, cache eviction and subsequent
  rounds. Equal inputs, identity and numeric/RNG versions reproduce shots.
  Wrong reps/layout, invalid values and overflow raise ValueError. Numeric solver
  failures may raise RuntimeError. Raw is not shifted to fit the independently
  drawn direct totals. Getters cache the detached last-round arrays and never
  rerun a backend. See [ADC raw sampling](../../../simulate/adc/README.md#raw-sampling)
  for the sampling contract and callers.
- Decimated IQ has shape `(execution, read, sample, 2)` and contains float64 ADC
  samples. Last axis is I/Q. Backend arrays are borrowed until the adapter copies
  them. Missing, duplicate or extra ADCs, wrong shapes and nonfinite values fail.
- The adapter orders channels, sums companion raw from the same decimated trace,
  and applies nearest-even int64 rounding. Overflow fails instead of wrapping or
  clipping. QICK divides integrated sums by readout length and averages only at
  its existing levels. Decimated acquisition averages software rounds, not reps.

`white_noise(soccfg, *, std_adc, seed, routes)` requires every input. It selects independent,
zero-mean Gaussian I/Q per channel/sample. `std_adc` is finite, nonnegative and
measured per ADC sample. Integrated sums use standard deviation
`std_adc * sqrt(samples)`. Compact totals include receiver variance and reps/12
rounding variance per component. Zero produces exact zero, without rounding noise.
It models no pulse response. The root seed is supplied or generated once.
Integrated totals use PCG64 with
`SeedSequence([root_seed, acquire_sequence, round_index, 0])`; deferred raw uses
stream suffix 1. Decimated draws retain the three-component seed sequence.
NumPy, backend and derivation versions are retained. Admitted calls, including
failed or stopped calls, consume distinct sequences. Deferred getters reuse the retained round's sampling identity.
Recreating an environment with the same seed and call sequence reproduces results
within the recorded library versions.

`step_rounds=True` fails before request construction or sequence admission for
both simulation acquisition modes. Reentry on the same program or bound SoC fails
before overwriting the active call. `finally` releases call-owned buffers and
admission on normal return or exception. In both modes, the SoC holds the
acquire's Stop query until it releases the request. `RoundRequest.cancel`
passes it to the backend for cooperative checks, with no fixed Stop latency.

`SimulationSoc.run_round()` keeps integrated results compact by default. A Program
that requires raw opts in; QICK `start_readout()` also opts in for accumulated
transport and enables `poll_data()` only after success. For those rounds, the SoC
validates statistics and raw, builds transport buffers and checks Stop before the
binding credits the clock. The SoC then publishes the round and advances its
index. Cancellation or raw failure leaves the previous published round and index
intact. Required raw is drawn once; the SoC and Program have independent writable
buffers. QICK signatures and poll format are unchanged.

If round retrieval or required raw raises `Cancelled`, the simulation mixin
reports the interrupted round to [`EarlyStopMixin`](../../README.md#summed-acquisition)
without setting or requiring the caller's Stop flag. `EarlyStopMixin` discards the
interrupted round and raises `StoppedPartialAcquireError` at finalization if no
round completed. A Stop observed after publication does not roll back transport.
Successfully processed rounds still count, and no new round starts. Non-cancellation
raw errors and processor or hook errors still propagate. Decimated acquisition
retains the trace when Stop interrupts only pacing. A backend `Cancelled` in
native decimated acquisition propagates to the caller. Framework decimated
acquisition averages the completed traces, or raises `StoppedPartialAcquireError`
if no round completed. Warmup and hardware acquisition are unchanged.

The simulation binding keeps its identifier, backend/RNG versions and round
requests for diagnostics. Run provenance does not read the binding. Seeds,
device-round inputs and model content stay out of normal GUI and MCP metadata.
Physical environments can publish a separate [debug capture](../../../simulators/README.md#debug-capture).

General program classes depend on the public mixin entry, not frontend, binding,
signal-packing or SoC internals. `.importlinter` enforces that direct dependency
boundary while allowing the entry to delegate internally. The
`program-simulation-imports` contract prevents the rest of Program from importing
`zcu_tools.simulate` or `zcu_tools.simulators` directly. The framework-wide
`framework-no-simulators` contract still forbids dependencies on
`zcu_tools.simulators`, including from this package. `simulators.environment`
composes program and device capabilities. Numeric backends depend on core records,
not on program or GUI owners.

### Mock clock example

Mock 時鐘的公共頻率為 43008 MHz。對應的 tProc、fabric、ADC、envelope 週期為 100、112、140、7 ticks。ADC output 為 76.8 MHz 的 FTF 配置，其 ADC 週期為 560 ticks。

這些數字只適用於這些 mock 配置，不是 request 的固定參數。公共時基的計算與適用範圍見 [ADR-0084](../../../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)。
