# Physical simulator models

**Readers:** framework-dev, lab-author, agent. Build and own offline environments. Locate model configuration and numerics.

[ADR-0072](../../../docs/adr/0072-module-boundaries.md) defines model placement and framework dependencies.
[ADR-0078’s Evolution boundary](../../../docs/adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution) and [preparation lifetime](../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime) cover how environments use the numerical engine.
[ADR-0084](../../../docs/adr/0084-simulation-integer-time-base.md) defines integer request times.
[ADR-0086](../../../docs/adr/0086-simulator-charter.md) defines simulator scope and mechanism admission.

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
source-line response, component Hamiltonians and the `warmup_njit` decorator
and targets. `simulators` owns the environment bundle, white-noise factory,
background compiler launch and wait, and shared readout planning (ADR-0072).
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
Callers need no cleanup. The backend holds only process-local memory and OpenCL
handles. Once nothing references the environment, its `soc` or binding, Python's
cyclic garbage collection reclaims the backend. Process exit also reclaims it.
Simulated `FakeDevice.close()` is a
no-op, so the device manager needs no cleanup either. A caller that registers a
real driver in `devices` closes that driver itself.

`environment.close()` is optional and closes everything at once. It releases
the backend, then closes every driver in `devices`, even if backend release
fails. It neither waits for nor ends background compilation. Call it, for example, before
rebuilding a large model in the same Notebook process. It does not cancel
acquisition. Do not start another acquisition on the closed environment. To
close only the drivers, call `environment.devices.close_all_devices()`.

GUI startup hands `soc` to the GUI with `release=environment.close` and moves
each registered driver out of `devices`. The GUI owns both; at shutdown it
uninstalls the SoC, which calls `close()`, then closes its drivers. See
[ADR-0064](../../../docs/adr/0064-process-startup.md#啟動腳本交付的資源歸-gui).
A backend that acquires resources visible outside the process, such as a child
process, shared memory or an open file, registers its own finalizer at that
owner instead of relying on `close()`. Builders remain responsible for cleanup
before they return. See [ADR-0097〈獨立模擬的組裝與清理〉](../../../docs/adr/0097-simulation-environment.md#獨立模擬的組裝與清理).

`zcu_tools.simulators.environment.white_noise(soccfg, *, std_adc, seed, routes)`
uses independent Gaussian I/Q samples with standard deviation `std_adc` in ADC units.
Routes are `(generator, ADC)` pairs or `"all"`. Use an integer seed to replay the
same acquisition sequence, or `None` to choose a random root once. This factory
binds `simulate.white_noise` to Program's acquisition formats and models no pulse response.
See the [white-noise example](../../../zcu_lab/simulation_envs/white_noise/README.md).

`zcu_tools.simulators.environment.load_environment(path)` runs a trusted Python file
and calls its zero-argument `build_environment()` once. It requires a returned
`SimulationEnvironment`. It neither discovers files nor sandboxes the builder.

## Background compilation

All four physical GUI startups call `env.start_warmup()` after building the
environment (see [ADR-0097](../../../docs/adr/0097-simulation-environment.md#背景編譯)). Factories do not start it. The first call across all
environments in a Python process starts one separate interpreter and returns
without waiting. It compiles the [declared targets](../simulate/README.md#declare-background-compilation-targets)
into the cache shared with the original process. If the first caller is FTF
with `dop853` allowed, it also requests OpenCL programs for its retained state
count. Other dimensions still build on demand.

`env.wait_warmup()` returns `None` if this process never started compilation.
Otherwise it waits for a terminal `WarmupStatus`: `state="ready"` and no error,
or `state="failed"` with the reason also logged. Acquire waits after admission
and before assigning the RNG sequence. Stop abandons the wait without stopping
the compiler or advancing the sequence. A failed compiler does not stop Run;
missing code compiles on demand. Call `env.wait_warmup()` yourself only if a
caller-owned timer should exclude the wait.

On Linux and Windows the worker watches a private pipe from its parent. The
OS closes the writer when the parent exits, even on forced termination, and
the worker exits on EOF. Neither GUI nor Notebook shutdown waits for compilation.
Linux normal and forced exit are tested. Windows has not been exercised here.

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
once per point and layer. In all environments, ADC starts each read from vacuum
and does not carry residual field. At preparation, environments call the
[ADC residual-field diagnostic](../simulate/adc/README.md#residual-field-between-reads)
once per physical line with acquire point numbers. It uses the owner's pulses,
even for reads omitted by the ADC, and does not depend on the output mode.
ADC samples one chain per shot for raw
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

## Mechanism catalog

The catalog records the scope rulings, not a list of callable features. "Pending"
marks work that has not landed. The values apply to the stated frozen inputs,
not to lab hardware or other working points. See [ADR-0086's mechanism labels](../../../docs/adr/0086-simulator-charter.md#機制標籤)
and [support grid](../../../docs/adr/0086-simulator-charter.md#支援格與模擬器邊界).

**Rule.** Retain existing mechanisms. Each read starts from vacuum. ADC estimates
the residual cavity field only to warn about short gaps. Try a Purcell-based
approximation for MIST first. Admit it
only if the full Run, including table calculation, slows by less than 2x;
at 2x or more, look for speedups before asking for a ruling. Report the
estimated absolute full-Run time before and after.

**Example.** If the first read leaves at least 0.01 estimated photons at the
start of the second read, ADC warns. Neither that field nor ADC jumps from the
first read change the model for the second read.

**Scope.** These scope decisions apply to FTF, single fluxonium, six fluxonium
and integer fluxonium until new evidence reopens a decision. Integer uses the
single-fluxonium backend. Do not add mechanisms that need unavailable external
inputs to decide their impact.

**Rejected options.**
- Carry the residual field into the next read's IQ: integrated statistics
  require transition categories for successive read states. For the FTF
  `readout_chain_t1` manifest row (31 delays, 1,000 reps, 6 rounds), the full-Run
  median of four interleaved Runs at `fbcee9978` was 1.053× the median of four
  baseline Runs at `258670daa`. That falls within the same Colab VM's observed
  same-version variation (max/min up to 1.263×). In those four pairs, readout
  was always slower (+0.53 to +2.36 s); its medians differed by about 1.5 s.
  We retained only the warning: modeling the residual field in IQ was not a
  primary requirement, and state-pair categories leave less room for
  readout-chain speedups.
- Carry ADC jump history into later qubit evolution: the jump effect did not
  pass the impact gate in the tested cases.
- Drop MIST before trying a cheaper model: try the Purcell proxy and measure
  the full cost before ruling it out.
- Add an explicit cavity Fock dimension: the cost estimate does not fit
  sweep experiments.

**Basis.** User rulings on 2026-12-05, 2026-12-06, 2026-12-07 and 2026-12-08.
The original discussions are not in Git.

| Label | Mechanism and environments | Impact | Cost | Limits and status | Inputs or owner |
| --- | --- | --- | --- | --- | --- |
| Supported (existing) | Markov bath, dephasing, numerical drift, source-line response, rank-1 DC projection and ADC CTMC in FTF, single and six; integer shares single | No additional estimate. | No incremental timing. | Herald ADC CTMC jumps affect IQ only. White noise does not model pulse response. | [Numerics](../simulate/README.md), [FTF](ftf/environment/README.md), [single](single_fluxonium/environment/README.md), [six](six_fluxonium/environment/README.md), [integer](../../../zcu_lab/simulation_envs/integer_fluxonium/README.md) |
| Supported | Secular coherence transfer in FTF | In the historical four-default-model estimate at `e13f88081`, removing transfer changes the pair-complete Ramsey T₂ by 28.74% for FTF Q1 and 29.77% for Q2, and by less than 10⁻⁵% in single, six and integer. | [Shaped-drive A/B](#shaped-drive-coherence-transfer-measurements) at `5b0c32f911` → `9edd60cfe`: the 51-point FTF Run took 35.648 → 41.936 s (1.176×), with the same routing. Both shaped-drive scenes meet the `2e-3` density error limit. [Continuous-flux A/B](#continuous-flux-coherence-transfer-measurements) measured 1.009× and 1.011× in two FTF Runs. Both continuous-flux scenes meet the `2e-3` density error limit. See also the [fixed-flux driven comparison](#driven-coherence-transfer-measurements), [single-tone plateau comparison and warm Run](#single-tone-plateau-coherence-transfer), [two-tone Floquet evidence](../../../tools/data/family_pareto/README.md#雙音-floquet-重驗), and the [gate and common-frame comparisons](#gate-and-common-frame-coherence-transfer-measurements). The [full Runs](#gate-and-common-frame-full-runs) measured 1.120× for `freq_gain` and 1.038× for `chevron`. | The [secular bath owner](../simulate/evolution/README.md#algorithm-ownership-and-reuse) supplies coherence transfer to the migrated families, including single-tone `floquet_period` and two-tone `floquet`. Unmigrated secular paths still use element-wise decay. | [ADR-0078](../../../docs/adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner), [undriven `t4` measurements](../../../docs/discussions/2026-12-06-secular-coherence-transfer.md#後記2026-12-07-重量與速度驗收) |
| Supported | Purcell loss on all retained transitions in FTF, single, six and integer | In [default-DC comparisons](#purcell-measurement-inputs), Purcell adds 12.54% to the intrinsic 0→3 linewidth for FTF F2 (`e357af4e6`), 21.83% for six Q6 (`0499d6a14`) and 1046.72% for integer (`5944106ba`). At `0499d6a14`, separately calibrated integer STIRAP gives final P₂ of 0.9384 without Purcell and 0.8416 with it, an 11.50% difference relative to the with-Purcell value. | In paired default 0→3 frequency sweeps with 31 points, 1000 reps and 10 rounds, mean full Run including model construction was 11.625→11.398 s for FTF (0.9805×), 13.381→13.333 s for single (0.9964×), 13.514→13.910 s for six (1.0293×) and 12.360→12.364 s for integer (1.0003×). Six's 2.93% increase is smaller than its 8.49% same-version repeat difference. | FTF treats two independent cavity baths at second order, which requires the coupling magnitude to be much smaller than the detuning. It omits shared-line cross-damping. Single, six and integer retain the legacy 0↔1 rates. For other transitions, they assign every bare label a distinct dressed state by maximum total overlap. Strongly mixed labels still get rates from their assigned states rather than being skipped. Dressed Fock cutoff convergence was checked only at default DC points. Neither method adds cavity Fock states to the evolution. | [Measurement inputs and scope](#purcell-measurement-inputs), [FTF physics](ftf/physics/README.md), [fluxonium model](../simulate/fluxonium/README.md). |
| Supported (conditional) | MIST in all four environments | On the FTF F2 `chain_power` guide point at `3b51c35` (7.079687937 GHz, 2100.801 ns, n̄=447.75), the finite-pulse transition probability is 59.04%. | The FTF Form fixture at `e13f88081` used 31 gain points and 2000 reps. The sampling-only proxy adds 0.551% at 10 rounds and 0.888% at 20 rounds. An affine fit projects 2.115% at 320 rounds; this is not a full-size measurement. A semiclassical Floquet calculation takes 14–29 s per environment for a 610-point table at `3b51c35`, separate from sampling. The three non-FTF estimates use the FTF denominator. | Pending. Include table calculation in the full Run before deciding admission. Report the estimated absolute full-Run times before and after adding MIST. If it slows the Run to 2× or more, look for speedups before asking for a ruling; prefer Not modeled for single, six and integer. The old `chain_power` fixture has been removed; its timing does not apply to a current Run. | [FTF default](../../../zcu_lab/simulation_envs/FTF/default.yaml), [timing tool](../../../tools/experiment_wall_time.py), [FTF environment](ftf/environment/README.md) |
| Not modeled (warning only) | Residual cavity field between reads in FTF, single and six; integer shares single | In a toy with n̄=1 and gap 5/κ, at `55fd73d2` for FTF and `de076f5488` for the other environments, adding the residual field lowered second-read assignment by about 10% in FTF, single and six and by about 0.5% in integer. The toy used a 1030 ns drive, a 1000 ns ADC window starting 15 ns after drive onset, g/e separation 1 √photon and receiver σ=0.2 √photon. It does not bound the error for other pulses or working points. | The withdrawn IQ implementation needed 24² transition categories in FTF. For the FTF `readout_chain_t1` manifest row (31 delays, 1000 reps and 6 rounds), one unoptimized Run at `8f0bba50f` took 1.475× the median of three preceding vacuum baseline Runs at `258670daa`. The optimized version `fbcee9978` and warning-only version `b5b953bf6` took 1.053× and 0.992× the same baseline commit, respectively, in a later interleaved comparison of four Runs per version using medians. Each batch used one Colab VM, one worker and cold caches. The largest same-version max/min in the interleaved batch was 1.263×. Compared with `258670daa`, readout at `fbcee9978` was slower in each of those four rounds and its median was 1.479 s higher. | The [ADC warning](../simulate/adc/README.md#residual-field-between-reads) fires when the estimated field from the preceding read leaves at least 0.01 photons at the next read start. Each read still starts from vacuum. The warning does not model effects on IQ or qubit evolution. We withdrew the IQ implementation because residual-field modeling was not a primary requirement and state-pair categories leave less room for readout-chain speedups. | [Residual-field attempt and timings](../../../docs/simulator-attempts/2026-12-09-readout-residual-field-carry.md#實測). |
| Not modeled | Readout jump continuation | The mid-sequence read toy leaves the unconditional transition marginal unchanged. At `e13f88081`, in a 1 µs window with σ=0, the exact maximum conditional flip differences for single, six and integer are 0.250%, 1.271% and 0.577%. FTF's absolute 95% CI bound from 1 million Monte Carlo samples is 5.98%. | No full-Run timing; the impact did not pass 10%. | This proxy omits receiver noise and does not establish real IQ correlations. Actual mid-sequence read statistics still need read windows, timings and IQ inputs. | [Defaults](../../../zcu_lab/simulation_envs/README.md), [shared readout planning](#shared-readout-planning) |
| Not modeled | Static TLS, quantified for FTF | At `3b51c35`, 100,000 prior draws per default FTF qubit give relative T1 changes with medians 15.62% and 16.24%, and 5th–95th percentile ranges 1.71%–72.16% and 1.75%–72.81% for F1 and F2. | At `3b51c35`, two clean paired T1 Run ratios are 0.962 and 0.971 for 101 points over 0–150 µs, 1000 reps, 10 rounds and seed 123. The proxy adds a fixed rate but no TLS list parsing or time state. Environment assembly changed; remeasure before using the cost for a current Run. | A roughly 16% increase in bath loss has the same T1 effect at one point, so this is parameter error. No flux-dependent T1 dips. Non-exponential T1 and upward rates are unestimated. The other environments lack device TLS inputs. | [FTF default](../../../zcu_lab/simulation_envs/FTF/default.yaml), [FTF physics](ftf/physics/README.md), [TLS prior](https://arxiv.org/abs/2503.16381) |
| Dropped | Explicit cavity Fock states | The Fock toy measures when each level's cavity pull departs from its dispersive value by more than 5% of the cavity linewidth. | At `43b169f`, one shared Fock response per qubit and branch added a median 167.127 s to a six-fluxonium 100,000-shot baseline of 12.174 s. The median ratio was 14.729× (13.961–20.090, three pairs). This measured a historical prototype, not the warning or a production A/B. | Keep the dispersive model. At each readout start, compare the steady-state photon count of each level with at least 1% population against its own `c_k × n_crit,k`. Warn once per exceeding cavity at acquire end. See the [formula and per-cavity calibration](#dispersive-readout-photon-limit). | [Fock toy](../../../tools/README.md), [FTF readout](ftf/environment/README.md#physical-applicability) |
| Not modeled (ideal); board response unsupported | DAC response in all four environments for the ideal case | At `83b5f404`, separately calibrated pulses in ideal vs. box-ZOH change transfer error by −6.8306% for single (32 ns), −2.5924% and −2.9432% for six Q1 and Q4 (50 ns), and +0.3596% for integer (100 ns). FTF's Q1 and Q2 library cosine pulses (480 and 400 ns) give conservative shape-proxy bounds of 0.02043% and 0.01635%, not gate evolution results. | The ideal results do not pass impact; no cost estimate. Do not estimate the board response without inputs. | High-power readout and mux statistics still lack inputs. Board response needs analog H(f), image rejection, cross-zone gain, compression/IMD and receiver response. Ideal ZOH is not board characterization. | [Defaults](../../../zcu_lab/simulation_envs/README.md) |
| Dropped | Quasi-static 1/f and other low-frequency noise | Not estimated; the user excluded it from scope. | Not estimated. | Undriven phase evolution guarantees only Markov dephasing T₂. It does not guarantee differences between Ramsey, echo and CPMG, or a Gaussian Ramsey envelope. | [Numerics](../simulate/README.md) |
| Not modeled | Other unlisted mechanisms and support cells | No common estimate. Mark Impact not estimated when inputs are missing. | Not estimated. | Name missing physical inputs rather than treating unknown effects as zero. | [Support grid](../../../docs/adr/0086-simulator-charter.md#支援格與模擬器邊界) |

**Version audit.** At landing commit `3de038e80`, the cited physical estimates
remain scoped to their frozen models. FTF bath construction and secular
evolution changed, so the historical pair-complete estimate is not a result
from the landed implementation. The secular A/B uses the measured candidate
`d3bee67ae` and its 102-row manifest, before removal of obsolete chain cases.
The DAC bound uses the pulse shape at `83b5f404`, not the current library.
For the other Run timings and proxies, changes to Form fixtures, environment
and program assembly, and the wall-time tool mean they do not establish
current Run costs.

### Driven coherence transfer measurements

The 2026-12-11 comparison used `c9e5b6714` before and `c9979ee05` after,
on one Colab High-RAM Xeon 2.20 GHz VM. Both measurements used the CPU
backend with eight vCPUs, one solver worker, and OpenCL disabled. Two
same-version runs preceded the separate before/after pair. A/A is the maximum
divided by the minimum of the two repeats.

The [wall-time tool](../../../tools/experiment_wall_time.py) measures Controller
Run dispatch to the successful terminal event, with cold caches and
`time_scale=0`. Each row has one timed Run per phase (two same-version
repeats, one before and one after). FTF sets the evolve budget to `1e-3`;
the controls use the `routing.evolve` default, also `1e-3`.
The FTF inputs use the [manifest](../../../tools/data/experiment_wall_time/case-inputs.json);
`mux/len_rabi` overrides only `expts=11` and keeps its two tones, length
endpoints, 1,000 reps and 10 rounds. The controls use their
[default environment models](../../../zcu_lab/simulation_envs/README.md),
the QICK 216 v2 board profile, and an 11-point `twotone/freq` sweep at
575–585 MHz with 100 reps and one round. Both versions completed with 11
Result points and the acquire counts below. These times are measured, not
extrapolated.

| Run | Before → after (s) | After/before | A/A | Acquire / `dop853` / `t6` rows |
| --- | ---: | ---: | ---: | ---: |
| FTF `mux/len_rabi` | 151.522 → 157.150 | 1.037 | 1.017 | 110 / 110 / 0 |
| FTF `mux/t2echo` | 160.910 → 171.433 | 1.065 | 1.017 | 1 / 330 / 0 |
| Single | 18.821 → 18.566 | 0.986 | 1.022 | 1 / 0 / 0 |
| Six (Q1) | 18.840 → 19.100 | 1.014 | 1.007 | 1 / 0 / 0 |
| Integer | 18.509 → 18.815 | 1.017 | 1.008 | 1 / 0 / 0 |

Both scenes in the [family Pareto](../../../tools/family_pareto.py) comparison
use the first driven segment at point 11 of `mux/len_rabi`: 413.996 ns, 24 energy states, 261 native
bath groups and an equal superposition of states 4 and 6. The sampled scene
keeps both tones. The constant scene keeps Q2 at 221.719930 MHz and matches
the sampled peak gain of 0.425156. The maximum absolute final density-element
error uses the same stored independent Lindblad reference for each pair.
The CPU evolve budget was `1e-3`. Each measured scene and path had five
timed samples per phase in each mode: `first_evolve`, `warm_clear_history`,
and `warm_retain_history`. The table reports median wall seconds for
`warm_clear_history`.

| Scene and path | Error before → after | Seconds before → after | After/before | A/A |
| --- | ---: | ---: | ---: | ---: |
| Sampled, `dop853` | 3.864e−3 → 6.163e−5 | 1.628 → 1.716 | 1.054 | 1.007 |
| Constant, checked `dop853` | 5.786e−3 → 1.917e−4 | 1.163 → 1.246 | 1.072 | 1.003 |
| Constant, `t6` | 5.611e−3 → 1.448e−4 | 1.230 → 1.298 | 1.055 | 1.006 |

The same-version error differences were zero. `t6` is not a sampled
candidate. The constant plateau does not offer `dop853`, so that measurement
uses a checked row override, not the default policy. In this historical pair the
constant scene still defaults to `floquet_period`, whose error stayed at
5.686e−3 before its bath migration.

### Single-tone plateau coherence transfer

The frozen [B2c scene](../../../tools/data/family_pareto/README.md#場景範圍)
is a 413.996 ns F2 pulse on a 24-level model with 261 common-bath groups.
In the [initial migration pair](../../../tools/data/family_pareto/b6-floquet-period-evidence.json),
the largest final density-element error fell from 5.686e−3 at `15f1ba46a` to
4.669e−8 at `cd997a1d3`, using the same independent reference on one Colab CPU
High-RAM VM. Both fixed and default routing gave the same error at each revision.
The [final B6 candidate](../../../tools/data/family_pareto/b6-floquet-verification.json)
`5463f863` still produced 4.669e−8 on the same frozen scene with `floquet_period`
pinned, below the 2e−3 limit.

In the earlier diagnostic pair at `c92439289` and `0ebb73821`, omitting
transfer on the candidate restored the old error. Using up to 16 substeps
per period on the old path did not materially change it. That isolates the
missing transfer in this input. It does not bound the error of other plateaus.

#### Single-tone plateau full Run

The [final 301-point FTF `twotone/freq` comparison](../../../tools/data/family_pareto/README.md#單音完整-run)
from `08fd431a` to `5463f863` falls below the 2× cost gate on this fixture,
but remains above the 1.2× target. The [earlier measurement](../../../tools/data/family_pareto/b6-floquet-period-evidence.json)
is historical and predates the playback optimization.

### Continuous-flux coherence transfer measurements

The 2026-12-14 comparison measured complete Runs at `3c8917c58` and
`14a278c88` on one Colab CPU High-RAM Xeon 2.20 GHz VM with eight vCPUs.
Each phase used one worker, cold caches, no OpenCL and `time_scale=0`.
A/A is the larger divided by the smaller of two same-version measurements
before the separate A/B pair. Run time is from Controller dispatch to the
successful terminal event, with one complete acquire per Run.

The FTF rows start from the [wall-time fixtures](../../../tools/data/experiment_wall_time/).
Both use 40 ns cosine edges on the flux flat top. `twotone/reset/flux/length`
keeps a 0.1 µs pulse. `fastflux/distortion/acc_phase` keeps a 1 µs pulse at
flux gain 0.1 and samples the two endpoints of the outer delay sweep with
all 31 phase points. The `twotone/freq` controls use 11 points.

| Run | Points | Before → after (s) | B/A | A/A | Seconds per point before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| FTF `twotone/reset/flux/length` | 1 | 58.483 → 58.992 | 1.009 | 1.002 | 58.483 → 58.992 |
| FTF `fastflux/distortion/acc_phase` | 62 | 217.160 → 219.615 | 1.011 | 1.001 | 3.503 → 3.542 |
| Single | 11 | 17.922 → 17.984 | 1.003 | 1.006 | 1.629 → 1.635 |
| Six | 11 | 17.273 → 17.241 | 0.998 | 1.010 | 1.570 → 1.567 |
| Integer | 11 | 18.137 → 17.776 | 0.980 | 1.003 | 1.649 → 1.616 |

The reset Run took 940 `adiabatic_map` rows in each version. The `acc_phase`
Run took 11,160 `adiabatic_map` and 3,720 `flux_dop853` rows in each version.
Multiplying the measured `acc_phase` Run times by `101 / 2` estimates
3,131-point Run times of 10,966.572 s before and 11,090.533 s after.
This estimate is not a measured cost ratio.

The two [continuous-flux library scenes](../../../tools/data/family_pareto/README.md#場景範圍)
compare `48139bcf5` with `14a278c88` on the same VM. Each scene pins one
family and uses the same cached independent reference in all four phases.
The error is the maximum absolute final density-element difference.
Times are wall medians with warm caches and routing history cleared.

| Scene and path | Error before → after | Seconds before → after | B/A | A/A |
| --- | ---: | ---: | ---: | ---: |
| `b3-ftf-flux-ramp`, `adiabatic_map` | 7.89049e-3 → 7.03040e-8 | 0.109 → 0.144 | 1.321 | 1.020 |
| `b3-ftf-driven-flux`, `flux_dop853` | 3.88364e-3 → 9.47814e-4 | 1.533 → 1.524 | 0.994 | 1.015 |

### Shaped-drive coherence transfer measurements

The 2026-12-15 comparison ran `tools.experiment_wall_time` at `5b0c32f911`
and `9edd60cfe`. One Colab CPU High-RAM VM ran all
phases with cold caches, one CPU worker and `time_scale=0`. A/A divides the
larger by the smaller of two baseline measurements before the A/B pair.
The [wall-time fixture](../../../tools/data/experiment_wall_time/) for
`singleshot/len_rabi` uses the manifest's 0.84 µs stop and all 51 points.
The Single, Six and Integer controls each run an 11-point `twotone/freq`
sweep at 575–585 MHz with 100 reps, one round, their respective
[default environment models](../../../zcu_lab/simulation_envs/README.md), and the
[QICK 216 v2 board profile](../../../zcu_lab/simulation_envs/profiles/qick_216_v2.yaml).

| Run | Points | Complete acquires | Before → after (s) | B/A | A/A | Seconds per point before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FTF `singleshot/len_rabi` | 51 | 51 | 35.648 → 41.936 | 1.176 | 1.007 | 0.699 → 0.822 |
| Single | 11 | 1 | 12.896 → 12.635 | 0.980 | 1.028 | 1.172 → 1.149 |
| Six | 11 | 1 | 12.210 → 12.030 | 0.985 | 1.001 | 1.110 → 1.094 |
| Integer | 11 | 1 | 12.739 → 12.924 | 1.015 | 1.013 | 1.158 → 1.175 |

The FTF Run took 51 `shaped_sambe` and 47 `t4` rows in both versions.
Core time increased from 34.368 to 40.647 s. `shaped_sambe` apply CPU time
increased from 10.014 to 15.901 s, and prepare CPU time from 5.182 to 5.596 s.
No successful FTF Run in the manifest survey exercised `period_table`.
The short Gaussian scene provides that coverage.

The two [FTF Gaussian scenes](../../../tools/data/family_pareto/README.md#場景範圍)
compare `00b9b8202` with `9edd60cfe` on one Colab CPU High-RAM VM.
`tools.family_pareto` pinned the family and read the same cached independent
reference in all phases for each scene. Both final density errors are below
`2e-3`. Both versions executed all three `period_table` segments. The tool
omitted warm-clear timing for this slow scene, so the table compares
`first_evolve` for all four phases.

| Scene and pinned family | Timing mode | Max final density error before → after | Wall seconds before → after | B/A | A/A |
| --- | --- | ---: | ---: | ---: | ---: |
| `b5-ftf-gaussian-train`, `shaped_sambe` | `warm_clear_history` | 1.03090e-2 → 7.74645e-4 | 0.071872 → 0.075231 | 1.047 | 1.008 |
| `b5-ftf-short-gaussians`, `period_table` | `first_evolve` | 1.04268e-2 → 1.00280e-4 | 93.043 → 101.159 | 1.087 | 1.021 |

### Gate and common-frame coherence transfer measurements

Each fixed-family comparison used the same frozen scene and independent
reference on one Colab CPU High-RAM VM. The last two columns report the
maximum final density error and the wall time for one scene, not a full Run.
The [scene catalog](../../../tools/data/family_pareto/README.md#場景範圍) lists the inputs.

| Scene and pinned family | Timing mode | Max final density error before → after | Wall seconds before → after |
| --- | --- | ---: | ---: |
| `b4-ftf-long-gaussian`, `single_tone_gate` | Warm, clear history | 1.0403e-2 → 3.5451e-5 | 0.09691 → 0.08753 |
| `b4-ftf-same-port-tones`, `common_frame` | Warm, clear history | 1.0368e-2 → 1.1802e-6 | 0.06555 → 0.07234 |
| `b2-ftf-overlap-sampled`, `multitone_gate` | `first_evolve` | 3.8856e-3 → 2.9442e-5 | 134.186 → 133.942 |

The first two rows compare `76189de14` with `b834e6db1` in
`b4split05scenes-v2-d70f91cf6506`. The third compares `76189de14` with
`d64835254` in `b4restscenes-b1648c3e8ad9`. The later speed change does not
alter `multitone_gate`. All three measured errors fall below `2e-3` after
migration. `multitone_gate` does not have a precision guard, so this result
applies to the measured scene. The [family advantage comparisons](../../../tools/data/family_pareto/README.md#family-優勢場景)
use separate Integer scenes without common-bath groups.

#### Gate and common-frame full Runs

Each A/B comparison used one Colab CPU High-RAM VM. A was `6a3cae3d6`. The
wall time is for the second Run in a fresh process after one warmup Run,
with no timed Numba compilation or disk cache activity. The two FTF scans
use 11 × 11 points, reduced from 31 × 31 for `freq_gain` and 101 × 31 for
`chevron`. No successful Run with complete routing telemetry exercised
`common_frame`; the fixed scene above covers that family instead.

| Run | B | Points | A → B, seconds | B/A | A/A |
| --- | --- | ---: | ---: | ---: | ---: |
| `twotone/ro_optimize/freq_gain` | `8a472aaf1` | 121 | 7.932 → 8.883 | 1.120 | 1.006 |
| `two_qubit/chevron` | `585a3294a` | 121 | 87.533 → 90.828 | 1.038 | 1.121 |
| `single` | `585a3294a` | 11 | 0.305238 → 0.299313 | 0.981 | A 1.025; B 1.020 |
| `six` | `585a3294a` | 11 | 0.342 → 0.311 | 0.911 | 1.003 |
| `integer` | `585a3294a` | 11 | 0.344 → 0.341 | 0.990 | 1.010 |

In `freq_gain`, each version executed 1,209 `single_tone_gate` segments.
Their prepare CPU time rose from 0.317 s to 0.831 s. The A/A column
compares two baseline timings except for `single`, where it reports the
larger odd/even median divided by the smaller for each version. The
`single` row uses medians of 12 timings per version in counterbalanced
order. Earlier fixed-last comparisons measured 1.748× and 1.236×; the
second triggered a stop and follow-up.

Measurement runs: `b4finalretry-10518125dae5` for `freq_gain`,
`b4compactformal-7408f3b39b8c` for `chevron` and `six`,
`b4singlediagnostic-dbd3d69fc594` for the balanced `single` comparison,
and `b4compactresume-fd001e2cfe0a` for `integer`. The four earlier rows
are not timings of `8a472aaf1`.

### Purcell measurement inputs

The [default YAML presets](../../../zcu_lab/simulation_envs/README.md) supply the
circuit, loss and cavity inputs. At one DC point per model, the 0→3 linewidth is
half the sum of rates out of both states plus the pair's pure dephasing rate.
Both calculations use the same intrinsic loss; only one includes Purcell.

- FTF F2 at `e357af4e6`: 24 retained joint levels at F1/C/F2 flux
  (0.499998008, 0.20047976, 0.49999864) Φ₀ and 50 mK. The 7.463529609 GHz
  transition uses joint states 0 and 12. The Purcell linewidth increment differs
  by 0.470% from the offline joint product check with four Fock states in each
  of the two cavities.
- Six Q6 at `0499d6a14`: flux 0.5 Φ₀, 50 mK and a 7.279653849 GHz transition.
  The dressed model uses six cavity Fock states.
- Integer at `5944106ba`: flux 0 Φ₀, 20 mK and a 7.241842341 GHz transition.
  The dressed model uses six cavity Fock states.

The integer STIRAP calibration at `0499d6a14` uses the 20-level nominal circuit
at flux 0 Φ₀ and 20 mK, initialized in |0⟩. Pump drives 0→3 at 7.241842341 GHz.
Stokes drives 2→3 at 3.111307455 GHz and starts 300 ns before Pump. Each Gaussian
has σ = 200 ns and a 1200 ns support, centered on the support. Both pulses use
zero phase. Each grid measures P₂ at the end of the 1500 ns sequence.

| Purcell | Pump gain grid | Stokes gain grid | Best Pump / Stokes gain | Final P₂ |
| --- | --- | --- | --- | --- |
| Off | 0.005 to 0.025, step 0.005 | 0.035 to 0.095, step 0.015; recentered to 0.005 to 0.065 after the first maximum hit the edge | 0.015 / 0.035 | 0.9384051 |
| On, six Fock states | 0 to 0.020, step 0.005 | 0.020 to 0.040, step 0.005 | 0.010 / 0.025 | 0.8416002 |

Full-Run timings compare `7f9091e72` with `0499d6a14` in A/B/B/A order for each
environment, on the same logical CPU within each pair. Both Colab CPU High-RAM
VMs used AMD EPYC 7B12 processors. Timing includes `FreqExp.run` and model
construction. It excludes environment setup, Python imports and teardown.
The original measurement records are not in Git.

### Dispersive readout photon limit

For each cavity and retained level `k`, use
`n_crit,k = min_(j≠k, ±) (E_j − E_k ± f_r)² / (4 |G_jk|²)`.
Here `E_j − E_k` is the transition frequency, `f_r` is the bare cavity
frequency, and `G_jk` is the cavity coupling matrix element. For single,
integer and each six-fluxonium cavity, `G_jk` is the full-charge coupling
times the charge matrix element. For FTF it is the matrix element of the
sum of the three charge operators weighted by that cavity's coupling
coefficients. Use both signs and skip uncoupled transitions.

The Fock toy compares each level's Poisson-weighted cavity pull, including
the Stark shift, with that level's dispersive pull. At the first crossing
of the error threshold, take the mean photon number at that crossing divided
by `n_crit,k` as `c_k`. The toy compares pulls in GHz. Convert the total
angular photon decay rate in ns⁻¹ to GHz as `(κ_ext + κ_int) / (2π)` before
multiplying by `0.05`. The table uses validated
crossings already found above 1000 photons. If the scan finds no crossing
by `min(1000, n_crit,k)`, use `c_k = 1`. Where the scan reached 1000 but did
not reach `n_crit,k`, this fallback does not validate the intervening range.
Levels `k ≥ 3` also use `c_k = 1`.

| Environment / cavity | `c_0` and source | `c_1` and source | `c_2` and source |
| --- | --- | --- | --- |
| FTF R1 | 0.858976495, crossing | 0.857894575, crossing | 0.495247353237, crossing |
| FTF R2 | 0.207035649, crossing | 1, no crossing through `n_crit,1` | 0.207138274, crossing |
| Single R1 | 0.655309549, crossing | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons |
| Integer R1 | 0.186280712, crossing | 0.946427932658, crossing | 0.271850156612, crossing |
| Six Q1 | 0.655309549, crossing | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons |
| Six Q2 | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons |
| Six Q3 | 0.276880901, crossing | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons |
| Six Q4 | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons |
| Six Q5 | 0.785032180316, crossing | 0.438409710, crossing | 1, no crossing through `n_crit,2` |
| Six Q6 | 0.269987245, crossing | 1, no crossing through 1000 photons | 1, no crossing through 1000 photons |

<details>
<summary>Calibration commits and commands</summary>

All scans used the checkout's `zcu_lab/simulation_envs` default YAML. Each
crossing is a linear interpolation within one level's first crossing bracket.
The earlier paired sweeps saved individual pulls; those pulls were re-read
offline and tested independently against the linewidth threshold.

The historical Colab commands below used `python run.py` followed by the
listed shard arguments. In the paired-scan jobs, the positional arguments are
environment, cavity, cutoff and ratio cap. The base window was 16 photons
unless explicitly overridden. The dense integer scan compared cutoffs 48 and 96.

| Results used in the table | Frozen checkout | Paired-scan shard arguments |
| --- | --- | --- |
| FTF R1 levels 0 and 1 | `62ef77e9a` | `ftf R1 1920 1` |
| FTF R2 levels 0 and 2 | `62ef77e9a` | `ftf R2 240 1` |
| Single R1 and six Q1 level 0 | `c76f5ff2d` | `single R1 480 1`, `six Q1 480 1` |
| Integer R1 level 0 | `c76f5ff2d` | `integer R1 48 1 --window 0` |
| Six Q3 and Q6 level 0 | `c76f5ff2d` | `six Q3 272 1`, `six Q6 208 1` |
| Single R1 and six Q1 level 1, initial span | `2b6e01aa0` | `16 4300 0.36 32 4300 0.36 32 8600 0.36` (window, cutoff and cap triples for the six Q1 level 1 job) |
| Single R1 and six Q1 level 1, extensions | `0de933d05` | `six Q1 4300 0.35452365226841415 --levels 1 --single-occupied --start-photons <start>` for starts 3162.2776601683795, 3371.147677550962 and 3593.813663804626; then `six Q1 7296 <cap> --levels 1 --single-occupied --start-photons <start>` at cap/start pairs 0.43/3831.1868495572894, 0.52/4646.82774976706 and 0.61062377928216971/5619.419604369467 |
| Six Q4, both spans | `0de933d05`, `095d5280d` | `six Q4 2768 0.45`, `six Q4 5856 0.725 --start-ratio 0.45` |
| Six Q5 levels 1 and 2 | `095d5280d` | `six Q5 2032 1` |

The per-level continuation jobs used commit `68d1cd127`. Each ran the equivalent
of `python -m tools.readout_fock_limits zcu_lab/simulation_envs` with
`--window-photons 16` and these additional arguments:

| Results used in the table | Per-level arguments |
| --- | --- |
| FTF R1 level 2 | `ftf R1 --levels 2 --cutoff 3456 --start-photons 725` |
| FTF R2 level 1 | `ftf R2 --levels 1 --cutoff 4000 --start-photons 29.99` |
| Integer R1 levels 1 and 2 | `integer R1 --levels 1 2 --cutoff 256 --start-photons 0.93` |
| Six Q5 level 0 | `six Q5 --levels 0 --cutoff 2272 --start-photons 893` |
| Single R1 and six Q1 level 2 | `six Q1 --levels 2 --cutoff 1280 --start-photons 296 --stop-photons 1000` |
| Six Q2 | `six Q2 --levels 0 1 2 --cutoff 1280 --start-photons 527 --stop-photons 1000` |
| Six Q3 levels 1 and 2 | `six Q3 --levels 1 2 --cutoff 1280 --start-photons 59.8 --stop-photons 1000` |
| Six Q6 levels 1 and 2 | `six Q6 --levels 1 2 --cutoff 1280 --start-photons 52.7 --stop-photons 1000` |

The Q2 and Q6 level-2 checks also used `68d1cd127`. The Q2 overlap job ran
`python run.py` with window 32 at 962.8251199838886 and 987.6083733279629
photons, then window 64 at those means plus 938.0418666398144 and 1000.
The Q6 overlap job ran `python run.py` with windows 32 and 64 at
337.1147677550962 photons, then window 64 at 879.9225435691075 and 1000.

</details>

For each tone and cavity, use its compiled incident amplitude `A` and the
dressed cavity frequency `f_r,k` to estimate
`n_bar,k = (κ_ext/2) |A|² / ((κ/2)² + (2π (f_d − f_r,k))²)`, where
`κ = κ_ext + κ_int` and `f_d` is the tone frequency. Do not sum across
cavities or tones. Check only levels with at least 1% population at the
readout start. Warn if `n_bar,k > c_k × n_crit,k`; a level with `c_k = 1`
warns only above `n_crit,k`. At acquire end, each exceeding cavity emits
one `UserWarning` for the level with the largest ratio to its own limit.
The message gives the level, photon estimate, limit, strictest neighboring
level, peak populations and a gain multiplier of
`sqrt(c_k × n_crit,k / n_bar,k)`. The warning does not change the IQ result.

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
| `evolve_wall_s` | Sum of every `routing.evolve` call's wall seconds across rounds and continuations. |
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
| `guard_failed_by_family` | Completed logical segments that ran despite failing the accuracy guard, summed by family over available evolve reports. |
| `guard_unchecked_by_family` | Completed logical segments that explicitly skipped the accuracy guard, summed by family over available evolve reports. |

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
A missing guard count is unknown. An empty count mapping is known zero in
the available evolve reports, even if the acquire failed later.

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

Recording works with `numerics.telemetry.enabled: false`. The capture still
contains both evolve guard counts, but no JSONL row is written.
Otherwise the row's `capture_file` contains the successful
manifest basename. Off and failed publication both produce null. Older rows
without the key have no associated capture; the routing analyzer does not use it.
The binding has already measured `wall_s` before either writer runs.

Use `zcu_tools.simulate.evolution.capture_directory()` to locate files.
It returns `<user-cache-root>/simulator-debug/v3/routing-guards-v1`, shared across
worktrees using the same physical and metadata formats. `ZCU_TOOLS_CACHE_DIR`
overrides the root with a non-empty absolute path. The
[capture writer](../simulate/evolution/README.md#capture-persistence) defines
atomic publication, codec failures and retention.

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
