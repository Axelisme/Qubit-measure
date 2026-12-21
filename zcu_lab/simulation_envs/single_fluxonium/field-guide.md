# Single-fluxonium settings guide

**Readers:** operator, framework-dev. Read the single-fluxonium settings' units and approximation boundaries.

## Files and wiring

The tracked `default.yaml` template uses `zcu.single-fluxonium` version 1.
Copy it to the untracked `single_fluxonium.yaml` beside the startup script and edit
that working copy. Startup reads `single_fluxonium.yaml` and fails if it is missing;
the [startup instructions](README.md#trusted-startup) give the first-use copy command.
`entry-template.yaml` uses `zcu.entry-template` version 1.0.
Q1 uses microwave generator 1 and fast-flux generator 2.
R1 uses readout generator 0 and ADC 0.
`flux_bias` is the only DC source. The startup script seeds aliases for
`qubit` and `resonator` when it creates the entry. Flux forms read the device
name from `$qubit.flux_dev` on Open/Defaults.

## Circuit and basis

EJ, EC and EL are H/h in GHz. The defaults are 4, 1 and 1 GHz.
Reduced flux is Phi/Phi0. DC flux equals `offset_phi0` plus
`flux_per_unit` times the live device value. Temperature is in K.

`native_cutoff` is the harmonic-oscillator basis dimension.
`levels` is the retained lowest-state space selected at round DC.
Fast-flux Hamiltonians stay in that fixed projected space.
The defaults retain 21 states from 40 oscillator states. This is an accuracy
choice, not a number of displayed states. Check convergence again for different
flux ranges, drives or higher-state observables.

## Source lines

DC units stay A or V for the driver's lifetime. Limits and ramp step use that
same unit. Initial is applied at construction, not before every round.

Microwave calibration multiplies full charge n in GHz per normalized DAC gain.
It includes no hidden n01 normalization or rotating-wave factor.
The program supplies frequency, phase and complex envelope.

Fast-flux calibration is signed Phi0 per gain. Delay and all time constants use
ns. The step response is
`1 - (1-sum(A))*exp(-t/tau_ns) - sum(A*exp(-t/tau_k))` after delay.
A zero base tau gives instantaneous feedthrough. Distortion amplitudes can be
negative. Tails continue within each independent shot until readout.
The planner samples flux at 2 ns plus delayed events; interpolation is linear.
Bath segments use the configured `bath_segment_ns` and quantized 1e-3 Phi0 levels.

<a id="fast-flux-edge-limits"></a>

### Fast-flux edge limits

The default line filters every fast-flux pulse, so even a square pulse has continuous edges.
While no microwave tone plays, the simulator treats these edges as adiabatic and omits g-to-e transitions.

The table compares the e population left by a 100 ns square pulse from half flux with an independent
Schrödinger integration. Both start in g without dissipation and end 1 µs after the pulse.

| Flux pulse gain | Independent integration | Simulator |
| --- | --- | --- |
| 0.3 | 2.8% | 0 |
| 0.5 | 5.2% | 0 |
| 1.0 | 13.1% | 0 |

Runs are also slow. On a Colab CPU High-RAM host with one worker and six points, the second Run in a process
took 5.9 s per point for `fastflux/distortion/acc_phase` and 2.6 s for `fastflux/distortion/freq`, both at gain 0.3.
Four points of `twotone/reset/flux/gain` with a 20 µs pulse at gain 1.0 did not finish two Runs in 420 s.
All numbers were measured at `56ea64240`. On 2026-12-18 the user decided to document these limits instead of changing the simulator.

## Readout and limitations

Bare cavity frequency and charge coupling use GHz.
External and internal linewidths are kappa/(2*pi) in MHz.
Incident readout amplitude is sqrt(photons/ns) per gain.
Receiver gain maps sqrt(photons/ns) to ADC sample units.
Offset is an I/Q pair. Set `noise_psd_adc2_ns` to one finite nonnegative
two-sided white PSD in ADC²·ns. I and Q are independent and each has variance
PSD divided by the sample period in ns. Use zero to disable receiver noise.
The loader rejects a 2-by-2 matrix. Time of flight uses ns. Receiver phase uses
degrees; resonator mismatch phase uses radians.
The required receiver `background` object multiplies each carrier's microwave
I+iQ line response before receiver gain and phase. It uses the absolute incident
frequency, not the ADC demodulation frequency. Supply period and pivot even
for zero depth and slope, which give unity. Null is invalid.

| Field under `background` | Meaning and unit | Constraint and omitted value |
| --- | --- | --- |
| `ripple_depth` | Reflected standing-wave amplitude, dimensionless | Finite, 0 ≤ depth < 1; default 0 |
| `ripple_period_mhz` | Standing-wave period, MHz | Required, finite and positive |
| `ripple_phase_deg` | Standing-wave phase, degrees | Finite signed value; default 0 |
| `slope_db_per_ghz` | Amplitude slope, dB/GHz | Finite signed value; default 0 |
| `pivot_ghz` | Absolute frequency where the slope factor is unity, GHz | Required finite signed value |

The complex ripple changes amplitude and phase. The full background need not be
unity at the pivot. It stays fixed across rounds and does not change noise,
offset or intracavity physics. See the [ADC formula](../../../lib/zcu_tools/simulate/adc/README.md).

The model has one physical cavity. The ADC owner supports 1 or 2 cavities;
other cavity counts fail at model construction. Single-cavity ADC callers
explicitly supply one scattering phase, including a one-element zero array
for no mismatch. Receiver I/Q remains two-dimensional.

The model owner supplies energy levels, projected operators, secular losses,
Purcell rates between retained levels, and residual-photon dephasing.
The 0↔1 pair keeps its previous total Purcell rate. The cavity Fock basis is
used only to compute the rates, not to evolve the state.
The approximations assume weak dispersive coupling and Markov baths.
Acquisition uses the ADC owner's one-cavity conditional response, integrated
statistics, physical raw shots and decimated traces. The density at terminal
readout converts to populations in the DC energy basis. Readout uses DC energy
levels and dressed cavity shifts even when a fast-flux tail remains.

A nonterminal readout block with an ADC trigger projects the state at the start
of the readout pulse. Repeated triggers on that block share one projection.
An earlier pulse on the readout generator without an ADC trigger is a cavity
drive. It contributes [MIST](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#投影近似)
without adding a projection or an ADC event. The model omits its Stark shift
and measurement dephasing. Each read starts from vacuum. If the
[ADC warns about residual photons](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads), increase
`post_delay` to let the field decay. See the
[timeline contract](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#complete-timelines).

Solver tolerances control numerical integration, not basis convergence.
Seed is required and selects the root RNG identity; explicit null chooses once
at startup. Thermal occupation is required; null uses Bose equilibrium.
YAML also requires `numerics.slow_envelope_segments_per_period` and
`numerics.projection_prune_floor`. This floor applies only to intervals with
control. A state with population below the floor at control onset stays in that
state during the controlled solve. Photon transfers at the segment end still
apply. Without control, all states use the exact DC jump transfer and the
additional photon transfers. Zero disables pruning. Path total variation is at most
the sum of that point's diagnostics `uncontinued_probability` across transitions.
Acquire sequence and software round select
independent streams; raw shots use a stream separate from direct means.
`time_scale` multiplies physical round time: reps times the sum of each point's
timeline duration and relax delay. The default is 1.0; 0.1 is ten times faster,
and zero disables waiting. Stop interrupts pacing at 10 ms checkpoints.
Calling the [environment factory](../../../lib/zcu_tools/simulators/single_fluxonium/environment/runtime.py) directly does not start background compilation. The GUI startup explicitly starts warmup; see [how to wait for it and handle failure](../../../lib/zcu_tools/simulators/README.md#background-compilation).
