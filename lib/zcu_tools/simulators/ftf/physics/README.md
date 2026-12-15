# Fixed-coordinate FTF numerics

**讀者：** framework-dev、agent。固定座標 FTF 數值模型、路由與快取契約。

[ADR-0071](../../../../../docs/adr/0071-coherence-units.md) defines frequency, time and loss units.
[ADR-0072](../../../../../docs/adr/0072-module-boundaries.md) separates model physics from shared numeric mechanisms.
[ADR-0078’s Evolution boundary](../../../../../docs/adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution) and [ADR-0094’s ADC raw-plan ownership](../../../../../docs/adr/0094-simulation-readout.md#integrated-raw) separate evolution from field integration and caching.

`JointParameters` supplies F1/C/F2 numeric circuits and signed full-charge
couplings in GHz. `JointModel` selects fixed local levels at DC, forms their
product space with all g1c/g2c/g12 terms, then selects the lowest M joint states.
Dynamic Hamiltonians stay in this fixed basis. Each joint retains up to eight
exact-input eigensystems and bath-rate results as read-only arrays, within its own
fixed projection. Native fluxonium operators use a separate eight-entry cache
keyed by exact EC, EL and oscillator cutoff; projected operators never enter that
cross-joint cache. Neither memo changes the numerical operation order.
Native n² is formed before local and joint projection; squared truncated n is
not a substitute. An acquire can derive an energy prefix from the upper joint
without diagonalizing the product Hamiltonian again. The prefix preserves the
upper DC eigenvector phases and projects its drives and initial Gibbs state.
It rebuilds the bath, including the linewidths used for grouping, with only the
retained states. At non-DC flux, it diagonalizes in the smaller fixed coordinates.

`charge_operator(subsystem)` returns full dimensionless n in the retained basis.
`flux_operator(subsystem)` returns the analytic derivative of this model's H/h
with respect to reduced flux f = Phi/Phi0, evaluated at the round's DC point,
in GHz/Phi0. Both use subsystem 0=F1, 1=coupler, 2=F2. The flux derivative is
projected through the same fixed local and retained joint bases as H, without
rediagonalization or a gauge change. In the oscillator coordinates used here,
fluxonium has H/h = kinetic - EJ*cos(phi + 2*pi*f), so its derivative is
2*pi*EJ*sin(phi + 2*pi*f), not a bare phase operator. The fixed-theta SQUID
derivative is pi*EJmax*[sin(pi*f)*cos(theta) + d*cos(pi*f)*sin(theta)].
Drive composition multiplies these by GHz/gain charge coefficients or Phi0/gain
flux coefficients. These drive quadratures are a fixed-DC small-signal
linearization. Separate `FluxTrack` inputs change H(Phi(t)) through the exact
`flux_expansion` within the same retained DC projection; they do not use this
derivative approximation.

`native_embedding()` maps the retained joint coordinates into physical native
F1-oscillator × coupler-charge × F2-oscillator coordinates, including both local
and coupled eigenvector phases. Authors can compare projectors, coherences and
subspace leakage across truncations without equating energy-index labels.
Oscillator cutoffs pad at the high end; the charge grid pads symmetrically.
Different EC/EL oscillator scales require a separate coordinate transformation.
This explicit diagnostic allocates a tensor only when called; it does not change
runtime propagation or certify basis convergence.

Fluxonium uses fixed oscillator coordinates. The SQUID uses fixed theta and
charge n=-ncut..ncut with H/h=4EC(n-ng)²-EJmax*cos(pi*f)*cos(theta)
+d*EJmax*sin(pi*f)*sin(theta). It does not switch to a flux-dependent shifted
coordinate frame during a pulse. Static spectra agree with effective-EJ SQUID
spectra, but that agreement alone is not a nonadiabatic dynamics guarantee.

`initial_state` returns the coupled DC Gibbs density for the common temperature.
At T=0 exactly degenerate ground states get a uniform mixture. `rates` uses joint
gaps and intrinsic bath matrix elements for every retained directional transition. Cap Q,
fluxonium ind Q and quasiparticle channels are independent. Optional SQUID
charge/flux line losses require explicit impedance/mutual data. No fluxonium
inductive/qp formula is applied to the SQUID. Active exactly degenerate secular
transitions raise; near-degeneracy validity remains a model assumption.

`numeric_model` returns an independent `NumericModel` containing the static DC
Hamiltonian, supplied drive sources and event metadata, without collapse
operators. Regular event spacing rounds to the nearest 2 ns, with a minimum of
one tick. Quantized `FluxDynamics` events in the requested window join those
ticks and zero. Its optional identity remains caller metadata.
`fixed_numeric_model` supplies a static Hamiltonian and full baths at an explicit
constant reduced flux, without event metadata. It is not valid for a driven
flux source or passive tail. Neither record performs evolution.

`collapse_operators` combines multilevel relaxation with CP flux/residual-photon
pure dephasing. For relaxation, [`baths.grouped_rates`](../../../simulate/README.md#ftf-circuits-and-noise)
returns matching, same-source near-frequency groups. Each group becomes one
jump in fixed coordinates; each nonzero residual directional rate becomes one
rank-one jump. Candidates with a repeated source or target remain independent.
The warning names the absolute F1/C/F2 flux in Phi0 and each rejected candidate's
energy-level transitions. `JointModel.bath_diagnostics(...).rejected_groups`
reports the candidate count.
Slopes/pulls use rad/us in the pure-rate
formulas, then rates convert to 1/ns. No second T1/2 is added. Flux
absolute-distance and photon Lorentzian Gram kernels define diagonal
Lindblad operators. This models an exponential echo characteristic rate, not
complete 1/f noise or Floquet baths.
Resonator residual occupation enters photon dephasing. Each readout mode also
supplies a separate Purcell bath. The weak-coupling rate uses the mode's total
linewidth, detuning, the F1/C/F2 charge coupling between retained joint states,
and the Bose factor at the joint transition frequency and common temperature.
The photon limit and Purcell bath reuse the same retained DC coupling matrix per
cavity. At other flux points the bath rotates that matrix to the instantaneous
energy basis. The baths do not share coherence groups or include readout-line
cross-damping. No cavity Fock states enter model construction or evolution.
`fixed_numeric_model` stores the collapse operators alongside static H
in a `NumericModel`. That record is not an Engine input. `model_source` wraps
the `SecularModel` builder in a `ModelSource` for Engine. See the
[Evolution model contracts](../../../simulate/evolution/README.md#public-entry-points).

`readout_frequencies_ghz` sums parent virtual transitions over the entire retained
local product space, beyond the M evolution states. It includes counter-rotating
terms and provides a response for every retained leakage/coupler state. Native
states outside that local parent remain truncated by user choice. No zero-pull
sink or runtime dispersive/convergence policy is inserted.

`secular_model(joint, level, sources, resonators=...)` supplies instantaneous
energy-basis energies, microwave quadratures, pure rates, total directional
rates and coherence groups. Levels are integer F1/C/F2 offsets from the round's
absolute DC flux, with 1e-3 Phi0 spacing. `model_source` wraps this builder in
evolution's thread-safe cache with DC Gibbs density and an exact `flux_expansion`.
Both bath representations use the same grouping. The `JointModel` constructor
accepts `k` (linewidth multiplier, default `49.59`) and `minimum_rate_per_ns`
(per-source line threshold for grouping only, default `0`). Both parameters
enter the evolution model identity.
ADC still receives the total directional rates. A segment Stark shift retains
the original groups without rechecking the shifted transition frequencies.
The [secular bath owner table](../../../simulate/evolution/README.md#algorithm-ownership-and-reuse)
lists the fixed-flux families that apply common-bath coherence transfer.
On flux ramps, `adiabatic_map` applies transfer without drive and
`flux_dop853` applies it with drive.
Unmigrated secular families still use only the directional and pure rates.

`FluxTrack` carries one source slot across all template points in ns/GHz/rad.
`schedule` filters source signals before loop mixing, then quantizes each DAC
interval's midpoint and merges equal levels. `flux_waveform` retains unsnapped
flux on DAC nodes for linear interpolation. Each line implements the public
`FluxLine` step response as a base pole of weight `1-sum(A_k)` plus distortion
poles of signed weights `A_k`. A zero base tau gives instantaneous feedthrough.
Filtering integrates sampled linear complex envelopes and carriers analytically
across the point arrays, without per-point quadrature. Empty distortion terms
retain the original single-pole calculation.

Both functions use an absolute tail bound of 5e-4 Phi0 per loop. Each pulse's
maximum absolute envelope, gain and loop coefficient scale the sum of absolute
pole weights. The slowest pole bounds their decay after delayed pulse end.
The error budget is divided among source slots, so opposite signed poles or
sources cannot cancel the bound. The waveform appends a terminal DC sample only
after that bound is below tolerance. `schedule` rounds midpoint offsets from DC
to the nearest 1e-3 Phi0 level, ties even, and merges equal adjacent levels.
Offsets smaller than 5e-4 Phi0 snap to DC. These functions do not propagate a
density or certify convergence of the fixed-DC projected subspace.

## Flux-pulse evolution and limits

The experiment layer binds optional F1/C/F2 flux lines to `FluxTrack` inputs.
Ideal constant baseband pulses with zero tau and no distortion omit the
continuous waveform. With no microwave drive, the engine uses closed-form `t4`
segments and sudden basis changes at flux steps. Filtered, sampled-varying or
nonzero-carrier flux supplies a continuous waveform. No-drive motion rows use
`adiabatic_map`; driven continuous flux uses `flux_dop853`. A truly constant
no-drive park row uses `t4`, even within a sequence that has continuous ramps.
There is no separate sudden/adiabatic setting.

`adiabatic_map` relaxes ordered populations and includes coherence decay and
transfer at the quantized row bath. It retains dynamical and geometric phases
from the waveform and omits nonadiabatic transitions. A ramp or filtered tail
can contribute to reset, but it is not a hold at the park bath. The caller must
also allow return-to-DC settling before terminal readout, whose model remains
fixed at DC.

The exact flux expansion is exact only inside the retained fixed-DC subspace.
It does not restore states discarded by local or joint projection. Users must
check native cutoffs, local levels and retained joint levels for their sequence.
Legal density matrices, successful evolution and small local-level differences
do not certify retained-level convergence. Adiabatic quadrature convergence
also does not certify slow motion or a nondegenerate, noncrossing spectrum.
The [experiment reset example](../environment/README.md#reset-interpretation)
checks small-model mapping and constant-hold relaxation, not device fidelity or
large-excursion convergence.

The [fixed-DC flux benchmark](../../../../../docs/discussions/2026-10-28-ftf-fixed-dc-flux-benchmark.md)
is uncertified and provides bounds only. At local5/ramp8, M8 and M16 give p0
0.809094 and 0.626069 in the same DC K8 projector, with population L1 difference
0.359636. M16 is the largest successful run, not a converged reference. The first
M24 point and the M32 reference fail phase/gauge quadrature at 4096 nodes;
the other five M24 candidates were not run. No amplitude range or device reset
fidelity is certified.

## Cavity drive composition

`CavityDrive.advance` averages one span's photons, Stark shifts and driven
coherence decay, then returns its main branch's final field. The main branch
has the largest span-start population; exact ties select the lowest DC energy.
Every conditional branch begins with the same inherited field at that span's
absolute start time. ADC owns propagation and second-moment integration. This
single-branch memory is semiclassical and does not describe quantum cavity-state
entanglement. See [FTF environment: Cavity drives](../environment/README.md#cavity-drives)
for the handoff of span shifts and continuation densities to evolution.
`advance` gets second moments and all-state endpoint fields from ADC in both
projective and non-projective continuation. Pass a `CavityAverageCache` as
`cache` to reuse exact flat span results. Without a cache, `advance` does not
retain results. `advance` delegates cache misses to [ADC's cavity span solver](../../../simulate/adc/README.md#cavity-span).
ADC owns keys and storage. `CavityDrive` computes Stark shifts
and dephasing from the moments and selects the endpoint from the current
populations on each call. See [Readout and Floquet paths](#readout-and-floquet-paths)
for the DC model shared with terminal readout.

## Readout and Floquet paths

`readout_model(joint, resonators)` supplies ADC's [ReadoutModel](../../../simulate/adc/README.md#readout-model)
at DC, with a zero reference frequency and neutral receiver for composition to
calibrate. Frequencies and rates use retained DC energy-state order. Readout
sums the same directional bath rates as the secular model, including Purcell,
without building dephasing or grouping jumps. Active exact bath degeneracies
raise the directional rate error unchanged. The rates are indexed
`[target, source]`, in 1/ns. ADC uses them for jumps
within a readout event, not for transitions between projections. Passing them
to ADC does not add a quantum bath to Evolution.

For a single readout pulse with `envelope=None`, the batch response uses the
exact matrix exponential in the carrier frame, even when the carrier differs
from the model reference. Pulses with envelopes and multi-tone readout use the
general DOP853 moment ODE on this acquisition path. Flat mux multi-tone pulses
also use this ODE.

Two constant microwave tones can use evolution's Floquet k=0 path when one is a
weak probe and the Floquet guards pass. The strong tone defines the effective
Hamiltonian and dissipator. The probe uses modal second-order Dyson for arbitrary
input densities, with periodic T6 propagation when its guard fails. Segments
that fail the Floquet guards use the summed-drive DOP853 path. This approximation
does not add a physical drive-dressed bath to the FTF model.

This package takes numeric GHz/ns/K values only. `baths` owns directional spectra,
`dephasing` owns pure-rate formulas, `lines` owns causal scalar delay/lowpass,
`evolution` owns density propagation and `adc` owns shared-line conditional fields
and sampling. Resources reads YAML and experiment composes these capabilities.
