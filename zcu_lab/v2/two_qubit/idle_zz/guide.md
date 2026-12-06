# Conditional Ramsey and idle ZZ

**Readers:** operator, agent. Estimate the idle ZZ frequency shift from two spectator Ramsey branches.

Without reset, the nominal I and Xπ branches describe thermal ensembles, not pure spectator g and e states.

## Sequence and key settings

Each shot runs **optional Reset → spectator I or Xπ → target π/2 → free evolution → target π/2 phase projection → terminal mux readout**.

- Check [qubit positions and mux tone order](../guide.md#bind-qubit-positions-and-readout-tones). No coupler binding is required. **Ramsey target** starts at Qubit1. Each qubit's Xπ and Xπ/2 reference its own `x180` and `x90` slots and stay blank if the slots are missing. A qubit's pulses share a drive channel, and the two qubits use different channels. Use calibrated pulses and the full **Mux readout** with GE circles and GE Post radii for both positions under the same readout settings.
- **Programmed Ramsey detuning** starts blank. The second π/2 phase is the first phase plus `360° × detuning (MHz) × actual delay (µs)`. The RF is unchanged. Choose a nonzero detuning whose magnitude exceeds the sum of the recent Ramsey frequency error and the expected |ζ| so both branches have the same frequency sign.
- Start **Ramsey free-evolution delay** at 0–10 µs with 101 points. Use at least six distinct, evenly spaced actual delays. Sample the fastest fringe at least 10 times per period. At 2 MHz the step must be no more than 0.05 µs. To see the decay, cover about 3×T2*. A short window captures only part of the oscillation or decay and forces the fit to extrapolate. Sparse sampling can make fast fringes look slow.
- Leave **Coupler DC source** blank to leave DC unchanged. For a bias sweep, select A, V or native in **DC source unit** and fill **Coupler DC bias sweep** in that unit. The scan does not compensate other loops or restore the bias on completion or Stop. Leave **Reset** blank to omit it. For mux herald, check [readout and wait](../guide.md#herald-reset-and-dedicated-heralded-entries).

## Read the figures

- **Ramsey contrast** compares the two spectator I and Xπ series of `(N_e−N_g)/N_total` against actual delay at each bias. Other counts as zero in the numerator and stays in the denominator. Bars are the retained-shot sample SD divided by √N, not fit uncertainty or round-to-round spread. Fewer than two shots gives no bar. No retained shots gives no point. A measured zero contrast appears at zero.
- **Analyze** overlays two decaying cosines. A branch missing a required delay or retained shots has no frequency estimate. The ± next to a frequency is the fit SE. R² is the fraction of variation explained. Normalized RMS is the residual RMS divided by the measured peak-to-peak span. Relative frequency error is frequency SE divided by |f|. None is an automatic threshold.
- For multiple bias points, **Conditional fringe shift** connects ζ estimates fitted independently at each bias. Missing values break the line. The bar is the square root of the sum of squared frequency SEs from the two branches, not shot SEM.

### Assign the frequency sign

When the two branches have the same frequency sign, `f = sign(detuning) × |f|` and `ζ = f(Xπ) − f(I)`. The added phase ramp cancels. If the distance from |f| to either 0 or 2|detuning| is ≤ `max(1 / actual time span, frequency SE)`, Analyze reports neither signed f for that branch nor ζ. Thermal mixing can make a single-frequency model a poor fit. This is a frequency difference between nominal branches, not the pure Hamiltonian ζ.

## Next step

Use the reason shown in the figure to extend the window without reducing sampling density. If the shared frequency sign is in doubt, recalibrate the target RF or adjust the detuning. After a bias sweep, remeasure low-|ζ| candidates whose uncertainties allow you to distinguish them. There is no writeback.

For older files, see the [family load note](../guide.md#open-defaults-and-manual-apply). For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
