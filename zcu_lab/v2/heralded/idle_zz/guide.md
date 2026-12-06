# Heralded conditional Ramsey and idle ZZ

**Readers:** operator, agent. Estimate the idle ZZ frequency shift from Ramsey fringes grouped by herald class.

The main estimate compares the signed fringe frequencies for actual spectator g and e.

## Sequence and key settings

Each shot runs **optional Reset → mux herald → spectator I or Xπ → target π/2 → free evolution → target π/2 phase projection → terminal mux readout**. Herald classifies before the spectator pulse. Native files retain all joint herald and terminal counts. Acquisition does not filter by herald.

- Check [qubit positions and mux tone order](../../two_qubit/guide.md#bind-qubit-positions-and-readout-tones). No coupler binding is required. Choose the Ramsey qubit in **Ramsey target**. Each qubit's Xπ and Xπ/2 reference its own slots. Pulses on the same qubit share one drive channel, and the two qubits use different channels.
- Both **Mux readout** positions need GE Post circles and radii. Herald and terminal reads share these settings. Use `post_delay` to leave time after herald. Leaving **Reset** blank skips reset but not herald.
- Fill **Programmed Ramsey detuning** with a nonzero value whose magnitude exceeds the expected |ζ| plus the target frequency error. The second π/2 phase adds `360° × detuning (MHz) × actual delay (µs)` without changing RF. Start **Ramsey free-evolution delay** at 0–10 µs with 101 points. Use at least six distinct, evenly spaced actual delays and at least ten points per period of the fastest fringe.
- Leave **Coupler DC source** blank to leave DC unchanged. For a bias sweep, fill **Coupler DC bias sweep** in the units selected in **DC source unit**. The scan does not restore the bias on completion or Stop or compensate other loops.

## Read the figures

Select **Analyze**. At each bias, the main figure separates actual spectator g and e into two columns. Each column fits gg and the group with target herald e and spectator herald g. The second group is eg for Qubit1 target and ge for Qubit2 target. Reverse the target contrast for that group first. The two curves share a frequency and have separate fitted amplitudes, offsets, phases and decay times.

Separate diagnostics show gg-only and the two groups with spectator herald e. In those two groups, nominal Xπ maps to actual g and nominal I to actual e. None of these three fits enters the main estimate. Herald Other stays in the data but does not enter the fits. Terminal Other contributes zero to the contrast numerator and stays in the denominator. Missing measurements and points with zero shots in a class are not plotted at zero.

ζ is the signed frequency for actual spectator e minus that for g. Both frequencies must satisfy the [Idle ZZ same-sign conditions](../../two_qubit/idle_zz/guide.md#assign-the-frequency-sign). If the magnitude of a frequency is within `max(1 / delay span, frequency SE)` of 0 or twice the absolute detuning, that branch has no assigned sign. If a required class or delay is missing or a frequency sign is indeterminate, the available points and diagnostics remain. The gg-only fit does not replace ζ. A missing diagnostic group alone does not block the main estimate.

On the main and diagnostic figures, error bars on the measured fringe points show the shot standard error of the mean (SEM) of the target qubit contrast `(Ne − Ng) / N`. The SEM comes from that herald group's shot counts at the point. Terminal Other counts in `N`. Fewer than two shots give no bar. The bar reflects only sampling uncertainty from those shots, not fit uncertainty or spread across rounds. The ± next to a frequency is the fitted frequency's standard error (SE) from the parameter covariance. The ζ SE is the square root of the sum of the two squared frequency SEs. For each trace, R² compares the fit with predicting the mean: `1 − Σ(y − y_fit)² / Σ(y − ȳ)²`. Here `y` is the measured contrast at the fitted points, `y_fit` is the fit at those points, and `ȳ` is the mean of `y`. A value of 1 means an exact fit, 0 means no better than the mean, and a negative value means worse. Normalized residual RMS, labeled `residual RMS/span`, divides the root mean square of the residuals by the observed range `max(y) − min(y)` of the fitted points. Neither is a fit threshold. For multiple bias points, the summary lists only the number of estimable points and the total number scanned. The `zeta` figure shows ζ at each point, with error bars that show the ζ SE. The main and diagnostic figures at each point show the fringes and why an estimate may be missing.

## Next step

Remeasure low-|ζ| points first when their uncertainties allow you to distinguish them. This estimate does not imply equal preparation contamination across the herald classes and does not write back settings.

See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.
