# Idle ZZ versus coupler bias

**Readers:** operator, agent. See how the idle ZZ shift changes with the coupler's DC bias. Each bias repeats the two Ramsey traces of [Idle ZZ](../idle_zz/guide.md), which explains the sequence, the thermal mixture without a reset and how ζ gets its sign.

## Sequence and key settings

Run sets one bias and then takes the whole delay scan there: **optional Reset → spectator I or Xπ → target π/2 → free evolution → target π/2 with a phase ramp → terminal mux readout**. Biases follow the order from **Start** to **Stop**.

- **The coupler source stays where the Run leaves it.** It is not returned or set to zero, neither at the end nor after **Stop**. If you stop during a ramp, the source can rest between two biases. **DC source value** in the form shows where it was when last read, so note it before the Run. Because of hysteresis, setting the old value again may not restore the old operating point. Recheck the qubit frequencies before the next experiment.
- **Coupler bias** starts at the coupler's calibrated integer flux and goes to half flux with 101 points, plus 10% of that distance at each end. **Coupler DC source** starts at `$coupler.flux_dev`. Without a flux calibration, fill in both endpoints. **DC source unit** must match the source's mode; values are not converted. Before **Run**, check that the range is safe for the coupler line. This experiment needs a `$coupler` binding but no CZ gate.
- **The pulses stay the same at every bias.** Run uses the target's `x90`, the spectator's `x180` and `$mux.module.readout` exactly as saved; the form names a missing slot. Calibrate them at a bias inside the scan. Farther away, crosstalk shifts both qubits. An off-resonant spectator Xπ flips only part of the population, so the measured |ζ| becomes smaller than the true value.
- **Detune ratio (fringes/step)** sets the phase ramp in MHz: ratio ÷ delay step in µs. With the defaults it is 0.5 MHz. The ramp must exceed the target's frequency shift **at every bias** plus |ζ|, while each fringe keeps at least 10 delay points. If the shift is larger, use a narrower bias range, or a shorter delay step with a larger ramp. [Two-tone flux dependence](../../twotone/flux_dep/guide.md) with the coupler source shows the shift in advance.
- **Reps × Rounds** counts shots per delay and spectator state at each bias. The whole Run takes as long as one fixed-bias Run times the number of biases: about 45 minutes with the defaults and a **Relaxation wait** of 1 µs. Without a reset, the form starts at a much longer wait and the Run takes [a day or more](../guide.md#relaxation-wait).

## Read the figures

**Run** shows three panels with a common delay axis:

- The top panel shows the target's contrast `C = P(e) − P(g)` at the latest bias, with spectator I as circles and Xπ as triangles. The title gives that bias.
- The middle panel is the difference `ΔC = C(Xπ) − C(I)` at the same bias. Bars in both panels are one shot SEM.
- The map shows ΔC at every bias. A current is shown in mA, or in µA if the whole scan stays below 1 mA; the form and the saved data stay in A. White is zero, and biases not yet measured are also blank. The color limits follow the largest |ΔC| so far. A faster beat along the delay axis means a larger |ζ|, but a difference in fringe amplitude also gives a nonzero ΔC.

**Analyze** fits the two traces at each bias separately and plots `ζ = f(spectator in e) − f(spectator in g)` in kHz. The text below gives the bias before this Run, so that you can set it back. Bars are ±1 fit standard error. **Readout correction** uses only the two tables saved with the Run. Both must be usable, otherwise the figure reports **Readout uncorrected** and uses the measured contrast. As in [Idle ZZ](../idle_zz/guide.md), the qubits can use different linear, circle, or centroid3 classifiers.

The line breaks at a bias without ζ, and a note counts those biases. A bias has no ζ in these cases:

- A delay was not measured or a fit failed.
- A trace shows no clear fringe: the fit is not clearly better than a flat line (F below 8). Very weak fringes can also fall below this limit.
- The [sign of a fringe frequency is unknown](../idle_zz/guide.md#assign-the-frequency-sign), or the fringe is faster than twice the ramp. The qubit has then shifted by more than the ramp.

**A shift between one and three times the ramp can still give a ζ with the wrong sign.** The fit sees only the fringe's speed, so the line does not break there. Watch the top panel during the Run: if the fringes slow to a stop and speed up again at later biases, the shift has passed the ramp. Do not use ζ beyond that bias.

To see why a bias has no ζ, repeat it with [Idle ZZ](../idle_zz/guide.md), which draws both fits. That experiment reports ζ even without visible fringes, so check its curves.

## Next step

Choose a bias from ζ and its error bars; nothing is selected or written back. Set the source to that bias, recalibrate both qubits there, and confirm ζ with [Idle ZZ](../idle_zz/guide.md).

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
