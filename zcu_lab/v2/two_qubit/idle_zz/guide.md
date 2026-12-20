# Idle ZZ

**Readers:** operator, agent. Measure how much one qubit's frequency changes when its neighbor goes from g to e, using two Ramsey traces at a fixed operating point.

Without a reset, the neighbor's I and Xπ preparations start from its thermal mixture. The result then compares two mixtures, not pure g and e. If the neighbor starts in e with probability p, a small ζ reads about `1 − 2p` times its true value: p = 0.11 gives 0.78 times. The fringes also lose contrast.

## Sequence and key settings

Each shot runs **optional Reset → spectator I or Xπ → target π/2 → free evolution → target π/2 with a phase ramp → terminal mux readout**. At every delay the spectator gets I and then Xπ in two neighboring shots, so slow drift affects both traces almost equally.

- **Calibrations come from the library.** Run uses the target's `x90`, the spectator's `x180` and `$mux.module.readout` exactly as saved. Open **Resolved configuration** to check the components, generators, frequencies, gains, readout tones and waits. If one is missing, the form names the slot and blocks **Run**; the pulses that this target does not play may be missing. After changing a calibration, click **Refresh**. Both qubits need circle classifiers with radii from [Two-qubit single-shot GE](../singleshot_ge/guide.md) under the same readout settings. Both experiments play only these two readout tones. Check the [qubit positions and tone order](../guide.md#bind-qubit-positions-and-readout-tones). No coupler binding is needed.
- **Reset** starts at `$mux.module.reset` and is blank if that slot is unset. To keep only shots that start in gg, select a `reset/mux_herald` module from the library. See [readout and wait](../guide.md#herald-reset-and-dedicated-heralded-entries).
- **Ramsey target** selects the qubit that gets both π/2 pulses. The other one is the spectator. Both choices measure the same ζ, so a second Run with the other target is a consistency check.
- **Delay** starts at 0–10 µs with 101 points. Use at least six evenly spaced delays and at least 10 points per fringe. Cover about 3×T₂* to see the decay. The frequency error shrinks as the window grows, until the fringes have decayed.
- **Detune ratio (fringes/step)** sets the phase ramp of the second π/2 pulse: ramp in MHz = ratio ÷ delay step in µs. With the defaults it is 0.5 MHz. Its magnitude must exceed the qubit frequency error plus the expected |ζ|, or the signs of the fringes are ambiguous.

## Read the figures

Both figures plot the target's contrast `C = P(e) − P(g)` against the actual delay. Shots classified as Other count in the denominator. Circles are spectator I and triangles are spectator Xπ. The lower panel is the difference `ΔC = C(Xπ) − C(I)`. An oscillating ΔC alone does not prove a frequency shift, because a difference in fringe amplitude also causes it.

Each bar is one **shot SEM**, not the fit error or the spread between rounds. If both qubits have a 3×3 confusion matrix, the counts are corrected for readout errors and the figure says **Readout corrected**. The bars then include the noise added by the correction and treat the matrices as exact. Corrected values can exceed ±1. In **Analyze**, turn off **Readout correction** to plot the measured fractions.

**Analyze** fits a decaying cosine to each trace separately and draws the fits as lines. The lower line is the difference of the two fits, not a third fit. The table lists each fringe frequency, T₂* and their fit standard errors. R² is the fraction of the measured variation that the fit explains. A trace without visible fringes still gets a fit, so check that the line follows the points before using ζ. **not resolved** means the delay window cannot determine T₂*.

### Assign the frequency sign

**ζ is the target's frequency with the spectator in e minus its frequency in g.** A positive ζ means that exciting the spectator raises the target's frequency. The phase ramp is the same for both traces and a higher qubit frequency slows a positive-ramp fringe, so `ζ = f(I) − f(Xπ)`, where f is the fringe frequency with the sign of the ramp. The error of ζ combines both frequency standard errors.

A fit gives only |f|. Its sign is known only if the qubit's frequency error is smaller than the ramp, so |f| must lie between 0 and twice the ramp, at least `max(1 / delay span, frequency SE)` from both. Otherwise the title shows **ζ unavailable** and the table gives the reason. A frequency error between one and three times the ramp also puts |f| in that range and gives the wrong sign, so keep the target's frequency calibrated. ζ is also unavailable when a delay was not measured or the herald kept no shots there.

## Next step

If ζ is unavailable, follow the reason in the table. For an unknown sign, recalibrate the target's frequency or increase the detune ratio while keeping 10 points per fringe. For a ζ error that is too large, add shots or lengthen the window. To see how ζ depends on the coupler, scan [Idle ZZ versus coupler bias](../idle_zz_flux_dep/guide.md). Nothing is written back.

For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
