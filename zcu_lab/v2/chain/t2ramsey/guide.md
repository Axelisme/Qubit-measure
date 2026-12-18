**Readers:** operator, agent. Measure free-evolution coherence (T2*) and the
Ramsey fringe frequency from transitions between successive read pairs.

# Readout-chain Ramsey

## Sequence and key settings

Each segment applies `π/2 → free-evolution delay → π/2 → read → read`.
The last π/2 phase advances with delay; neither pulse changes its carrier.
Both π/2 pulses receive the same phase offset: `0°, 0°, 180°, 180°`, twice
in each cycle. All reads use the same settings, without an equilibrium reset.

- Select a calibrated **π/2 pulse** and single-tone **Readout**. Set the readout
  `post_delay` to at least $10/\kappa$ to let the resonator empty between reads.
  For a linewidth $\kappa/2\pi$ in MHz, this is $10/[2\pi(\kappa/2\pi)]$ µs.
- Sweep **Free-evolution delay** from zero to about three times the expected T2*.
  Use at least ten points per observed fringe. **Reps** counts eight-segment
  cycles per point; **Rounds** counts passes through the sweep.
- Set **Detune ratio** so the phase ramp in MHz (fringes per step divided by
  the delay step in µs) exceeds the possible qubit–drive detuning magnitude.

## Read the figures

**Run.** Read-pair correlation can dip where the pulses leave the state
unchanged, because readout-induced relaxation leaves fewer excited states.

**Analyze.** Dots show transitions from g with standard errors at fixed fitted
readout; lines show the model. T2* is the decay time of the fringe envelope.
The fringe frequency is positive and includes the applied ramp. The two
driven states can be named in the opposite order without changing these results.
The fit lets the flip-probability limits vary to absorb pulse imperfections;
those limits are not pulse fidelity.
`J/dof` compares residuals with their statistical uncertainty. In a three-state
fit, `f visibility V` is the f center's distance from the g–e segment in noise
standard deviations.

## Next step

Use the fit only when fringes are visible. Writeback proposes T2*, a sample
record and the source pulse carrier plus the applied ramp minus the fringe
frequency. The fringe has no sign. If the correction is in doubt, repeat with
another ramp and check that both corrections give the same qubit frequency.
See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the
shared Run, Analyze and Writeback workflow.
