**Readers:** operator, agent. Measure refocused coherence (T2 echo) from
transitions between successive read pairs without waiting for thermal equilibrium.

# Readout-chain echo

## Sequence and key settings

Each segment applies `π/2 → half delay → π → half delay → π/2 → read → read`.
The midpoint π pulse refocuses slow frequency drift. The final π/2 phase
advances with total delay at fixed carrier. All three drive pulses receive
the same offset: `0°, 0°, 180°, 180°`, twice per cycle. All reads use the
same settings.

- Select calibrated **Pi/2 Pulse**, **Pi Pulse** and single-tone **Readout**.
  Set readout `post_delay` to at least $10/\kappa$. For linewidth $\kappa/2\pi$
  in MHz, this is $10/[2\pi(\kappa/2\pi)]$ µs.
- Sweep **Total echo delay** from zero to about three times the expected
  T2 echo. Use at least ten points per fringe. **Reps** counts eight-segment
  cycles per point; **Rounds** counts passes through the sweep.
- **Detune ratio** sets the fringe advance per step. Zero disables the phase
  ramp. Analyze uses the actual ramp saved with the data, not the form value.

## Read the figures

**Run.** Read-pair correlation can dip where the pulses leave the state
unchanged, because readout-induced relaxation leaves fewer excited states.

**Analyze.** Dots show transitions from g with per-point standard errors at
fixed fitted readout. Lines show the model. T2 echo is the decay time of
the refocused coherence envelope. The two driven states may be named in
the opposite order without changing T2 echo. The fit lets the flip-probability
limits vary to absorb pulse imperfections; those limits are not pulse fidelity.
`J/dof` compares residuals
with their statistical uncertainty. In a three-state fit, `f visibility V`
is the f center's distance from the g–e segment in noise standard deviations.

## Next step

Check that the model follows the data and the sweep captures the decay.
Writeback proposes `$qubit.t2e` in µs and a sample record at the measured bias.
See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the
shared Run, Analyze and Writeback workflow.
