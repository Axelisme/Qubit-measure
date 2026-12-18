# Readout-chain X180 T1

**Readers:** operator, agent. Measure T1 and the X180 flip probability from
state transitions between consecutive read pairs. Choose this over
`chain/t1` when the qubit is cold and rarely jumps on its own.

## Sequence and key settings

Each cycle repeats `π → wait → read → read` eight times without a reset.
The π pulse has phase offsets `0°, 0°, 180°, 180°`, repeated twice.
All sixteen reads use the same settings.

- Choose a calibrated **Pi Pulse**. Start **Relaxation delay** at zero to
  measure immediate leakage if f is detected. Set Stop near five times the
  expected T1 to cover the decay. The default is 101 points.
- **Sampling** defaults to `linear`. Choose `decay` to concentrate points at
  short waits and reduce acquisition time.
- Choose a calibrated single-tone **Readout**. Set its `post_delay` to at least
  ten resonator lifetimes. For linewidth $\kappa/2\pi$ in MHz, use at least
  $10/[2\pi(\kappa/2\pi)]$ µs.
- **Reps** counts cycles at each wait per round. **Rounds** repeats the sweep.

## Read the figures

**Run:** Read-pair correlation shows how repeatably adjacent reads agree.
A pulse that leaves the state unchanged can cause a dip because readout
relaxation leaves fewer excited states.

**Analyze:** Dots show transitions from g to g, e or, if detected, f.
Error bars are per-point standard errors with readout parameters held fixed.
Lines show the fitted probabilities. **T1** is the dominant decay time in
the excited population after an X180 from equilibrium. **X180 flip
probability** is the fraction of g and e interchanged by the pulse.
**X180 leakage to f** is measured separately at zero wait when f is detected;
its uncertainty includes readout uncertainty.

`J/dof` compares the weighted curve residual with the number of degrees of
freedom. Values well above one indicate disagreement beyond sampling error.
`f visibility V` gives the distance from f to the g–e segment in noise widths.

## Next step

Check that the sweep covers the decay and inspect the fit status before
accepting T1. Writeback proposes `$qubit.t1` and a T1 sample at the captured bias,
not the flip or leakage probability. See
[`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared workflow.
