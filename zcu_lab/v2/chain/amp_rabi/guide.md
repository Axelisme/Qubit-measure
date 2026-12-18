# Readout-chain amplitude Rabi

**Readers:** operator, agent. Calibrate the π and π/2 pulse gains from the probability of switching qubit
states. Consecutive reads give the state before and after the drive without
waiting for the qubit to return to thermal equilibrium.

## Sequence and key settings

Each repetition contains eight `drive → read → read` segments. The drive
turns by the same angle in all eight segments. Its phase offsets are
`0°, 0°, 180°, 180°`, twice. The two reads in every segment use the same settings.

- Use a drive calibrated near the qubit transition. Set **Rabi Pulse** to the
  waveform, length and carrier you want to keep fixed when using these gains.
- Set **Pulse gain** to cover the expected first maximum in switching
  probability. The default is −0.3 to 1.0 in 51 points.
- Use a calibrated single-tone **Readout**. Set its `post_delay` to at least
  ten resonator lifetimes so residual photons do not couple consecutive reads.
  For a linewidth $\kappa/2\pi$ in MHz, use at least $10/[2\pi(\kappa/2\pi)]$ µs.
- **Reps** counts cycles per point per round. **Rounds** repeats the whole sweep.

## Read the figures

**Run:** The read-pair correlation has a small dip where the drive leaves the
state unchanged: readout-induced relaxation can then leave fewer excited states.

**Analyze:** The dots show the probabilities for starting in g and ending in
g, e or, if detected, f. Error bars are per-point standard errors with the
fitted readout held fixed. Lines show the fitted probabilities. The two
driven states may be named in the opposite order without changing the gains.
The fit lets the flip-probability limits vary to absorb pulse imperfections;
those limits are not pulse fidelity.

The first positive maximum of `g → e` gives **π gain**. **π/2 gain** is half
that value. Read both gains in the result box and check the [π and π/2 markers](../../README.md#脈衝讀出鏈的分析圖)
against the measured points. `J/dof` is the weighted model residual per degree of freedom;
values much above one indicate more disagreement than the model's statistical
errors predict. In three states, `f visibility V` gives the distance from f
to the g–e segment in noise standard deviations.

## Next step

Check that the measured range covers the rotation being calibrated. Writeback
proposes the two pulse gains, their `x180` and `x90` slots, and π gain times
pulse length (`ext.pi_product`). A fitted gain above full scale (1) omits that
pulse and its slot only. The graph and results box still show the fit, and
`pi_product` still uses the fitted π gain. Its note flags a π gain above full
scale. See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for
the shared Run, Analyze and Writeback workflow.
