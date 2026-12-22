**Readers:** operator, agent. Set the wait sweep and read T1 and the thermal populations from the readout chain.

# Readout-chain T1

Measure T1 and the thermal populations of g, e and, when detected, f from how
long the qubit state persists between read pairs. Open **New Tab → chain → t1**.
Use a single-tone readout. You do not need a π pulse, qubit frequency or IQ classifier.

## Sequence and key settings

One cycle repeats `wait τ → read → read` eight times, using the same settings
for all 16 reads. Reps sets the cycles per wait per round. Each round runs the
whole sweep, with no reset between points.

Set the readout post_delay to at least 10/κ (1.6 µs divided by κ/2π in MHz).
A shorter gap lets cavity field carry over and can bias T1 or mimic an f state.
Under **Wait before each read pair**, start at 0. The form starts with 101 points
out to 5 × the expected T1. Use `linear` for even spacing or `decay` to put more
points early in the same range. Use at least two positive waits and sample the drop.

At T1 = 50 µs, 101 points, Reps 1000 and Rounds 10, estimated acquisition takes
17 minutes with `linear` or 13 minutes with `decay` (27% less, simulated).
Time scales with Reps × Rounds and the sum of all wait and read durations.
To shorten a run, use `decay`, reduce the point count, or shorten Stop while
still sampling the decay. If the signal has barely decayed at Stop, extend it.

## Read the figures

Run shows read-pair correlation, not e population. Analyze shows correlation
for a relaxed start on top. Its bars are model-based sampling errors. Below,
compare the fitted curves with the measured transitions starting in g and e.
The lower bars are one sampling standard error per point with readout held fixed.
The lower axes run from 0 to 1. A noisy estimate can fall outside: its point is
then cut off, and only the part of its bar inside the axes shows.

The box gives T1 for the dominant decay mode and the populations the qubit
relaxes to, with standard errors that include readout uncertainty. A second mode
can appear as T1b. `J/dof` near 1 means the decay fits within sampling noise.
Treat a fit that did not converge or an error as large as the estimate as provisional.
A two-state fit does not rule out f; low `f visibility V` makes e and f hard to separate.

## Next step

Review the T1 and thermal-population candidates before applying them. If the
shortest positive wait missed the drop, sample earlier and run again.
Use `readout_chain_t1` via MCP, or follow the shared steps in
[`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
