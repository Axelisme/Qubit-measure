**Readers:** framework-dev. Trace the five-read tuning sweep sums and replay expectations.

# Readout tuning sweep data

**Last updated:** 2026-12-06

[`t26_scene_000.npz`](t26_scene_000.npz) retains one sweep per axis
from scene 000 of the formal `t26-interior-v1` simulation in the
`readout-chain-research-20261203` map. Each array `<axis>_sums` has shape
`(31, 56)`: the source `(31, 30, 56)` array in
`scratch/t26/remote-output/scene-000.npz` was summed over the 30 rounds.
Each round has 1,000 blocks. The source archive's SHA-256 is
`023677adef262a8ce3daf86cb99092385fac3b6d8433449527dbc7004bbe4162`.

The expected `<axis>_r2` curve comes from the measured `score` field
for 30,000 blocks in the companion `scene-000.json`, not from the exact
model correlation. That checkpoint's SHA-256 is
`ef4d27ae310afef7eff4d8e62f33f2240713a15f86fa8b92060864cef2b6c5c4`.
The research estimator `bundle/panel.py` fits all ten projected cross
covariances by unweighted least squares. The research selector
`bundle/metrics.py` smooths the positive scores in log space with reflection
that repeats the edge cell.

`<axis>_pick` stores the zero-based index from `scratch/t26/analysis/results.tsv`
for scene 0 and `n = 30000`. This index also matches the companion checkpoint.

| Axis | Selected index | Measured r² at selected index |
| --- | ---: | ---: |
| Power | 22 | 0.28696110531090613 |
| Length | 14 | 0.26159988730385647 |
| Frequency | 16 | 0.27307431519818937 |
