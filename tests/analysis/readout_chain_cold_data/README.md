**Readers:** framework-dev. Trace the N90 wait sweeps and expected fit results in this fixture set.

# Cold-start replay data

**Last updated:** 2026-12-05

The samples come from the `readout-chain-research-20261203` formal simulation run, `scratch/t18/formal_data/<sample>`. Each fixture retains only the observed N90 means (`mbar`), the wait times in μs (`taus`), and the cycle counts (`ns`, converted to integer). It does not retain the truth, scenario, or fitted curves.

`reference.json` records the frozen `cold18.py` results from each sample's `result.json`. The SHA-256 of that implementation is `9f40f8d87f3d9f7cfd0ffb58a7cc6a8647ac8656a59d5f6169f428a31259c666`. The selected candidate is `A` or the one-based `B1`/`B2`. Residual J uses the selected fit's last solve weights, not the weights used to compare B candidates. Thermal e is the smaller g/e wait rate divided by the rate sum. The reference population SE propagates the reported temperature SE through that population conversion. At zero up-rate, the reference reports no symmetric SE; the one-sided population limit is `ratio_upper95 / (1 + ratio_upper95)`.

The `s137` and `s165` fixtures previously lost their output while recomputing weights for A. At zero wait, the two off-diagonal g/e transition probabilities were nonzero but too small to survive addition to the stationary projection. The regression checks that the fitter completes the three-state stage and selects the expected candidate.

The `s118-deadline` entry records the same sample's research A fit. The injected CPU clock stops the repo fit after A and verifies that it returns this fit rather than B. The research fitter returned A for `s295` after neither B met the decrement criterion, with J = 4,606,553. The repo fitter finds a three-state B1 with J = 2,785.78, below its warning line of 2,989.13. The test checks that the fitter keeps this B result rather than requiring it to reproduce the failed research search.
