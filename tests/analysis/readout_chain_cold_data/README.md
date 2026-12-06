**Readers:** framework-dev. Trace the N90 wait sweeps and expected fit results in this fixture set.

# Cold-start replay data

**Last updated:** 2026-12-05

The samples come from the `readout-chain-research-20261203` formal simulation run, `scratch/t18/formal_data/<sample>`. Each fixture retains only the observed N90 means (`mbar`), the wait times in μs (`taus`), and the cycle counts (`ns`, converted to integer). It does not retain the truth, scenario, or fitted curves.

`reference.json` records fits of the tracked sweeps using the analytic LM Jacobian. It replaces the initial references from `cold18.py` because roundoff changes the path taken by the bounded solver and can change which candidate converges. The selected candidate is `A` or the one-based `B1`/`B2`. Residual J uses the selected fit's last solve weights, not the weights used to compare B candidates. Thermal e is the smaller g/e wait rate divided by the rate sum. The reference population SE propagates the reported temperature SE through that population conversion. At zero up-rate, the reference reports no symmetric SE; the one-sided population limit is `ratio_upper95 / (1 + ratio_upper95)`.

The `s137` and `s165` fixtures previously lost their output while recomputing weights for A. At zero wait, the two off-diagonal g/e transition probabilities were nonzero but too small to survive addition to the stationary projection. The regression checks that the fitter completes the three-state stage and selects the expected candidate.

The `s118-deadline` entry uses an injected CPU clock that stops the fit after A. For `s295`, the analytic LM fit returns the two-state A with a residual warning, as the research fitter did. This sample is close to a disconnected g/e chain at zero wait. Tiny changes in the Jacobian can change the A endpoint and the seeds it supplies to B, so reaching a three-state candidate is not robust here.

`lm_jacobian.npz` stores packed parameter points, movable column indices, waits in μs, and reference Jacobians of observed minus predicted N90 with identity weights. Rows are wait-major. The two- and three-state points use the fixed-weight fit reference parameters, with f parameters set to zero for two states and the g→e wait rate set to zero for the boundary case. The near-disconnected point is iteration 68 (zero-based) of the second A pass of the complex-step fit of `s295`. Each point uses zero wait and the first nonzero wait.

The Jacobian references come from a separate 65-digit evaluation of the N90 polynomial means. It integrates zero-, one-, and two-jump readout paths with 32- and 12-node Gauss–Legendre rules for one and two jumps, multiplies the moment transfers along each monomial, and solves the stationary equations using off-diagonal transition probabilities. Differentiation uses an imaginary step of `1e-40` before rounding the derivatives to float64.
