**Readers:** operator, agent. Set the wait sweep and interpret relaxation and thermal transition measurements from the readout chain.

# Readout-chain T1

Estimate the g/e relaxation time and thermal transition rates from how readout IQ correlations decay across a wait. The experiment needs one single-tone Readout. It does not need a π pulse, a qubit frequency, or an IQ classifier.

## Set the wait sweep

Each cycle repeats `wait τ → read → read` eight times. It uses the same readout settings for all 16 reads and adds no extra wait between cycles. Reps counts cycles per wait in each round. Rounds repeats the acquisition in software. The run saves 90 IQ moment sums and a cycle count per wait, not individual IQ shots.

Start at 0 and set Stop to about **1.5 times the expected T1**, with at least **31 points** (Expts). If the span is too short to show decay, repeat with a longer span before relying on the fit.

## Read the plot

The blue dots show the correlation `r(τ)` between the second read before a wait and the first read after it. The experiment pools the same-pair IQ covariances across all measured waits, weighted by completed cycles. It projects the measured points and the fitted model onto the strongest direction of that pooled covariance. It divides the across-wait covariance on that axis by the projected single-read variance. This is a correlation, not an excited-state population.

During Run, the error bars are the standard deviation across rounds divided by the square root of the number of rounds. One round cannot give a round-to-round error bar. Analyze, including after Load, uses the fitted model's long-run moment covariance and the cycle counts to propagate sampling error to `r(τ)` with the delta method. These bars treat the fitted model and the IQ axis as fixed; the saved moments cannot recover round-to-round scatter. If the fitted covariance cannot be computed, Analyze keeps the fit and shows the measured points without bars.

The orange line projects the model onto the same IQ axis as the blue dots. Analyze fits all 90 statistics jointly; it does not fit only the plotted points. Compare the line with the points to check that the fit describes the measured decay. The box below the plot shows `J/dof`, the weighted residual per degree of freedom across all 90 statistics. The status flags a residual warning if `J` exceeds `dof + 3√(2·dof)`. A result above that line may be a wrong solution.

## Use the result

T1 is the g/e relaxation time, not an f-state lifetime. Analyze lists T1, thermal e population, and both thermal transition rates with standard errors. At zero up rate it shows a one-sided 95% upper limit on thermal e population if estimable, not a symmetric error. A completed three-state fit also reports the f-state IQ and transition parameters. “f not significant” and “Three-state fit incomplete” report the two-state result. Either can still carry a residual warning.

The experiment does not report temperature. For positive rates with Γ↓ > Γ↑, use the measured g–e frequency `f_ge` in Hz and compute `T = h f_ge / [k_B ln(Γ↓ / Γ↑)]` in kelvin. Do not substitute a zero fitted up rate into this formula.

Review candidates before applying them. The candidates are `$qubit.t1` in µs, `$qubit.ext.thermal_e_population` as a fraction (or the indicated upper limit), and `$qubit.ext.gamma_up` and `$qubit.ext.gamma_down` in 1/µs. A captured bias also gives a T1 sample record. The `readout_chain_t1` MCP recipe runs the same experiment and returns the same estimates and status flags. For shared GUI steps, see [`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md).

## Known limits

- The fit was evaluated with sweeps spanning 0 to 1.5 times the true T1. Performance for a misestimated span and on real hardware has not been verified.
- Use this method when the thermal g/e populations are not strongly imbalanced. Lower qubit frequencies and higher temperatures favor this condition. When the qubit is very cold, the thermal transition rates approach zero and the fit sits near the boundary where the states no longer exchange population. Numerical noise can then flip the fitted result. The method does not handle this regime, so do not rely on the fit there.
- Low thermal population gives a large error when few thermal jumps occur. If the model predicts fewer than about 20 up-jumps in 50 s, expect that the fit may report only an upper limit.
- Two fits can both hit zero up rate without a residual warning. The two-state solution can depend on its starting point. A three-state fit can assign the wrong state labels; the residual warning caught the observed cases but does not certify a fit below the line.
- Some fits take longer than 5 s on one CPU core.
