**Readers:** operator, agent. Set the wait sweep and read T1 and the thermal transition rates from the readout chain.

# Readout-chain T1

This experiment estimates the g/e relaxation time T1 and the thermal
transition rates from how the correlation between readouts decays over a
wait.

## Sequence and key settings

It needs one single-tone readout. It needs no π pulse, no qubit
frequency and no IQ classifier.

One cycle repeats `wait τ → read → read` eight times. All 16 reads use the
same readout settings, and the next cycle starts right after the last read.
Each wait point gets Reps cycles per round. Each round repeats the acquisition
and adds into the same sums. Run saves 90 IQ moment sums and a cycle count per
wait, not single shots.

Start the wait at 0 and set Stop to about 1.5 times the expected T1. Use at
least 31 points. If the plot shows little decay, extend the range and run
again before trusting the fit.

## Read the figures

Each blue dot is `r(τ)`, the correlation between the second read before a
wait and the first read after it. The experiment pools the same-pair IQ
covariances over all waits, weighted by completed cycles, and projects every
point onto the strongest direction of that pooled covariance. It divides the
across-wait covariance on that axis by the projected single-read variance.
`r(τ)` is a correlation, not an excited-state population.

During Run the dots have no error bars. The saved sums give `r(τ)`, but its
sampling error needs the fitted model.

Analyze, also after Load, fits all 90 statistics at once, not only the plotted
dots. `r(τ)` itself is not two exponentials when the reads change the qubit
state, because each wait starts from the state that the previous reads left,
and those reads followed a wait of the same τ. Analyze therefore redraws the
plot from a relaxed start: a thermal qubit read twice, then the wait. Each dot
is the measured `r(τ)` times the fitted model's ratio of the relaxed-start
correlation to its own `r(τ)` at that wait. The orange line is the
relaxed-start model, which is the sum of two pure exponentials: the g/e decay
and the f decay. A two-state result has the g/e decay only. Compare the line
with the dots to check that the fit follows the measured decay. A fit without
a g/e decay has no thermal state to start from, so its plot keeps `r(τ)` and
the model `r(τ)`. The error bars come from the fitted model's moment
covariance and the saved cycle counts, by the delta method, scaled by the same
ratio as the dots. They treat the fitted model and the IQ axis as fixed. If
that covariance cannot be computed, Analyze keeps the fit and draws the dots
without bars.

The box in the upper-right corner of the plot lists the results and `J/dof`. `J` is the weighted
residual over all 90 statistics, and `J/dof` near 1 means the model matches
the data within noise. When `J` exceeds `dof + 3√(2·dof)`, the status adds a
residual warning, and the result may be a wrong solution.

Analyze lists T1, the thermal e population and both thermal transition rates
with standard errors. When the up rate fits to zero, the population shows a
one-sided 95% upper limit if one can be estimated. The thermal e population
and both rates always describe g and e.

A completed three-state fit has two wait decays: the g/e relaxation
1/(Γ↑ + Γ↓) and the f decay 1/(Γ_fg + Γ_fe). Analyze splits the population
correlation between them. That correlation is the excess chance that the
qubit is in the same state after a wait as before it, counted for a thermal
qubit read twice. The decay with the larger share is T1 and the other is T1b.
T1 is the g/e relaxation time unless the reads leave so much population in f
that the f decay carries the larger share. Then the box writes `T1 (f decay)`
without a standard error, and the `$qubit.t1` candidate says that it is the f
decay time. The box shows T1b next to T1 when T1b carries at least 5% of the
correlation, and the plot adds a dashed line for the longer of the two
decays. Below 5% the box shows T1 only. The plot can still show a fast early
drop, because an f center far from g and e in IQ magnifies a small f
population. The f IQ center and the readout
transition parameters stay in the analysis result and the MCP reply. The
statuses "f not significant" and
"Three-state fit incomplete" report the two-state result. Either can still
carry a residual warning.

## Next step

The experiment does not report temperature. For positive rates with Γ↓ > Γ↑,
take the g to e transition frequency `f_ge` in Hz from a separate
measurement and compute
`T = h f_ge / [k_B ln(Γ↓ / Γ↑)]` in kelvin. A zero fitted up rate gives no
temperature.

Review the candidates before applying them. They are `$qubit.t1` in µs,
`$qubit.ext.thermal_e_population` as a fraction or the shown upper limit, and
`$qubit.ext.gamma_up` and `$qubit.ext.gamma_down` in 1/µs. A captured bias also
gives a T1 sample record. The `readout_chain_t1` MCP recipe runs the same
experiment and returns the same estimates and statuses. The shared GUI steps
are in [`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md).

## Known limits

- The fit was checked on sweeps from 0 to 1.5 times the true T1. A misjudged
  span and real hardware are untested.
- The model assumes that the wait never excites f from g or e. This holds
  while the f population stays below about 3 × 10⁻⁴.
- The method needs thermal g and e populations that are not strongly
  imbalanced. Lower qubit frequencies and higher temperatures help. On a very
  cold qubit the thermal rates approach zero, the fit sits at the edge where
  the states stop exchanging population, and numerical noise can flip the
  result. Treat fits in that regime as unreliable.
- Few thermal jumps give a large error. If the model predicts fewer than about
  20 up-jumps in 50 s, expect only an upper limit.
- Two fits can both reach a zero up rate without a residual warning, and the
  two-state result can depend on its starting point. A three-state fit can
  swap state labels. The residual warning caught the observed cases, but a fit
  below the warning line is not proven correct.
- Some fits take longer than 5 s on one CPU core.
