**Readers:** operator, agent. Run the one-tone spectrum and review the resonance fit.

# One-tone resonator spectrum

Measure the resonator center and full linewidth (FWHM) from a narrow one-tone sweep of complex IQ.

## Sequence and key settings

Each shot plays one readout pulse → demodulates at that same swept RF → integrates over the ADC window. Each round covers the full RF grid. There is no qubit drive or state classification.

- Bind `resonator` and measure flight time with [lookback](../../lookback/guide.md). If the center is unknown, start with [range find](../range_find/guide.md). Check **Gen ch**, **RO ch**, **NQZ** (output Nyquist zone), and **Mixer freq** (blank for a route without a mixer) against that wiring. **Gain** is DAC full-scale fraction, not power. Leave **Classifier** at None.
- **Readout › Phase** rotates the transmitted carrier in degrees; it is not the Homophasal circle phase. **Pre-delay** moves the transmitted pulse but not **Trig offset**. Move the trigger by the same amount if the ADC window should stay at the same place on the pulse.
- **Trig offset** starts at flight time plus `5/(2π·κ)` µs for linewidth κ in MHz, or flight time alone without κ. The pulse starts no shorter than the template and extends to cover the trigger plus **RO length** (template length minus 0.03 µs). If flight time is missing, fill the required trigger and pulse length. Check the ADC window against the arriving pulse.
- **Post-delay** lets the cavity empty. Start at `5/(2π·κ)` µs; to calibrate this wait, compare herald → nominal Xπ with a longer wait. **Relax delay** is the separate wait after each shot.
- **Readout RF frequency** starts at the captured center ± 1.5 linewidths. Right-click its heading to choose the fields. Enter Start/Stop, or Center and full Span (endpoints Center ± Span/2). With Expts the sweep includes the endpoints. With Step, enter a Step toward the stop, no larger than the span; a partial final step is dropped. For example, 0.3 MHz over 1 MHz stops 0.9 MHz from the start.
- Use **Sampling mode › Linear** for a first fit. **Homophasal** keeps the effective endpoints and count but spaces samples in circle phase. Use the prior fitted **Resonance frequency**, **Linewidth (FWHM)** and **Circle phase offset** (rad), not the transmitted pulse phase. If the old calibration is unreliable, return to Linear.

For tab setup, refreshing sources, applying and saving, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).

### Electrical delay seed

**Electrical delay seed** (µs) applies to both fit modes. When Run or Load prepares Analyze, the field shows a saved delay only if both generator and ADC match the sweep in its captured parameter source. A bound source with no matching delay leaves the field blank. A source with a saved readout route but no `$resonator` binding instead reports an Analyze preparation error. Keep or edit the seed to guide the fit without fixing the delay. Clear it for automatic search with a 100 µs cap. Analyze does not restore a cleared seed. Zero and negative seeds are valid. ADC flight time is not this calibration. The default hanger fit can select a different branch if the seed conflicts with the measured IQ.

## Read the figures

Analyze fits both quadratures: the center locates the resonance, and FWHM gives its frequency width.

Run and Load use the same shot totals. Vertical bars show one standard error of the mean, propagated through magnitude or corrected phase with the fit held fixed. The calculation includes I/Q covariance. A missing bar can mean too few shots, missing statistics or an undefined derivative, for example at zero magnitude. The IQ scatter has no bars.

Native Load requires shot totals. Use the historical checkout for [offline analysis](../../../../migrations/README.md#reanalyze-mean-spectra-offline) for older mean-only Native files. Labber exports the mean curve only.

- **Run** plots `|mean(I + iQ)|` (a.u.) versus acquired absolute RF (MHz). Widen the scan if either flank is clipped. Increase averaging when noise hides the feature.
- In **Analyze**, leave **Fit mode** at **One pole** for the single-resonance result below. Choose **Two poles** to fit a mixture to the same sweep without running again.
- **One pole** shows three panels in one `fit` figure. All three omit the first and last measured sweep points, which are not fitted. The phase and magnitude model curves use a denser frequency grid. In the upper left, check whether normalized IQ follows the fitted circle after removing electrical delay and the fitted background. In the upper right, compare corrected phase (rad) with the ideal phase fit versus RF frequency (MHz). Systematic departures in either panel can reveal a mismatch even when magnitude agrees.
- The bottom panel compares raw IQ magnitude (a.u.) with the total fit versus RF frequency (MHz). The dashed black line marks the fitted center, which need not coincide with the notch minimum. The legend gives center and FWHM in MHz, without fit standard errors. The panel also lists the loaded quality factor; for a hanger, it adds the coupling and internal quality factors. If the fitted parameters do not imply a positive internal quality factor, the panel labels it “not physical”. Choose **Resonance model** `hm` for a hanger notch, `t` for a transmission peak or `auto` to choose from magnitude.
- The bottom panel draws the background envelope and lists its slope when **Fit amplitude background slope** is enabled. It lists the quadratic coefficient when **Fit phase background curvature** is enabled. Drop a term if the scan cannot distinguish it from the resonance.
- The **Analyze figure** title and **Analyze summary** report the same fit-quality metrics. R² compares with the mean predictor (1 exact, 0 as good as the mean, negative worse). Normalized residual RMS divides RMS mismatch by the observed range. Both use the interior I and Q, not the magnitude alone. The title shows “unavailable” when a metric cannot be computed. Reps × Rounds are configured, not completed shots.

### Compare the residual with shot noise

Read **J/df** in the title or `j_per_dof` in the summary. It compares the total fit with the measured mean IQ at each interior frequency. It accounts for the size and direction of the shot noise in both quadratures. A large value means the residuals are large relative to the estimated uncertainty of the means. Inspect the panels for a pattern before changing the model.

Do not use 1 as a pass threshold. The fit does not minimize this score. A few shots give an uncertain noise estimate, and the calculation assumes independent frequencies. It does not account for slow drift.

**J/df unavailable** means the summary value is null. Even one fitted point with fewer than three shots or a singular covariance prevents scoring the entire sweep. The score also needs positive degrees of freedom, a finite result and, for a mixture, two resolved poles. You can still inspect the total fit.

### Fit a two-pole mixture

Set **Resonance model** to `hm` for Hanger, `t` for Transmission, or `auto` to choose the response from the fitted window's magnitude. `auto` does not change **Fit mode**. The amplitude-slope and phase-curvature switches and electrical-delay seed apply to this fit too.

The figure and summary name the response used. All three panels compare the measured IQ with predictions from one complex fit. Corrected IQ removes the common background and electrical delay. Hanger retains the fitted mismatch rotation. The dotted line from the origin to the common circle center shows that angle. Transmission has no direct path or mismatch angle. Both models use the common circle center as the phase reference.

When the scan resolves both poles, the summary lists the centers from low to high frequency, their effective weights, and the **Common FWHM**. Blue marks the lower frequency and red the higher frequency, not qubit states. In corrected IQ, the dashed gray circle is a geometric reference at full weight, not another sweep. The blue and red circles scale that geometry by the corresponding fitted weights. The colored dots on the black curve mark the total fit at the two centers. In the phase and magnitude panels, the dashed colored curves show each pole at 100% weight using the same fit parameters. The vertical lines mark the centers, which need not coincide with magnitude minima or maxima.

When the scan is unresolved, the panels show the data and the total fit without individual pole results. **FWHM fit estimate** comes from the total fit and is not a verified linewidth. A failed total fit reports an error instead.

The centers, weights and widths are point estimates. The displayed digits do not indicate measurement precision. The pointwise bars do not estimate parameter errors or confidence intervals for the fit. Check all three panels for systematic departures from the fit. See the [fitter contract](../../../../lib/zcu_tools/analysis/fitting/README.md#two-pole-iq-fitting) for what the data must support before the analysis reports individual poles.

## Next step

Two poles proposes no writeback, even when it resolves both poles.

### Use the One pole fit

For a refined scan use `center_fit ± 1.5·FWHM_fit` with several samples per linewidth. The center correction is `center_fit − center_previous`. Confirm state separation separately; a resonance fit does not measure it.

Writeback proposes resonator frequency, linewidth, circle phase, and a readout differing only in RF frequency (accept the module and slot rows together to select it). With the default hanger settings, delay also needs a known generator/ADC route and a distinguishable nonuniform branch that agrees with the seed, if supplied. Aliases on uniform or gapped grids, unresolved branches in the bounded search, and seed conflicts suppress the delay proposal without discarding a resolved resonance. Other fit settings retain the seed-or-nonuniform-grid rule for a known route.

The default hanger fit rejects a linewidth if the scan clips either half-width flank or samples the feature too sparsely. Widen a clipped scan and add points around a narrow notch, then reanalyze. The [One pole adapter](gui.py) can propose scalar updates without a capture object, and a module if the saved cfg supplies the readout pulse. [Native Load with no snapshot](../../../../lib/zcu_tools/gui/app/measure/services/load.py) supplies an empty capture, not an absent capture object. With a saved readout route, the missing `$resonator` binding prevents Analyze preparation rather than yielding a partial writeback draft. Without a saved cfg there is no module or slot proposal; scalar candidates can still be generated, but they need a resolvable destination for [Preview or Apply](../../../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply).

## Recipe inputs

`onetone_spectrum` runs **One pole** only. Its report copies [the residual diagnostic](#compare-the-residual-with-shot-noise) from Analyze. If Analyze fails, `j_per_dof` is null. Check `analysis_failure` to distinguish a failed analysis from a fit without a score.

Omit both `center_mhz` and `span_mhz` to keep the sweep. Supplying only one, even null, returns `needs_parameters` before Run. Supplying both with either null clears both endpoints; unless `overrides` restores them, Run readiness fails.

Null `readout_ref` is rejected when selecting the required Readout, before Run. Supplying `gain` converts Readout to inline before setting the value. Null `gain`, `points`, `reps` or `rounds` goes to the Run Form; unresolved required fields fail readiness after overrides. Null `model_type`, `fit_bg_amp_slope` or `fit_bg_phase_curvature` is rejected at Analyze, after acquisition. Omit `edelay` to keep the prefilled **Electrical delay seed** (µs), or pass null to clear it and use automatic search. The recipe saves completed Run data even if Analyze fails.
