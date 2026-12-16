**Readers:** operator, agent. Run a one-tone range find and review the dip assignments.

# One-tone range find

Sweep resonator reflection over a wide frequency range to locate dips for a narrower follow-up scan.

## Sequence and key settings

Each shot plays and demodulates Readout at the same absolute RF, then integrates the ADC window to obtain IQ. Each round sweeps the full frequency axis, without qubit drive or state classification.

- Bind the resonator. Run [lookback](../../lookback/guide.md) first. Check the Readout generator, mixer, ADC, gain and timing window. **Trig offset** starts at flight time + `5/(2π·κ)` µs for κ in MHz, or flight time alone without κ. If flight time is missing, trigger and pulse length are both required and start blank. The pulse must cover the trigger plus **RO length** and be at least as long as the template.
- **Post-delay** lets the cavity empty. Start at `5/(2π·κ)` µs. To calibrate this wait, compare herald → nominal Xπ at this wait and at a longer wait.
- **Readout RF frequency** starts with blank Start and Stop. Enter absolute MHz, not a mixer offset. Use equal frequency steps and at least 11 distinct frequency points so Analyze can find dips. Leave room between each expected dip and the scan edges, and span each dip with several points. Run does not need a list of resonators.

For opening the form, refreshing sources, applying and saving, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).

### Analyze settings

In **Resonators**, enter comma-separated names such as `R1, R2` in increasing order of expected frequency. After Run or Load, the default is `R1`, not the current alias. Leave the whole field blank to skip naming. Enter at most 64 names, with no duplicates or empty entries between commas.

- **Min SNR** (default 8) is the dip prominence divided by the noise estimated after background removal. A higher threshold rejects more weak dips.
- **Max FWHM (MHz)** (default 25) limits the width at half prominence. The width is at least the mean of the frequency steps on either side of the dip. It is not a fitted linewidth.
- **Min separation (MHz)** (default 1) is the minimum spacing between candidate centers. If two are too close, keep the one with the higher SNR ÷ FWHM.

## Read the figures

The Live and Analyze figures are both titled `One-tone range find`. The horizontal axis is the quantized absolute RF (MHz). The vertical axis is the magnitude of the mean complex IQ (a.u.). Acquisition keeps only mean IQ, so there is no shot scatter from which to estimate shot SEM.

Analyze ranks candidates by SNR ÷ FWHM, selects up to the number of names, then assigns those names in increasing frequency order. If there are too few candidates, Analyze reports unmatched names. The assignments already made can also be wrong. With no candidates, the curve still appears. An incomplete sweep or nonfinite data causes analysis to fail. Rescan the full frequency window in that case.

- **Measured** is the measured curve. **Named dips** marks the named dips with red stars, with the name and frequency below each star.
- **Other dips** marks all unnamed candidates and the rejected dips listed in the summary with small black crosses. The plot and summary both omit rejections beyond the [survey’s per-gate limit](../../../../lib/zcu_tools/analysis/dips.py). The summary lists only the 10 highest-ranked unnamed candidates and reports how many it omitted.
- The summary reports the thresholds used, plus the first failed threshold and value for each listed rejected dip. It lists up to three dips per rejection category. For separation rejections, it also reports the frequency of the candidate that took precedence.
- The summary's `edges` marks scan edges that may still contain dips. Extend the window on that side to check for a dip outside the range.

## Next step

If a dip is only one or two points wide, reduce the step and scan again. Check the name and frequency, then use the dip as the center of the [narrow one-tone sweep](../freq/guide.md) and calibrate the linewidth separately.

Writeback proposes one `<name>.freq` row per named dip. Unnamed candidates and rejected dips do not produce proposals. Apply updates the active frequency or creates a resonator if the name does not exist. Check the spelling. If any frequency row fails, none of the selected rows is written. If historical frequencies are missing or the captured frequencies are out of order, the summary and writeback description ask you to check the identities. The absence of a warning does not verify the assignments.

## Recipe inputs

The `onetone_range_find` recipe runs Run and synchronous Analyze. It asks about writeback only if there are named dips.
An analysis exception returns `status="failed"` and `failure.reason`. If the child analysis is cancelled, the report has a null `summary` and gives the reason in `analysis_failure`. In either case, the recipe does not ask about writeback and still saves the acquired Run.
If you pass null for `reps` or `rounds` without supplying a value in `overrides`, Run readiness fails. See the [recipes README](../../../recipes/README.md) for other inputs.
