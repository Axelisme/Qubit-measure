# Heralded CZ optimization

**Readers:** operator, agent. Search for a two-line CZ using four measured herald classes, then validate it with independent seeds.

The fixed-depth return score ranks candidates. It does not estimate decay parameter `p`, gate fidelity or gate error.

## Sequence and key settings

In New Tab, select `heralded/cz_optimize`. Each shot runs an optional ordinary Reset and then uses mux readout to herald. It plays a CZ after every random Clifford, runs recovery and uses the same readout settings at the end. The scan uses one depth and only the interleaved arm. This entry does not accept `reset/mux_herald`, which keeps only one class, and it does not add I/Xπ preparation.

1. Check [positions and full mux order](../../two_qubit/guide.md#bind-qubit-positions-and-readout-tones). Both positions need a GE Post circle classifier and radius. Choose calibrated Xπ/2 and Xπ. Each X pulse uses the same generator as the CZ pulse at that position.
2. **Gate** references `$coupler.module.cz`. The form shows Invalid if the slot is missing or either local Z correction is null. To temporarily edit the starting point, choose **Convert to inline** on Gate. Both lines must have the same waveform shape and compiled duration. Evaluation 0 plays the original gate with its local Z corrections. For a FAST-DRAG asset, enter the original three I weights and β (ns) in **FAST-DRAG start weights**. CMA starts directly from those values. For cosine, leave the field blank. The starting point uses only the first I harmonic. Candidates use equal-length arb pulses. CMA searches two I harmonic ratios, FAST-DRAG β, one shared physical gain and two local Z angles. See [ordinary CZ optimization](../../two_qubit/cz_optimize/guide.md#sequence-and-key-settings) for spread fields and other starting points.
3. Set **Interleaved Clifford depth** near the middle of a known IRB decay. Enter 3–5 distinct **Clifford sequence seeds**. Every evaluation uses these seed identities and the same sequences. **Optimizer random seed** controls only the candidates. **Avoid frequencies (MHz)** marks the spectrum without affecting the score.

### Scoring and stopping

For each seed, acquire one round of **Reps**. For gg, ge, eg and ee, calculate the fraction whose terminal class matches the herald class. Qubit1 comes first. The denominator includes all terminal counts for that herald, including terminal Other, which does not count as a return. The run saves herald Other but excludes it from the score. Average the four classes with equal weight, then average all configured seeds with equal weight.

An evaluation has no score if any seed was not measured or if the denominator of any of the four classes is zero. A nonzero denominator with no returns gives a valid zero score. If a class is missing, Run finishes the seeds for that evaluation and stops. If evaluation 0 lacks a class, Run does not ask CMA for candidates. If a CMA candidate lacks a class, Run does not measure the rest of that generation or pass a partial generation back to CMA. **Stop** does not continue acquisition to fill missing-class diagnostics. Run saves completed rounds and still reports configuration, compilation or acquisition errors.

An all-zero envelope is not measured. CMA receives a loss of 1. This is not a measured zero score, cannot win and does not trigger a missing-class stop.

## Read the figures

- **Selection** shows scored evaluations. Error bars propagate shot SEM using the acquired shot counts for each seed and class. If any scoring cell has just one shot, the figure still shows the score but omits its overall SEM. The bars do not show across-seed spread or a gate error confidence interval.
- **Seed returns** shows conditional returns by seed and class. Crosses mark herald classes with no shots for a measured seed. Gray cells without a cross were not measured. An all-zero envelope is also unmeasured, but **Selection** marks the reason separately. Use this figure to inspect the acquired data even when there is no score.
- **Envelopes** and **Spectrum** compare the starting point with the best scored evaluation. Time is in µs and envelope amplitude uses the Qubit1 DDS gain-equivalent scale. The spectrum's horizontal axis is relative to the CZ carrier. Evaluation 0 lists the CMA initial mean, not the original pulse settings.

## Save and load

**Save All** uses Native tag `heralded/cz_optimize/fourier-v2`. For each measured seed, it saves 81 joint herald × terminal count bins. Each classification axis is ordered g, e, Other. Unmeasured bins store NaN. Native files also save seed identities, the three I weights, β (seconds), the shared gain, both local Z angles, peaks and starting-point display data. Labber exports only named parameters and peaks. **Load** rejects old node-based files and reports that it needs `fourier-v2`. Open old files with the version that wrote them. The new version uses the saved counts to recompute scores and identify missing classes. It does not guess why Run stopped from NaN. If only cfg cannot be restored, Analyze still works but cannot propose writeback.

## Next step

A proposal requires a valid evaluation 0 and at least one scored candidate with a nonzero envelope. A candidate completed before a missing-class stop can still win even if its generation was not passed back to CMA. Only a best score strictly higher than evaluation 0 preselects the proposal. Without improvement, the proposal retains the original gate and slot without preselecting them or adding an arb asset. If an asset referenced by those original settings is missing or its SHA-256 has changed, there is no proposal to write back the original.

If a CMA candidate wins, the proposal contains one shared arb asset and two calibration rows. One writes the complete gate to `$coupler.gates.cz`, and the other points `$coupler.module.cz` to it. Both inline pulses reference the new asset, and the gate stores the new gains and both local Z corrections. The remaining fields come from that Run's gate. Review and Apply the dependent items together.

Run both arms of [heralded RB](../rb/guide.md) at multiple depths with seeds that were not in the search. Check the decay shared by all four classes, the CZ gate error and its confidence interval. The highest search score is not independent evidence of improvement.

See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.
