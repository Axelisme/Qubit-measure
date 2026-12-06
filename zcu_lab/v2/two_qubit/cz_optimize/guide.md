# CZ optimization

**Readers:** operator, agent. Optimize the pulses from a calibrated two-line CZ, then validate the result with independent seeds.

The score is terminal P(g,g) averaged equally across seeds. It is not gate fidelity.

## Sequence and key settings

Each shot runs optional Reset, plays a CZ after every random Clifford, then runs recovery and terminal mux readout. All evaluations use the same seeds.

1. Check [positions and full mux order](../guide.md#bind-qubit-positions-and-readout-tones). For both positions, choose calibrated Xπ/2, Xπ and circle classifiers. Each X pulse must use the same generator as the CZ pulse at its position. For mux herald, check [readout and retention conditions](../guide.md#herald-reset-and-dedicated-heralded-entries).
2. **Gate** references `$coupler.module.cz`. The form shows Invalid if the slot is missing or either local Z correction is null. To temporarily change the starting point, choose **Convert to inline** on Gate. Both lines must use the same shape and duration, with shape `cosine`, `gauss`, `drag`, `const`, `arb` or `flat_top`. Run compares the total compiled durations on the two generators, including any zero-amplitude tail added by the compiler. The signed gains and phases may differ.
3. Set **Interleaved Clifford depth** near the middle of the measured IRB decay. Enter 3–5 distinct integers in **Clifford sequence seeds**. **Optimizer random seed** controls the candidates, not the Clifford sequences.
4. In **Avoid frequencies (MHz)**, enter absolute laboratory frequencies, such as measured transitions to avoid driving. If blank, the spectrum shows no frequency bands. The field does not enter the optimization objective.

Evaluation 0 plays the original pulses with their original local Z corrections. An asymmetric starting `arb` plays unchanged. If the original pulse is a FAST-DRAG asset, enter its generating `c1`, `c2`, `c3` and signed β (ns) in **FAST-DRAG start weights**. CMA starts directly from those four values without fitting the asset samples. If the field is blank, a `cosine` starts with only `c1` and β equal to zero. For other waveforms, CMA first projects I onto the three harmonics, then chooses β to minimize the Q residual.

Let `T` be the shared total compiled duration. I is the weighted sum of the first three `1 − cos(2πnt/T)` terms, and Q is `(β/2π)·dI/dt`. At both ends, I and its slope are zero. Q is zero but its slope is unconstrained. CMA holds the largest-magnitude starting I weight and its sign fixed, then searches the other two weights as ratios to it. This avoids searching overall amplitude twice. Each Run searches six coordinates: the two ratios, β, the field multiplier `g` and two local Z angles.

| Field | Physical quantity |
| --- | --- |
| Initial I harmonic ratio spread | Initial standard deviation of the two free I weights relative to the magnitude of the fixed weight. |
| Initial FAST-DRAG β spread | Initial standard deviation of β in ns, default 10 ns. β can be positive or negative. |
| Minimum field multiplier g, Maximum field multiplier g, Initial gain spread | `g` is the field multiplier shared by both lines. The range must include 1, and the spread is in ln g. Run converts each line's raw gain once at the start, using the original envelope peak for FAST-DRAG and cosine and the projected envelope peak for other waveforms. After that, it only multiplies by `g`. If the maximum raw gain on either line lies outside ±1, Run reports an error before acquisition. |
| Initial local Z spread | The two virtual Z angles applied after each CZ, in deg. |

For a nonzero candidate, divide I and Q by the complex envelope peak to preserve their ratio. An all-zero candidate gets a zero score without acquisition and cannot win. If the starting I envelope is all zero, Run reports an error before acquisition. Candidate duration stays fixed at the starting total duration. Each candidate uses one complete in-memory arb envelope with a zero tail padded to a multiple of 16 samples. Memory usage is about the total sample count. If that exceeds capacity, QICK reports an error on upload.

The total number of evaluations is `1 + Optimizer generations × Candidates per generation`. Each measured candidate uses the same number of seeds and the same Reps. For each seed, the denominator is the retained shots, including other. If a seed has no retained shots, Run identifies that seed. On Stop, the result keeps the shots already retained for an unfinished candidate but does not calculate its objective value.

## Read the figures

- **Fit** marks the highest-scoring complete measured evaluation. The right column shows its P(g,g), retained-shot SEM and named physical parameters. The error bars show the same SEM, not spread across seeds. If evaluation 0 wins, the parameters are the CMA initial mean, not the original pulse settings.
- **Envelopes** overlays the displayed envelope for evaluation 0, the CMA initial mean and the best CMA candidate. Time is in µs. Amplitude uses the Qubit1 DDS gain-equivalent scale, including the relative amplitudes of the original `flat_top` ramp and plateau.
- **Spectrum** uses complex I/Q to compare evaluation 0 with the best evaluation. The CZ carrier is at 0 MHz. Each trace uses its own carrier component as 0 dB. The figure converts the frequencies to avoid to offsets from the carrier and marks ±0.5 MHz bands around them.

## Save and load

**Save All** uses Native tag `two_qubit/cz_optimize/fourier-v2` to save classified counts, the starting envelope, the complex peak and named parameters. It saves all three I weights, `i_coeff_1` through `i_coeff_3`, so the figure can be redrawn without knowing which was fixed. β is in seconds and angles are in rad. The starting duration is in the `duration` field of `/docs/run_values`, also in seconds. Labber exports only the named parameters and peaks.

**Load** rejects old node-based results and reports that it needs `fourier-v2`. Open old files with the version that wrote them. Load also rejects new files that lack the starting duration. If only cfg cannot be restored, the figures remain available, but the spectrum has no bands for the frequencies to avoid and there is no writeback.

When the starting pulse references an `arb` asset, the Native file also saves the asset path and SHA-256. This includes asset ramps for `flat_top`. If an asset is missing or has changed, the Analyze summary gives the path and reason. Analyze uses the saved duration and samples instead of reconstructing the starting point from the current asset.

## Next step

If a CMA candidate wins, the proposal contains one shared arb asset and two calibration rows. One writes the complete gate to `$coupler.gates.cz`, and the other points `$coupler.module.cz` to it. Both inline pulses reference the new asset. The gain conversion uses the best `g` and the outputs of the old and new envelopes. The gate also updates both local Z corrections. The carrier, phase and delays come from that Run, not the current form or Library.

If evaluation 0 wins, the two proposed rows retain the original gate settings from that Run and add no asset. If an asset the original gate references is missing or has changed, the Analyze summary gives the path and reason and does not propose writing back the original. The proposal is preselected only if the best score exceeds evaluation 0. Review and apply the dependent items together, then check the receipt.

Validate with [ordinary paired RB / IRB](../rb/guide.md). Check the new gate's pulses and corrections and confirm that the slot points to it. Use seeds that were not in the search and compare gate error and CI. The highest P(g,g) during the search is not evidence of improvement.

See [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md) for the shared GUI steps.
