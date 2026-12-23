# ADC integration window sweep

**Readers:** operator, agent. Choose an ADC window for nominal g/e separation, with an option to account for cycle time.

## Sequence and key settings

Optional **Reset** → omit or apply the calibrated **Qubit π pulse** → readout.

- Calibrate the **Qubit π pulse** and hold readout frequency and gain fixed. The **ADC window (log)** range starts at one quarter to four times the captured readout module’s ADC window, or 0.5–5.0 µs without a readout module. **Expts** starts at 31. Adjust the range to cover the SNR rise and leveling off. At every point the RF pulse duration is the largest rounded window plus 0.11 µs. Check that the RF pulse reaches the receiver in time to cover the ADC window.
- In **Readout**, check the pulse and ADC timing at the receiver. For readout `post_delay`, start at `5/(2πκ)` µs for linewidth κ in MHz. Compare herald → nominal Xπ at that wait and at a longer one when calibrating this delay.
- **Reps** starts at 1000 and **Rounds** at 30.
- **Qubit relaxation wait** starts at 5 × T1 (150 µs if absent). Enter a wait if T1 is invalid.
- **IQ skew penalty weight** of 0 ranks by SNR alone. A positive weight lowers the score for unequal spreads or uncancelled skew along the separation axis.
- The sweep spaces ADC windows geometrically, then rounds each window to the ADC clock. Use positive endpoints. Each round visits every window before the next round starts, so slow drift is less likely to look like a change with window length. The plot updates once per full round. If you stop the run, it keeps only full rounds and computes SNR from their pooled shots.

## Read the figures

SNR is the distance between the nominal g/e IQ centroids divided by their pooled single-shot spread along the separation axis. It is not population or measured assignment fidelity.

Both plots show measured SNR versus ADC window (µs) on a logarithmic axis with decimal ticks. Analyze marks the chosen window with a red dashed line. No shot SEM or pointwise SNR uncertainty is shown. Repeat nearby windows if small score differences would change the choice.

**Smooth method** and **Smooth strength** affect selection, not the raw measured values. Strength scales the wavelet threshold or sets the Gaussian σ in sample steps. If you stop before the first full round, Analyze reports that there is no complete sweep and makes no writeback proposal. Otherwise, any missing scores enter smoothing as zeros.

Leave **Duration t0 (µs)** blank or zero to maximize selection SNR. Enter a positive fixed time overhead to maximize SNR / √(ADC window + t0) instead. A smaller positive t0 favors shorter windows more strongly. The title reports the objective and the SNR at the chosen window.

## Next step

A writeback note marks a selection at either end of the measured window range.
Extend the indicated end and run the sweep again. The note does not block writeback.

For the change in integration time subtract the old window from the chosen one. The proposal updates `$qubit.ext.best_ro_length` and, for a pulse readout with the other calibration coordinates available, the resonator readout module and slot.

Shared GUI steps: [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
