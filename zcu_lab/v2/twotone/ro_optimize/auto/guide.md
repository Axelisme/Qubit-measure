**Readers:** operator, agent. Find a readout frequency, gain and ADC window by maximizing nominal g/e IQ separation SNR, then measure the selected settings once more.

# Readout search

## Sequence and key settings

Each shot optionally applies Reset, then omits the Qubit π pulse for nominal g or plays it for nominal e, and reads once. Calibrate the Qubit π pulse first. Check the readout pulse and ADC timing, and set the readout post-delay long enough for residual photons to decay. The Qubit relaxation wait starts at 5 × T1, or 150 µs if T1 is absent. Enter a wait if T1 is invalid.

Check the pulse and ADC timing under **Readout**. Set Start and Stop for **Readout frequency**, **Readout gain** and **Readout length**. These are continuous bounds, not point counts. **Readout frequency** and **Initial frequency** display three decimal places. **Readout gain** and **Initial gain** display five. Use nonzero gain bounds with the same sign and magnitude at most 1, and use a positive ADC window. Changing the window changes the RF pulse length by the same amount. For `flat_top`, leave room for both ramps at the shortest window.

Enter a positive Resonator kappa in MHz if the form cannot fill it from `$resonator.kappa`. The initial frequency range is the readout frequency ± κ, or the resonator frequency ± κ if there is no readout module. Keep the three Initial fields, set all three inside the bounds, or clear all three to let the coarse look pick the start. The form seeds the Initial fields from the saved readout module when its gain is nonzero. Otherwise they start blank.

Reps defaults to 500 shots per state at each search point. Max iterations defaults to 8. Set Confirm reps independently if you change Reps. Its initial value is nine times the default Reps.

### How the search moves

The search starts at the three Initial values. A coarse look checks the range and switches the start if another region scores clearly higher. Each local round measures 27 points in a box and fits a quadratic to the natural log of the score. It tries the model maximum and checks that move in the next round. If the move fails, the search returns to the earlier point and shrinks the box. If the predicted rise is small but a clear slope points out of the box, the search follows that slope. Before stopping normally, it checks the peak with two reductions in box size.

The endpoint is the last box model's highest point on normal completion, not the highest measured dot. A separate acquisition measures SNR at the endpoint.

### Assumptions and limits

The search assumes that the log score is smooth enough near a peak for a quadratic fit, that the readout stays stable during the run, and that measurement noise per point falls as the inverse square root of Reps. It uses the values in the form and does not require a dispersive shift χ.

At the default Reps, the checked upper bound on mean score loss within the final search box is about 3.4%.

A wide frequency range can leave the search on a shallow slope outside its last box. A second peak can also trap the search below the main peak. An endpoint at a form bound does not tell you whether settings beyond that bound are better.

## Read the figures

SNR is the distance between the nominal g/e IQ centroids divided by their pooled single-shot spread along the separation axis. It is not population or assignment fidelity.

- The three projections pair frequency, signed gain and length. Each title gives the value held fixed on the omitted axis, at the current box center during the search or at the endpoint after the run.
- The dots show measurements in the displayed round. Points farther from the slice fade, and gray marks an invalid score.
- The shaded background shows the latest accepted model inside its own box.
- The color bar gives the shared logarithmic score scale for the dots and model.
- The black line connects the sampled box centers and, when the run finishes, continues to the endpoint.
- A red star marks the settings being measured now. After the run it marks `Endpoint (confirmed)` if confirmation succeeded or `Endpoint` if it did not. A stopped run has no stars.
- The upper-right panel shows all measured points by iteration. Iteration 0 is the coarse look, and the line connects model scores at the starting point of each round.
- The `Confirm` star in the upper-right panel gives the independently measured score at the endpoint, with an error bar of ± one estimated standard error. Before confirmation, `Best so far` identifies the highest measured score and its coordinates when available.
- Short labels below the main title flag bounds or explain why the run stopped.

## Next step

| Label | What to do |
| --- | --- |
| `<axis> at upper bound` or `<axis> at lower bound` | The search stopped at that bound. If safe, extend that side and rerun. For negative gain, bound labels follow gain magnitude. |
| `Max iterations reached` | If the path is still moving, increase Max iterations and rerun. |
| `Too few points at iteration k` | Check the gray points in that round. Check the pulses and readout, then rerun in a range with valid scores. |
| `Stopped by user at iteration k` | Review the partial data, then rerun when ready to complete the search. Iteration 0 means the run stopped during the coarse look. |
| `No endpoint: SNR invalid in every coarse window` | Check that the Qubit π pulse and readout module let you see a change in qubit state before changing the search bounds. |

If you suspect a higher peak elsewhere, clear all three Initial fields and rerun, or set the three values near that peak. If the iteration panel says `Confirmation invalid`, the projections still mark the endpoint, but there is no writeback. Rerun to measure a valid confirmation.

With a valid confirmation, review the proposed frequency, gain and length for `$qubit.ext.best_ro_freq`, `$qubit.ext.best_ro_gain` and `$qubit.ext.best_ro_length`. For a pulse readout with the required calibration coordinates, the proposal also includes the resonator readout module and slot. Nothing is written until you confirm.

Shared Run, Analyze, Save and writeback steps: [Operator workflow](../../../operator-workflow.md).
