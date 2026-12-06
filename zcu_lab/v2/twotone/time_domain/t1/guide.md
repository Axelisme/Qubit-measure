**Readers:** operator, agent. Measure T₁, the energy relaxation time after a π excitation.

## Sequence and key settings

Optional **Reset** → calibrated **Pi Pulse** → swept **Relaxation delay** → calibrated **Readout** → **Relax delay** between shots. Check the π pulse and readout timing before Run.

- The form prefills **Relaxation delay › Start** at 0 µs. It prefills **Relaxation delay › Stop** and **Relax delay** (the wait between shots) at `5 × qubit.t1`, or 150 µs each if no T₁ is stored. If the stored T₁ is invalid, fill in the blank **Stop** and **Relax delay** fields before Run. Aim to see the signal reach baseline.
- Use decay sampling to put more points early in the same window. Use **Dual exponential** only if the trace has a clear second timescale. **Skip leading points** removes early points from the fit, not the acquisition.

For `t1`, null disables **Reset**. Null **Readout** or **Pi Pulse** fails during selection, before overrides. Null sweep Stop/Expts, Reps or Rounds leaves a blank; required blanks left after overrides fail readiness before Run. Null **Dual exponential** or **Skip leading points** fails at Analyze.

See [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md) for the shared GUI steps.

## Read the figures

The live plot during Run and the plot produced by Analyze show the principal-axis projection of mean IQ (a.u.), not population, versus relaxation delay (µs). One bar is one shot SEM: retained-shot sample SD along that axis divided by √(retained shot count). It is not shot spread, round-to-round scatter or fit error. Points without sufficient shot statistics have no bar; mean-only files still load. Bars do not weight the fit.

Analyze overlays the decay curve and reports T₁ with fit standard error; a dual fit adds a second timescale. R² compares the residual with the variation of the data, not an acceptance cutoff.

## Next step

If the trace does not flatten, extend the delay window and keep enough points early in the decay.

Writeback proposes `qubit.t1` and its fit error, plus an independent T₁ sample when Run bias evidence is available. It does not change module slots. Review the curve and uncertainty before adopting it.
