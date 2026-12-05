**Readers:** operator, agent. How to sweep readout gain, read the score and review the proposed gain.

# Readout power tuning

Sweep readout gain at a fixed frequency and length. The experiment picks a gain
by the repeatability of two consecutive reads, without normalizing by readout time.

## Sequence and settings

Each block plays the point's X pulse, then reads five times. The X pulse mixes
the two qubit populations across blocks and does not need exact π calibration.
Every read uses the readout module's trigger timing and post-delay. There is no
additional recovery wait between blocks.

Set the module's **Post-delay** long enough that residual photons no longer
correlate consecutive reads. Increase it and repeat the sweep if needed to
check that the result does not depend on leftover photons.

With a positive current gain, the default bounds are 0.5 and 1.41 times that
gain, with the upper bound capped at 1.0. The sweep is logarithmic and takes at
least 31 points. Each point takes the same number of blocks, by default
1,000 per round for 30 rounds. **Readout length** sets the ADC window. The
pulse length changes by the same amount, leaving the trigger offset unchanged.

## Read the plots and review the gain

The upper panel shows measured r², the squared correlation of adjacent reads
after IQ projection. The orange line shows the five-point smoothing in log r²
converted back to the plotted scale. The red dashed line marks the best cell on
that curve; a cell scored zero cannot win. The gray dotted line marks the
original gain. The lower panel separates the retention per read, λ (QND), from
the single-read reliability, R (SNR), with r = λ·R.

Live error bars show the standard deviation of the valid round estimates divided
by the square root of the number of valid rounds. A point needs at least two
valid rounds for a bar. Analyze and reload use the same pooled sums to draw
the curves and select the gain. Those sums do not retain the round spread, so
these plots have no error bars.

The selection rule was checked on simulated sweeps with distinct peaks, not
on nearly flat peaks. If the curve is flat, inspect the neighboring gains and
repeat the measurement before accepting the candidate. Writeback changes only
the gain of the point's captured readout module, and only after confirmation.
See [`zcu_lab/v2/operator-workflow.md`](../operator-workflow.md) for the common
Run, Analyze, Save and writeback workflow.
