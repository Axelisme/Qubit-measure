# MIST gain–frequency map

**Readers:** operator, agent. Read the population maps from a two-axis MIST sweep.

Find regions where single-shot populations change with the MIST tone's gain and RF frequency.

## Sequence and key settings

Optional **Reset** → optional **Initial preparation pulse** → **MIST tone** at the selected gain and frequency → **Readout**.

- Before Run, use Pulse **Readout** (not Mux) with a circle and positive radius under **Advanced**. Run requires Other, which neither linear nor centroid3 can report. Obtain a missing radius from [GE Post-Analysis](../../ge/guide.md).
- **MIST drive RF frequency** starts at resonator frequency ± 1.5 × stored resonator linewidth. **MIST drive gain** starts at 0–1. Cover the line and the expected onset without sacrificing resolution along either axis.
- **Relax delay** starts at 5 × ordinary T1 (150 µs if absent; blank if invalid). Adding reset does not shorten it automatically.

## Read the figures

Other includes shots outside both decision circles or tied; it does not identify a leaked level.

Compare g/e/Other at the same gain and RF frequency by reading each panel’s colorbar. Each scale spans its own panel’s values. Gray cells have no data. Live shows classified fractions. Analyze corrects them only with the confusion matrix saved with this result. Without a usable matrix, the maps show classified fractions. A singular matrix or a nonfinite solve at a valid point logs one warning. An elevated Other region is a loss-of-classification signal, not a level assignment. The maps carry no per-point shot SEM bars.

## Next step

Extend the corresponding axis if the region runs to a scan edge. No calibration is written. Load cannot convert older files without class counts; acquire again.

For general operations, see [`zcu_lab/v2/operator-workflow.md`](../../../operator-workflow.md).
