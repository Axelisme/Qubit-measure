# Heralded conditional spectroscopy

**Readers:** operator, agent. Find candidate CZ frequencies by the two-qubit class measured before the probe.

Herald follows preparation, so gg, ge, eg and ee are measured classes rather than nominal preparations. The four preparations redistribute thermal population to aim for similar shot counts in the four classes. The actual fractions depend on preparation and readout.

## Sequence and key settings

Each shot runs **optional ordinary Reset → nominal I/Xπ preparation → mux herald → wait → two-line probe at a common frequency → optional double Xπ contrast → terminal mux readout**. Nominal preparation applies I or Xπ to each qubit simultaneously. Labels are in Qubit1, Qubit2 order.

In New Tab, select `heralded/conditional_spectroscopy`.

- Check [qubit positions and mux tone order](../../two_qubit/guide.md#bind-qubit-positions-and-readout-tones). Both qubits need calibrated Xπ pulses and GE Post circle classifiers under the same readout conditions. Herald and terminal reads share the full **Mux readout** and its `post_delay`. Start at `5/(2π·κ)` µs, with κ the smallest readout tone linewidth. See [how to calibrate the wait](../../two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries). Leave **Reset** blank to omit it. Use only ordinary reset. Do not add a herald reset.
- **Gate** takes the two probe pulses from `$coupler.module.cz`. Choose **Convert to inline** on Gate, then lower both gains for spectroscopy. If the slot or coupler binding is missing, the form builds an inline cosine template from the two qubits' wiring. Fill the common carrier and each pulse's gain, length and NQZ. The two pulses must share the envelope length and pre-delay. **Common probe RF frequency** sets both RF frequencies, overriding the frequencies saved in the Library. When **Double Xπ contrast** is on, the probe is followed by a flip on Qubit1 and then Qubit2. Terminal P(e) still reports the classified e fraction at readout.
- Leave **Coupler DC source** blank to leave the bias unchanged without a `coupler` alias. To sweep bias, fill the device, unit and sweep range. The scan changes only the selected source and does not restore it on completion or Stop.

## Read the figures

- **Terminal P(e)** shows both qubits' traces for each herald branch. At each bias and frequency, combine shots across the four nominal preparations in that branch, then divide the terminal e count by the total terminal g, e and other count. The per-point bars are shot SEM from the retained shots. They show sampling uncertainty only, not readout classification error or round-to-round drift. Fewer than two shots gives no bar.
- **Retained shots by herald** shows the retained count by branch at each frequency. Zero means the point was acquired but no shots landed in that herald class. A missing point means none of the four preparations was acquired. Before reading a peak or dip, compare the count at that point with its neighbors. If a feature appears only at points with low retained counts, collect more shots before deciding. Heralds classified as other on either tone are saved but excluded from the four traces.
- **Herald class fractions** shows one row per nominal preparation. The bars pool shots from sampled frequencies at that bias to show the fractions of the nine herald classes. `0%` means there were shots but none landed in that class. `No shots` means the preparation has no shots to calculate a fraction. Use the figure to see how nominal preparations map to measured classes. It does not measure state purity, gate fidelity or leakage.
- For multiple bias points, use each qubit's **Terminal P(e) map** to track peaks and dips across RF × DC. The four panels share the figure's color scale.

## Next step

Center a narrower scan on a peak or dip away from the sweep edge and keep baseline on both sides. A contrast sign reversal when switching **Double Xπ contrast** does not identify a new line. This entry does not fit peaks or write back.

After Save, use the same entry to Load. Analyze uses only the saved cfg and classified counts, not the current form. For common GUI actions, see [`zcu_lab/v2/operator-workflow.md`](../../operator-workflow.md).
