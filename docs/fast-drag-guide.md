# Design a starting CZ waveform with FAST-DRAG

**Readers:** operator. Design, register, and save a waveform in Measure GUI, then use it for CZ calibration.

## Design and calibrate

1. In Measure GUI, open **More ▾ → FAST-DRAG designer…**. Enter the duration in **時長 (ns)**, the CZ carrier in **載頻 (MHz)**, and the harmonic count in **諧波數 N**. If you only have relative offsets, set the carrier to 0 and enter signed offsets in **頻率 (MHz)**.
2. In the **避開頻率** table, enter each transition's **頻率 (MHz)**, **半寬 (MHz)**, **權重**, and **光子數**: frequency, half-width, weight, and photon count. Click **設計** and inspect I, Q, and both spectra. The envelope spectrum marks the one-photon windows. The squared-envelope spectrum marks the two-photon windows. Both overlay a cosine of the same duration for comparison.
3. Open a writable entry and click **註冊波形**. Confirm or change the default name and note the asset name in the status bar. The asset stores a formula that you can open in Arb Waveforms and rendered samples at 10000 points per µs. The designer adds `_2`, `_3`, and so on for duplicate names instead of overwriting them.
4. On the pulse you want to calibrate, manually switch the waveform to arb and select the asset you just registered. The designer does not read or change the pulse. Follow the [CZ calibration sequence](../zcu_lab/v2/two_qubit/guide.md#calibration-sequence-from-single-shot-ge-to-rb) to recalibrate. The design supplies a draft β. The dedicated β sweep intended to run before CZ calibration is not implemented; see the [FAST-DRAG β design decision](../lib/zcu_tools/analysis/README.md#β-草稿的決策).
5. If the calibrated carrier is more than 0.1 MHz away from the design carrier, repeat the design with the new carrier.

## Avoidance table and N

- Only the relative weights matter. You can set them using relative dip depths from [Conditional spectroscopy](../zcu_lab/v2/two_qubit/conditional_spectroscopy/guide.md).
- If you do not know the photon count for a frequency, add two rows at the same frequency with photon counts of 1 and 2.
- Include strong one-photon lines even if they are far from the carrier. If you list only lines near the carrier, the design can push energy into regions outside the list. If you see a warning, first check that you included all strong one-photon lines.
- Increasing N can lower the score without improving performance on the hardware. If N is greater than 3 and the calibrated carrier oscillates instead of converging, repeat the design with N = 3.

## Save and load designs

**存設計檔…** saves the current fields to a JSON file in `result/<entry>/analysis/fast_drag_designs/`. The default filename follows the same rule as the default waveform name. The designer adds a numeric suffix for duplicate names instead of overwriting them. The design file also keeps the carrier frequency, avoidance windows, I weights, and β so the designer can restore them.

**載入設計檔…** lets you choose a file from the current entry and restores the duration, carrier at the time of design, N, avoidance table, weights, and β. Loading only changes the form. It does not write a design file or register a waveform. You can still load, design, and plot in read-only mode. Without an open entry, you can design and plot, but you cannot register waveforms or read or write design files.
