# Heralded 條件相位與 Local Z 保存讀出類別

**讀者：** operator、lab-author、framework-dev、agent。辨認 Native 分類欄位和舊檔的讀取限制。

| Tag | `cfg_schema_version` |
| --- | --- |
| `two_qubit/conditional_phase_heralded` | 7.0 → 7.1 |
| `two_qubit/local_z_heralded` | 4.0 → 4.1 |

兩顆 qubit 現在各自接受 linear、circle 或 centroid3。`sums` 仍保留掃描座標與 X mask。四個分類軸和 `docs/run_values/values/readout_classes` 沿用 [Heralded 條件頻譜與 RB 的格式](2026-12-27-heralded-spectra-rb-readout-classes.md)。各軸存兩欄或三欄，名稱、單位和順序不變。

每個 mask 先校正 herald 和終端讀出，再按 X 後的起始狀態合併。即使 saved cfg 不相容，仍可從 `stats` 校正。兩個入口的完整 Analyze 仍需要 saved cfg。

缺少 `readout_classes` 的舊檔拒絕 Load，不猜測類別、不改原檔。需要查閱時用 `7cc09a59d` 離線讀取。
