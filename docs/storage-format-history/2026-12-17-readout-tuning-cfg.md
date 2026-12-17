# 四個讀出調參實驗移除 cfg 欄位

**讀者：** operator、lab-author、agent。查舊檔的載入、Analyze、寫回與離線遷移限制。

| 實驗 | Native tag | cfg 版本 | 移除欄位 |
| --- | --- | --- | --- |
| `chain/ro_optimize/power` | `readout_tune_power` | 3.1 → 4.0 | `readout_freq`、`readout_length` |
| `chain/ro_optimize/length` | `readout_tune_length` | 3.0 → 4.0 | `readout_gain`、`readout_freq` |
| `chain/ro_optimize/freq` | `readout_tune_freq` | 3.0 → 4.0 | `readout_gain`、`readout_length` |
| `twotone/ro_optimize/power` | `twotone/ro_optimize/power_qnd` | 1.0 → 2.0 | `wait` |

讀出鏈單軸調參只覆蓋掃描軸，其他條件跟著所選的 Readout 模組。成對讀出的 R1 到中間 π 脈衝不再另外加等待，沿用讀出模組的 post-delay。

Native tag、掃描軸與 `sums` 不變。Measure 可以 Load 舊檔並重做 Analyze。不還原舊 cfg，不以現有表單補值，因此不提出讀出模組寫回。成對讀出的 Analyze 仍可用人工選點寫回 `$qubit.ext.best_ro_gain`，因為這項提案不需要 cfg。

[離線 Storage migration](../../migrations/storage_migration/README.md#native-歷史證據) 要求歷史 cfg 與目標 cfg 的 major 相同，因此拒絕將 `twotone/ro_optimize/power_qnd` 的 cfg 1.0 舊檔轉為 Native。工具保全原始 Labber 檔並將該項列為 pending；這不影響 Measure 讀取既有的 Native 檔。Fluxonium 與 transmon 的 mapping revision 分別升到 `1.36`、`1.37`。不續跑舊版 mapping 的 manifest。
