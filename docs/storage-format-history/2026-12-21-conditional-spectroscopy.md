**讀者：** operator、lab-author、agent。查兩個條件頻譜實驗的舊檔為什麼打不開，以及怎麼讀。

# 條件頻譜移除 DC 掃描與 contrast 開關

兩個實驗只量固定工作點，不再控制 DC 來源。終端讀出前固定對兩顆 qubit 同時打 Xπ，不再有開關。Tag 都不變。

| 項目 | `two_qubit/conditional_spectroscopy` | `two_qubit/conditional_spectroscopy_heralded` |
| --- | --- | --- |
| `cfg_schema_version` | 9.0 → 10.0 | 5.0 → 6.0 |
| 移除的 cfg 欄位 | `dc_device`、`dc_unit`、`dc`、`contrast` | 同左 |
| 舊 `sums` 的軸，檔內順序 | `terminal_qubit2`、`terminal_qubit1`、`Probe frequency`、`Prepared Qubit2`、`Prepared Qubit1`、`DC source value (inactive if dc_device=null)` | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`Probe frequency`、`Prepared Qubit2`、`Prepared Qubit1`、`DC source value (inactive if dc_device=null)` |
| 新 `sums` 的軸，檔內順序 | 同上，少了 DC 軸 | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`X mask (0=II, 1=IX, 2=XI, 3=XX)`、`Probe frequency` |

`sums` 仍是未正規化、未修正讀出的分類計數。讀出修正只在顯示和 Analyze 時計算，用的是 cfg 裡存的 3×3 矩陣。

Heralded 版的脈衝順序也變了。舊檔先準備再讀 herald，herald 的結果就是 probe 前的狀態。新檔先讀 herald 再打 X mask，probe 前的狀態是兩者逐顆 XOR。兩種計數不能用同一種分組方式分析。

## 舊檔怎麼讀

現行 Load 因軸數不同拒絕舊檔，錯誤含 `/vars/sums: wrong number of axes`。不轉檔，也不改原檔。用 `6f32e1ece` 離線讀取。

[離線 Storage migration](../../migrations/storage_migration/README.md#native-歷史證據) 的 fluxonium 與 transmon mapping revision 分別升到 `1.42`、`1.43`。不續跑舊版 mapping 的 manifest。
