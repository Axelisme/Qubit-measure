**讀者：** operator、lab-author、agent。查 Heralded Local Z 新舊檔的差別，以及舊檔怎麼讀。

# Heralded Local Z：herald 後加 X mask，cfg 4.0

Tag `two_qubit/local_z_heralded` 不變，`cfg_schema_version` 3.0 → 4.0。`sums` 仍是未正規化、未修正讀出的分類計數。讀出修正只在顯示和 Analyze 時計算，用的是 cfg 裡存的 3×3 矩陣。

| 項目 | 3.0 | 4.0 |
| --- | --- | --- |
| 脈衝順序 | herald 後直接打 target 的 Xπ/2 | herald 後，兩顆 qubit 按 X mask 各打 I 或 Xπ，再打 target 的 Xπ/2 |
| `sums` 的軸，檔內順序 | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`CZ gate count`、`Projection X or Y`、`Target Qubit1 or Qubit2` | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`X mask (0=II, 1=IX, 2=XI, 3=XX)`、`CZ gate count`、`Projection X or Y`、`Target Qubit1 or Qubit2` |
| 第一個 Xπ/2 前的狀態 | herald 結果 | herald 結果與 mask 逐顆 XOR |
| cfg 的脈衝 | `x90_qubit1`、`x90_qubit2` | 另有 `x180_qubit1`、`x180_qubit2` |

現行 Load 因軸數不同拒絕 3.0 檔，錯誤是 `/vars/sums: wrong number of axes`。不轉檔，也不改原檔。用 `a393686f6` 離線讀取。更早以 tag `heralded/local_z` 存的檔案見[改名紀錄](2026-12-21-heralded-local-z-tag.md)。

一般版 `two_qubit/local_z` 的存檔格式沒有變，仍是 cfg 8.0，舊檔可以重新分析。新版用重新推導的整圈數擬合，所以每個 CZ 轉動接近 180° 時，算出的修正值可能和舊版不同。
