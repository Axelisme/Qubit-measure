**讀者：** operator、lab-author、agent。查 Heralded two-qubit RB 新舊檔的差別，以及舊檔怎麼讀。

# Heralded two-qubit RB：herald 後加 X mask，cfg 7.0

Tag `two_qubit/rb_heralded` 不變，`cfg_schema_version` 6.0 → 7.0。`sums` 仍是未正規化、未修正讀出的分類計數。讀出修正只在顯示和 Analyze 時計算，用的是 cfg 裡存的 3×3 矩陣。

| 項目 | 6.0 | 7.0 |
| --- | --- | --- |
| 脈衝順序 | herald 後直接打隨機 Clifford | herald 後，兩顆 qubit 按 X mask 各打 I 或 Xπ，再打隨機 Clifford |
| `sums` 的軸，檔內順序 | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`Clifford depth`、`Arm`、`Seed` | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`X mask (0=II, 1=IX, 2=XI, 3=XX)`、`Clifford depth`、`Arm`、`Seed` |
| 第一個 Clifford 前的狀態 | herald 結果 | herald 結果與 mask 逐顆 XOR |
| `reps` 的意思 | 每個 depth 每輪的 shots | 每個 depth、每種 mask 每輪的 shots |

cfg 的欄位名稱不變。現行 Load 因軸數不同拒絕 6.0 檔，錯誤是 `/vars/sums: wrong number of axes`。不轉檔，也不改原檔。用 `844429536` 離線讀取。更早的格式見 [CZ gate module](2026-12-05-cz-gate-module.md)。

一般版 `two_qubit/rb` 的存檔格式沒有變，仍是 cfg 9.0，舊檔可以重新分析。
