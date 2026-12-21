**讀者：** operator、lab-author、agent。查兩個 Conditional phase 實驗的新舊檔差別，以及舊檔怎麼讀。

# Conditional phase：一般版 cfg 9.1，Heralded 版改用 X mask

Tag 都不變。`sums` 仍是未正規化、未修正讀出的分類計數。讀出修正只在顯示和 Analyze 時計算，用的是 cfg 裡存的 3×3 矩陣。

## 一般版 `two_qubit/conditional_phase`

`cfg_schema_version` 9.0 → 9.1。`sums` 的軸與計數不變，cfg 欄位沒有改名或移除，只是接受更多值：

- `reset` 可以是 `reset/mux_herald`。這時每點保留的計數少於 Reps × Rounds，不代表沒有量完。
- 表單只存這次播放的兩顆脈衝：target 的 Xπ/2 和 spectator 的 Xπ。`x90_qubit1`、`x180_qubit1`、`x90_qubit2`、`x180_qubit2` 中另外兩個是 null。

9.0 檔不必轉換，可以用新版重新分析。新版取各條線一起最靠近 180° 的頻率，舊版在相鄰兩點間內插，所以同一份檔算出的頻率會略有不同。

9.0 的 reader 不接受上面兩種新值。遇到這種檔案，它保留計數，但不還原 cfg，因此不能分析。

## Heralded 版 `two_qubit/conditional_phase_heralded`

`cfg_schema_version` 6.0 → 7.0。

| 項目 | 6.0 | 7.0 |
| --- | --- | --- |
| 脈衝順序 | herald 後，spectator 打 I 或 Xπ | herald 後，兩顆 qubit 按 X mask 各打 I 或 Xπ |
| `sums` 的軸，檔內順序 | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`Common CZ frequency`、`CZ gate count`、`Projection X or Y`、`Spectator I or Xπ` | `terminal_qubit2`、`terminal_qubit1`、`herald_qubit2`、`herald_qubit1`、`X mask (0=II, 1=IX, 2=XI, 3=XX)`、`Common CZ frequency`、`CZ gate count`、`Projection X or Y` |
| 第一個 Xπ/2 前的狀態 | herald 結果，spectator 打 Xπ 時翻轉 | herald 結果與 mask 逐顆 XOR |

現行 Load 因軸不同拒絕 6.0 檔，錯誤含 `/vars/sums: axis`。不轉檔，也不改原檔。用 `2f51295d7` 離線讀取。
