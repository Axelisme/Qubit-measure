**讀者：** operator、lab-author、agent。查 CZ amplitude 新舊檔的差別，以及舊檔的倍率軸能不能直接用。

# CZ amplitude cfg 8.1：目標態與逐點換算的 gain

Tag 仍為 `two_qubit/cz_amplitude`。`sums` 的軸與計數不變。

- `docs/cfg` 新增 `values.target_state`，值為 `gg`、`ge`、`eg` 或 `ee`，依序是 Qubit1、Qubit2 在 drive 前的狀態。欄位沒有改名或移除，所以只升 minor。
- `Common gain scale` 軸仍是表單要求的倍率。8.1 起每點的 gain 各自取整，實際播放的倍率和軸最多差一個產生器單位。

## 舊檔怎麼讀

8.0 檔不必轉換。缺少 `target_state` 時還原為 `ee`，因為舊版固定準備 ee。

8.0 的 reader 會忽略 `target_state`，把 8.1 檔一律當成 ee，讀終端 P(g,g)。目標不是 ee 的檔案要用當時的 8.1 reader 分析。現行版本見[終端讀出類別的格式變更](2026-12-27-target-state-rb-readout-classes.md)。

8.0 由硬體線性掃描 gain，每步的 gain 捨去小數，誤差隨點數累積。軸沒有反映這件事，所以一圈的倍率會偏高，提議寫回的 gain 也一樣。Gate gain 越小偏得越多。產生器滿刻度為 32766、倍率 0 到 1.5、101 點時：

| Gate gain | 軸上 1.005 時實際播放的倍率 |
| --- | --- |
| 0.0241 | 0.933 |
| 0.141 | 1.001 |
| 0.212 | 1.003 |

使用舊檔的倍率前，先用檔案裡的 cfg 重算，或重新量測。從 0 開始的掃描，第 i 點（從 0 起算）的實際倍率是 `i × trunc(步距 × gain × 32766) ÷ (gain × 32766)`。兩條線的 gain 不同時，要各算一次。
