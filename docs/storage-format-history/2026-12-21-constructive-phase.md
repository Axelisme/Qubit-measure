**讀者：** operator、lab-author、agent。查 Constructive phase 新舊檔的差別，以及舊檔的長度軸能不能直接用。

# Constructive phase cfg 7.1：目標態與實際脈衝長度

Tag 仍為 `two_qubit/constructive_phase`。`sums` 的軸與計數不變。

- `docs/cfg` 新增 `values.target_state`，值為 `gg`、`ge`、`eg` 或 `ee`，依序是 Qubit1、Qubit2 在 drive 前的狀態。欄位沒有改名或移除，所以只升 minor。
- `Drive duration` 軸改存產生器實際播放的長度。7.0 存的是表單要求的長度。

## 舊檔怎麼讀

7.0 檔不必轉換。缺少 `target_state` 時還原為 `ee`，因為舊版固定準備 ee。

7.0 的 reader 會忽略 `target_state`，把 7.1 檔一律當成 ee，讀終端 P(g,g)。目標不是 ee 的檔案要用當時的 7.1 reader 分析。現行版本見[終端讀出類別的格式變更](2026-12-27-target-state-rb-readout-classes.md)。

定值與 flat-top 波形由硬體掃長度，步距向下取整到產生器時脈的整數倍。7.0 檔的長度軸沒有反映取整。例如產生器時脈為 599.04 MHz，要求 0.03 到 0.30 µs、101 點時，實際只播到 0.197 µs，檔案仍寫 0.30 µs。各相位的振盪速率因此同乘一個倍率，最快的相位不變。需要正確速率時，用檔案裡的 cfg 和該產生器的時脈重算步距。
