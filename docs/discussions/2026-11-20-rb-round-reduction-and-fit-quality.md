---
date: 2026-11-20
status: active
superseded_by: null
related:
  - ../adr/0093-acquisition-reduction-and-masks.md
  - 2026-11-19-single-qubit-rb-irb-merge.md
  - 2026-11-20-rb-depth-program.md
basis:
  repo:
    before_round_reduction: 282e98191d81b677386362c4b174c86cd7d89f25
  external: []
---

# RB 取數歸約與衰減擬合品質

## 結論

2026-11-20，使用者同意三個 RB 實驗把 rounds 交給 acquire，不再保存 round 軸；兩個 two-qubit 實驗加總計數，單 qubit 實驗平均 IQ，Result 都以 (seed, arm, depth) 開頭。這是一般實驗的建議，不禁止有逐 trace 平均需求的實驗把 round 留在最外層。[ADR-0093〈Round 在取數端歸約〉](../adr/0093-acquisition-reduction-and-masks.md#round-在取數端歸約)記錄適用範圍。

使用者也同意兩個 two-qubit 分析以衰減長度的相對誤差回報擬合品質，移除最深點存活率警告，不新增最深點的殘餘存活率欄位。

## 為什麼不留 round 軸

舊版主機每 round 呼叫一次 acquire。分析先丟掉不完整的 seed／round 配對，再對每個 seed 平均。兩個 two-qubit 保存計數的 `sums` 都以 (depth, seed, arm, round) 開頭，改為 (seed, arm, depth)；普通 RB 尾端仍是兩顆 qubit 的分類，heralded 尾端仍是 herald 兩顆再 terminal 兩顆，各為 g／e／other。單 qubit 的舊 IQ 結果以 round 開頭。使用者指出 reducer 已能歸約 rounds，不必留一軸再讓分析重做。移到取數之後才合併，仍會重複呼叫 acquire、手動整理完成輪次，沒有消除這些成本。

這次不改[板上 RB 的脈衝與 Clifford 序列](2026-11-20-rb-depth-program.md#recovery-放在哪裡)。取數端每個 seed、arm 只呼叫一次；Stop 保留已完成 rounds 的總和或平均，不讓實驗自己推斷哪些 rounds 跑完。Two-qubit 以各格實際計數總和作分母，依完整 seed 等權擬合。當時 heralded 分析只擬合 gg 與 ee 兩個 herald 組，各格按接受的 shot 數計 binomial 誤差。

## 貼合度不等於衰減長度估得準

Plain two-qubit RB 原在最深點的 reference gg 存活率大於 0.2 時建議加深掃描。但相同的尾端存活率可能來自不同初態、讀出、offset 或衰減長度。R² 和殘差則只說明模型貼不貼觀測點。即使很貼，短掃描仍難分辨 offset 與衰減長度。

| 最大 depth | R² | 衰減長度相對誤差 |
| ---: | ---: | ---: |
| 30 | 0.993 | 0.30 |
| 50 | 0.997 | 0.14 |
| 80 | 0.998 | 0.08 |
| 200 | 0.999 | 0.035 |

合成比較用 p = 0.98、振幅 0.7、offset 0.25。在 0 到各最大 depth 間等距取 11 點後取整數；每組擬合 300 次，每次加標準差 0.01 的獨立高斯雜訊，亂數種子是 1。表中是 R² 和衰減長度相對誤差的中位數。最大 depth 30 擬得 p 平均 0.9752、標準差 0.0035；depth 200 則是 0.9799、0.0007。四種掃描的 R² 都高於 0.99，最短掃描的衰減長度相對誤差仍是最深掃描的約 8.6 倍。比較腳本未入庫。

因此 `fit_quality.relative_parameter_errors` 回報衰減長度的標準誤除以長度；標準誤取自[共用 RB 擬合](../../lib/zcu_tools/analysis/fitting/rb.py)的 covariance。同一 arm 的 heralded 兩組共用衰減長度，所以相對誤差也相同。

## 相容與未量測的影響

新版 Load 因軸數而拒絕帶 round 軸的舊檔，不做轉換、不改原檔，沿用[單 qubit RB／IRB 合併的舊檔取捨](2026-11-19-single-qubit-rb-irb-merge.md)。這次沒有變更 cfg 欄位或型別，cfg schema 版本不變；結果軸由載入端檢查。

單 qubit 改為每個 seed 先跑 reference，再跑可選的 interleaved；舊版交替臂順序以平衡漂移。當時沒量兩種順序的漂移差異，本文沒有記固定臂順序的另外取捨。變更前的 program、Result 和分析見 frontmatter 的基準 commit。
