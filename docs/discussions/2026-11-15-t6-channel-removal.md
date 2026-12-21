---
date: 2026-11-15
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-11-14-t6-direct-strategy.md
  - docs/discussions/2026-11-13-family-dominance-within-tolerance.md
basis:
  - "repo main@a836e1353b786217eb22190c0db6c2a3c7c06ca9"
  - "使用者 2026-11-15 覆核，選項 2B"
---

# t6 只保留 direct

## 結論

2026-11-15，使用者裁定移除 `t6` 的可重用 channel 與價格分支，只保留 direct。移除整個 `t6` 不在選項內。Direct 仍是平頂段最後一道候選，容差與候選順序不變。`floquet_period` 和 two-tone Floquet 的 channel 不在這次刪除範圍。[Evolution README〈t6 只保留 direct〉](../../lib/zcu_tools/simulate/evolution/README.md#t6-只保留-direct)保存現行適用域和數值契約；何時可刪較慢候選、何時應先修精度，見 [ADR-0096〈Family 去留：合格只比耗時〉](../adr/0096-simulation-validation.md#family-去留合格只比耗時)與 [ADR-0078〈演化改動的准入〉](../adr/0078-evolution-module-boundary.md#演化改動的准入)。

<a id="問題"></a>

## 問題在重用，不在精度

[前一輪 direct 策略](2026-11-14-t6-direct-strategy.md)依同一 acquire 內相同輸入 key 的重用量，選逐列積分的 direct 或建置後重用的 channel。本次調查的 repo 基準是 `a836e1353`。當時 channel 對 direct 的最大 density 差為 `1.6e-5`；在 21 能階模型，估算同一 key 要累積超過約 `1.5e4` 個載波週期，channel 才開始划算。20、50、100 ns 對照中，direct 每列便宜 4 至 21 倍。四個代表性場景與 benchmark 都沒選 channel。

相位包含 `2πf·start`，不同開始時間難以重用同相位結果。N-long 的 343 列有 196 種相位，類 CPMG 的 1,616 個 π pulse 有 1,565 種。調查涵蓋的 N-long、類 CPMG 與 RB，單次 acquire 最長是 25.6 µs，未達重用門檻。原始工作檔未入庫；本文沒有記四個代表性場景的完整輸入、每次量測的 commit 或重複次數，不能把這些比較當成落地後重測。

## 為什麼不補價格

保留 channel 並補每列 apply 價格，可保留對高重用輸入的加速機會，但代表性工作負載依舊沒選到。移除後省去未使用的建置、插值與比價，也會犧牲高重用情形，例如同一 key 重用兩萬個載波週期的合成輸入，改走 direct 後每列較慢。若日後出現高重用工作負載，須重新評估或從 git 恢復 channel；這類輸入仍須驗完整 density 誤差不超過 `2e-3`。[t6 kernel contract](../../tests/simulate/evolution/kernels/test_t6.py)驗高重用輸入仍逐列積分且誤差合格，不是速度對照，[精度矩陣](../../tests/simulation.md#evolution-精度矩陣)說明各 family 的最終誤差怎麼驗。

「快速算法先修好」處理的是誤差問題；channel 已夠準，卻沒有服務當時的瓶頸。這次循[合格後只比耗時的取捨](2026-11-13-family-dominance-within-tolerance.md)，也沿用使用者先前同意的先例，刪除代表性負載未採用且增加維護量的做法，不是憑局部誤差或一次耗時刪除其他 family。
