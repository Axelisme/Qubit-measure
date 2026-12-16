---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding
  - ../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫
  - 2026-11-23-mist-trace-propagated-sem.md
  - 2026-11-23-errorbars-tier1-saved-stats.md
  - ../../lib/zcu_tools/analysis/README.md#逐點-shot-sem
basis:
  repo_commit: bcf894607f02a0a500b490a7740db1769fe13979
  external_sources: none
---

# IQ 六矩共用原始矩捨入界

## 結論

2026-11-23，designer 代裁讓共變異矩陣和線性 SEM 共用一個依實收 shot 數的原始六矩捨入界，使用者同日追認。共用的是原始矩允收門檻，不是任意方向都要同時可估。MIST 和 readout power 的取數、保存與零距離規則當時不改。現行兩者不等價：[MIST 取最大方向](../../zcu_lab/v2/mist/power_dep/single_trace/guide.md#read-the-figures)，[Power 的 R1 距離為零時不估 SEM](../../lib/zcu_tools/analysis/readout_metrics.py)。

## 為什麼只共用原始矩的門檻

原始平方和與均值平方項接近時，相減會顯露累加誤差。MIST 的合成例是 70 發 `I=.3, Q=0`，Power 原本用 12,200 發 `I=1/3, Q=0` 驗略棒。兩例真樣本散布都為零，舊固定容差卻不能解釋負殘差。只放寬 MIST 能保留 Power 的略棒結果，卻讓同類六矩有兩個標準。

採用按原始矩尺度乘 `8·clip(Nu, 4u, √u)` 的界，`N` 是實收發數，`u=eps64/2`。界內負中心量可歸零，小的正估計保留。這是有上限的串行累加工程界，不能補回已丟失的散布，也不是任意 N 的誤差保證。

矩陣仍修復至正半定；線性入口保留直接投影和逐點權重，也保留 overflow retry。改投影同一個修復後的 float64 矩陣，可能在開根前溢位或先下溢丟掉仍可表示的 SEM，改尺度表示與驗證極值不在此次範圍。若取數端改存可合併的中心矩，可以避開消去，卻要另定 producer、存檔和 reader 的契約，也無法補回舊資料的低位。

## 不可估時保留什麼

兩個實驗保留有限中心、記錄點與數值原因，只省依賴壞共變異的棒。MIST 不換參考；若壞點在參考集，依賴它的其他棒也可能省略。這不等於所有正半定邊界的投影都可估。

## 依據

候選 `bcf894607` 的合成離線 Live／Analyze 核對上述常數序列回零。Power 的棒是 `[1, 0, 3]`；中點換成超界資料後，中心和左右棒不變。MIST 核對壞非參考點、壞預設參考與固定參考。用同一候選的公開入口讀 `[70, 70, 70, 70, 70.0000000000065, 70]`，矩陣修復回零，直接沿 `(1, −1)` 投影不可估；這用來說明差異，不作回歸斷言。原始調查及離線驗收收據未入庫。

現行數值契約見 [analysis〈逐點 shot SEM〉](../../lib/zcu_tools/analysis/README.md#逐點-shot-sem)與[估計器的六欄順序和容差](../../lib/zcu_tools/analysis/shot_uncertainty.py)；六矩的取數歸屬見 [ADR-0093〈Shot sums 與 heralding〉](../adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)。
