---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/gui-contracts.md#capability-宣告與實作
  - ../adr/0092-experiment-figure-presentation.md#三種分析生命週期
  - 2026-11-22-shared-presentation-facts.md
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  external_sources: none
---

# Live-only 實驗的 figures-only Analyze

## 結論

2026-11-22 的改動讓 `onetone/power_dep`、`twotone/power_dep`、`twotone/zigzag` 和 `jpa/flux_onetone` 按 Analyze 從指定的 Run／Load 來源重畫具名圖。Load 不自動畫；有來源 cfg 才報 Reps × Rounds，沒有數值 Analysis 或寫回。沒有要求所有 adapter 都提供 Analyze。

## 為什麼從結果重畫

四種 Result 已保存必需的 IQ 和座標，原先 Load 卻無法重看當次的圖。維持 live-only 最少改動，但如果沒另存 PNG，就看不到例如功率掃描的共振響應。改存末格 PNG 也補不了舊檔，還要另闢圖和摘要的發布路徑；重做 Run 與 Analyze renderer 超出所需。

當時照 `jpa/check` 的 figures-only 發布，不造空的數值結果型別。首圖沿用末格同類的投影和座標，缺測留空。採集摘要用[共用的來源規則](2026-11-22-shared-presentation-facts.md)，不取目前表單，也不重播 Run 進度。JPA flux 仍用裝置原生 a.u.，不把操作欄位的 A／V 套到舊結果。

## 依據與限制

各 leaf 以公開 core stage 和實際註冊 adapter 核對圖、來源摘要及無寫回；另走至少一個 app 發布接縫。JPA 的離線合成資料只證明讀檔、重畫和接線，不是代表實驗的 pump-to-readout 行為或 R0 驗收，原始 probe 未入庫。查[四入口的現行能力](../../zcu_lab/v2/gui-contracts.md#capability-宣告與實作)、[ADR-0092 的明確 Analyze 來源](../adr/0092-experiment-figure-presentation.md#三種分析生命週期)及 [ADR-0092 的具名圖分工](../adr/0092-experiment-figure-presentation.md#圖形產物與呈現)。
