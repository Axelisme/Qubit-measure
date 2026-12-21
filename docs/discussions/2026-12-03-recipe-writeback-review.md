---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../../lib/zcu_tools/mcp/measure/README.md
basis:
  repo:
    main: f38c8a925aace46b2958692ad152279c3f3d362c
---

# Recipe 寫回題的分析證據與選擇

## 結論

2026-12-03，使用者選擇在需要 agent 判斷的寫回題中一起提供候選、當次 adapter 分析結果和圖路徑，同一題首次送達時附 PNG。答案用 `selections` 逐筆採用或覆寫，未選者略過；回答本身不寫入，recipe 另交 GUI owner 提交。審查圖為什麼不再從正式 Save 取、暫存到何時，見[審查圖與正式存檔](2026-12-04-recipe-review-figures.md)。

## 為什麼問題要帶證據

Single fluxonium 模擬校準時，寫回題只列候選，agent 要另外查完整 status 才能核對條件、誤差與診斷。在基準 `f38c8a925` 的單輪 Ramsey 模擬 Run `20261203T082001Z-7a20be`，設定為 0 A，掃描 0–140 µs、141 點、每點 550 shots、1 round，正向相位斜率 0.065 fringes/step。末點實際在 139.974 µs，擬合 T₂* 約 155 µs。短窗是為核對頻率；若要採用衰減估計，還要補量。T₁ 初掃的圖也顯示尾端仍在衰減，影響該次數值是否採用。本文未收這兩次的原始圖、最終選擇或補量條件。

使用者確認由 adapter 決定分析的欄位、格式與單位，首版不另做一套。曾考慮只給圖名或路徑，最後選首次附圖也給路徑，讓 agent 能先看曲線再採用數字。分析與圖跟當時的 Run、stage、operation 一起固定。實驗若不需 agent 決定，recipe 就不問；存圖失敗直接報錯。

## 逐筆選擇與提交

使用者要同一題能採用第一筆、改值採用第二筆、略過第三筆；參數值和 module Form 欄位都可覆寫。使用者傾向不相容舊邏輯，以減少維護負擔，因此沒保留完整 `items` 的舊答法。提交沿用既有 GUI owner；等答時草稿可繼續編輯，當下草稿如何驗證與寫入，見 [ADR-0075〈Captured writeback acceptance〉](../adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。

之後的[草稿工具裁定〈寫回的 edits〉](2026-12-15-agent-draft-tools.md#寫回的-edits)只換 module 編輯格式，保留在同一題選擇兼覆寫。取圖與存圖的責任見 [ADR-0075〈Recipe 寫回審查圖〉](../adr/0075-agent-interface-layers.md#recipe-寫回審查圖)；首次交付的證據欄位與單筆答案格式見[寫回題與審查圖](../../lib/zcu_tools/mcp/measure/execution.md#寫回題與審查圖)，提交見[寫回決定](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#寫回決定)。
