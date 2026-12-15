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

2026-12-03，使用者選擇在需要 agent 判斷的寫回題中一起提供候選、當次 adapter 分析結果和圖路徑，首次回覆附 PNG。答案用 `selections` 逐筆採用或覆寫，未選者略過；回答本身不寫入，recipe 另交 GUI owner 提交。圖的保存位置後來另定，見[審查圖與正式存檔](2026-12-04-recipe-review-figures.md)。

## 為什麼問題要帶證據

Single fluxonium 模擬校準時，寫回題只列候選，agent 要另外查完整 status 才能核對條件、誤差與診斷。在基準 `f38c8a925` 的單輪 Ramsey 模擬 Run `20261203T082001Z-7a20be`，設定為 0 A，掃描 0–140 µs、141 點、每點 550 shots、1 round，正向相位斜率 0.065 fringes/step。末點實際在 139.974 µs，擬合 T₂* 約 155 µs。短窗是為核對頻率；若要採用衰減估計，還要補量。T₁ 初掃的圖也顯示尾端仍在衰減，影響該次數值是否採用。

使用者確認由 adapter 決定分析的欄位、格式與單位，首版不另做一套。曾考慮只給圖名或路徑，最後選首次附圖也給路徑，讓 agent 能先看曲線再採用數字。分析與圖跟當時的 Run、stage、operation 一起固定。實驗若不需 agent 決定，recipe 就不問；存圖失敗直接報錯。

## 逐筆選擇與提交

使用者要同一題能採用第一筆、改值採用第二筆、略過第三筆；參數值和 module Form 欄位都可覆寫。使用者傾向不相容舊邏輯，以減少維護負擔，因此沒保留完整 `items` 的舊答法。當時提交由 GUI owner 核對當下草稿，確認編輯後按 pane 順序寫入；保留已確認成功的項目和原錯誤。

之後的[草稿工具裁定](2026-12-15-agent-draft-tools.md)保留在答案裡選擇兼覆寫，改了 module `edits` 的格式。查寫回 helper 程式介面，見 [Measure MCP〈Recipe 與 execution〉](../../lib/zcu_tools/mcp/measure/README.md#recipe-與-execution)。
