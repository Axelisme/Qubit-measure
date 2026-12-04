---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - 2026-12-03-recipe-writeback-review.md
basis:
  repo:
    work: 907fdc82179c3d3271bfac111a59d03cd47aa139
---

# Recipe 審查圖與正式存檔

## 結論

寫回題附當次分析的 PNG 和 MCP 暫存路徑。暫存圖保留到 MCP 服務關閉。Recipe 在收尾用既有 Save 保存正式產物並回傳收據。決策見 [ADR-0075](../adr/0075-agent-interface-layers.md#recipe-寫回審查圖)。

## 問題

原本寫回題用正式 Save 取得 PNG 路徑。保存單位是整個分析 artifact，會同時輸出分析 JSON 和圖。Recipe 收尾 Save All 時再寫一遍。同一 Run 重做分析時也可能覆寫之前審查題引用的路徑。

## 考慮過的選項

- 收尾只保存還沒存妥或已有變更的 artifact。這需要判斷各分析來源及保存狀態，部分失敗時也要定義再次寫入的範圍。
- 分開保存審查預覽與正式產物。預覽指向當次決策依據，正式 Save 仍處理當時 Run 的產物與逐檔結果。

使用者說「這樣有點複雜了，我傾向給agent看的圖與之後實際存的圖分開儲存」，並確認 MCP 服務關閉前保留暫存圖。沿用先前裁定的首次交付附圖、路徑及遇到圖錯誤就報錯，見 [寫回題的分析證據與選擇](2026-12-03-recipe-writeback-review.md)。
