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

2026-12-04，使用者選將給 agent 的審查圖和正式產物分開保存。MCP 保留當次分析的審查 PNG 和暫存路徑直到服務關閉；正式產物仍於 recipe 收尾 Save。現行保存分工見 [ADR-0075〈Recipe 寫回審查圖〉](../adr/0075-agent-interface-layers.md#recipe-寫回審查圖)；首次回覆如何附 PNG、`question.evidence.figures` 如何列出路徑，見 [Measure MCP〈寫回題與審查圖〉](../../lib/zcu_tools/mcp/measure/execution.md#寫回題與審查圖)。正式 Save 的 `result_superseded` 拒絕條件見 [Recipe〈保存 Run〉](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#保存-run)。

## 為什麼分開保存

舊寫回題用正式 Save 取圖路徑。保存單位是整個分析 artifact，會連分析 JSON 一起寫；收尾 Save All 又寫一次。同一 Run 若重做分析，也可能覆蓋之前題目引用的圖。

曾考慮收尾只保存尚未存妥、或已變更的 artifact。這要辨識每份分析的來源與保存狀態，還要定義部分失敗後哪些檔案重寫。使用者選較直接的分工：預覽留住當次決策所看證據，正式 Save 照舊保存 Run 的產物，不改[前一天對證據交付的選擇](2026-12-03-recipe-writeback-review.md#為什麼問題要帶證據)。這次沒有說重分析後正式存下的圖一定與審查圖相同；固定的是[收尾固定的 Run 與收據歸屬](2026-12-04-recipe-run-save-scope.md)。
