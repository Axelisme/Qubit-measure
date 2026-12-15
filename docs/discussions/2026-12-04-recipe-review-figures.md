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

2026-12-04，使用者選將給 agent 的審查圖和正式產物分開保存。寫回題附當次分析的 PNG 和 MCP 暫存路徑，保留到 MCP 服務關閉。Recipe 於收尾走原有 Save，保存正式產物並回收據。現行邊界見 [ADR-0075〈Recipe 寫回審查圖〉](../adr/0075-agent-interface-layers.md)。

## 為什麼分開保存

舊寫回題用正式 Save 取圖路徑。保存單位是整個分析 artifact，會連分析 JSON 一起寫；收尾 Save All 又寫一次。同一 Run 若重做分析，也可能覆蓋之前題目引用的圖。

曾考慮收尾只保存尚未存妥、或已變更的 artifact。這要辨識每份分析的來源與保存狀態，還要定義部分失敗後哪些檔案重寫。使用者選較直接的分工：預覽留住當次決策所看證據，正式 Save 照舊保存 Run 的產物與逐檔結果。不改[前一天對首次附圖、路徑與存圖錯誤的選擇](2026-12-03-recipe-writeback-review.md)。
