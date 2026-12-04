---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - 2026-12-04-recipe-review-figures.md
basis:
  repo:
    work: 907fdc82179c3d3271bfac111a59d03cd47aa139
---

# Recipe 固定 Run 的收尾與保存收據

## 結論

取得 Run 後，以 `with tab.save_on_exit():` 包住分析、寫回及報告。收尾保存區塊進入時固定的 Run。每次 Save 把收到的 owner report 附到呼叫使用的同一個 Run 紀錄。決策見 [ADR-0075](../adr/0075-agent-interface-layers.md#recipe-寫回審查圖)。

## 問題

同一 tab 再啟動 Run 被拒時，GUI 仍保存上一次 Run，但 MCP 從 tab 的最新歷史列找收據歸屬，導致收據出現在被拒的 Run 下。原收尾也從當前例外環境判斷主因，作者處理過的錯誤可能影響後續獨立 Save 的診斷。

## 裁決

曾考慮由 Run handle 反查列表或維護索引。使用者對從 handle 取得 Run 紀錄的複雜度提出疑問，並接受讓 Run 紀錄本身保存 handle 與收據。收尾在進入區塊時取用該物件，GUI 以當初的 handle 驗證來源。作者仍能明確呼叫 `tab.save()`，取得一次同步保存的收據。只有傳出區塊的錯誤參與雙重失敗診斷。
