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

2026-12-04 的裁定是 recipe 取得 Run 後，以 `with tab.save_on_exit():` 包住分析、寫回與報告。保存來源在進入區塊時固定；每次 Save 把 GUI owner 的 report 附回此次呼叫所用的 Run 紀錄，不按 tab 最新歷史列猜。查保存來源、收據欄位與雙重失敗，見 [ADR-0075〈Recipe 寫回審查圖〉](../adr/0075-agent-interface-layers.md)。

## 為什麼由 Run 紀錄持有 handle

同一 tab 再 Run 但被拒時，GUI 仍保存前一個 Run，MCP 卻把收據記到被拒的新列。曾考慮以 handle 反查列表或維護索引；使用者質疑這樣取得紀錄的複雜度，接受由 Run 紀錄本身持有 handle 和收據。區塊捕捉該物件，GUI 用原 handle 核對保存來源。作者仍可明確呼叫 `tab.save()`，同步取得一次保存的收據。此裁定沒有另定區塊內又成功 Run 一次時，手動 Save 該用哪個 Run。

舊收尾從當前例外環境猜主因，可能把作者已處理的錯誤算到後續獨立 Save。當時定只有傳出區塊的錯誤才與 Save 的錯誤一起納入雙重失敗診斷。審查用圖不走這次正式 Save，見[同日的保存取捨](2026-12-04-recipe-review-figures.md)。
