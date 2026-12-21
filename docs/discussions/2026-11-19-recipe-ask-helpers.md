---
date: 2026-11-19
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../adr/0068-remote-transport.md
basis:
  repo:
    main: e4f3eab8ff05a61b72b3133aa7120473cb5205ab
---

# Recipe 的寫回 helper 與 ask 原語

## 結論

2026-11-19，使用者確認 recipe 與 agent 協作只需 `ask` 和正常結束。這次修的是寫回 helper。現行實作中，[`singleshot_ge`（單 qubit）](../../zcu_lab/recipes/singleshot_ge.py)和 [`mux_singleshot_ge`（mux）](../../zcu_lab/recipes/mux_singleshot_ge.py) 在 Primary、Post 分析後各問一次。這次的取捨不改 `ask` 的可提問次數、順序、問題或答案型別。規則由 [ADR-0095〈通用契約只有 ask 與正常結束〉](../adr/0095-workflow-recipe-cooperation.md#通用契約只有-ask-與正常結束)承載。

## 為什麼分兩題

當時一次 FTF 離線模擬用 MCP 跑 `zcu_lab/recipes/mux_singleshot_ge.py`。Recipe 先後做 Primary 和 Post 分析，到最後才呼叫一次 `tab.ask_writeback()`。當時兩筆都整筆替換同一個 mux readout module。Primary 只寫 g/e 中心；Post 寫同樣的中心，加上 radius 與 confusion matrix。兩筆都選時，`WritebackQuestion.validate_answer` 只按 name 判重，拋出 `ValueError("Duplicate writeback candidate")`；MCP `answer` 回整段 traceback。當時的 GE guide 和 `RecipeTab.accept_writeback` 倒允許一批先套 Primary 再套 Post。

Agent 曾建議留在一題，讓兩筆互斥、兩筆都選時回結構化錯誤，因 Post 已涵蓋 Primary，使用者只需選寫中心、寫完整結果或不寫。另一案也是留一題，但按 stage 和 name 區別兩筆、讓兩筆都能選。使用者否決同題提案，因應先結束 Primary 的判斷，再做 Post；不是同一時間在兩份結果中挑一份。

Agent 一度提議替 `ask_writeback` 加 `stages`，把它說成讓 recipe 能任意次、任意順序提問。使用者更正，所有問題本來就經同一個 `ask`，只是寫回 helper 不好用。當時選的修法是讓 helper 指定 stage，候選按 `(stage, name)` 判重，兩個 GE recipe 各在兩次分析後提問。判重屬於 helper，不是 `ask` 的限制。後來為何要[在每一題內逐筆採用、覆寫或略過](2026-12-03-recipe-writeback-review.md#逐筆選擇與提交)，見 12-03 的寫回討論；現行的[候選 ID](../../lib/zcu_tools/mcp/measure/execution.md#寫回題與審查圖)與[省略 stage 時的合問規則](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#寫回決定)見 MCP 契約。三案都依 [ADR-0068 的錯誤分類](../adr/0068-remote-transport.md#事件與錯誤)將驗證失敗改成結構化錯誤；三案都保留原題。本文未記何時換掉 traceback。現行答錯、遲到或重答的回覆欄位見 [Measure MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。

## 當時未決與依據

沒有盤點其他 helper 是否有同一限制；診斷 run 要不要提供不問寫回的模式留待另案。原始對話和量測工作檔未入庫。基準版的 helper 和驗證在 `lib/zcu_tools/mcp/measure/recipe_api.py`，提案由同目錄 `recipe_runtime.py` 的 `writeback_proposal` 產生，當日指南的依據是同一基準中 `zcu_lab/v2/mux/singleshot_ge/guide.md` 的 Writeback 段。現在兩階段各改哪些欄位，另見[現行 mux GE 指南](../../zcu_lab/recipes/mux-guide.md#mux_singleshot_ge)。
