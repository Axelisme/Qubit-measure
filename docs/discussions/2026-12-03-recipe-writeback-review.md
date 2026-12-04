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

Recipe 需要 agent 判斷時，`ask_writeback` 將候選、當次 adapter 分析結果及圖路徑放在同一題。首次回覆附上 PNG。回答用 `selections` 逐筆採用候選或附覆寫，省略的候選略過。實際寫回由 recipe 交給 GUI owner。

## 問題

Single fluxonium 模擬校準中，寫回題只提供候選。Agent 要另外查完整 status 才能核對分析條件、誤差和診斷。單輪 Ramsey 模擬 Run `20261203T082001Z-7a20be` 以 `f38c8a925` 為基準，在 0 A 設定掃描 0–140 µs，141 點，每點 550 shots，1 round，正向相位斜率 0.065 fringes/step。最後一點實際採樣在 139.974 µs，擬合 T₂* 約 155 µs。這次短窗用於核對頻率，採用衰減估計前需要補量。T₁ 初掃的圖也顯示尾端尚在衰減，影響是否採用該次數值。

## 考慮過的選項

- 每筆回傳 ID，以及是否需要覆寫。使用者提出「第一個寫回，第二個覆寫成某個值寫回，第三個不要寫回」，確認參數值與 module Form 欄位可以在同一題選擇。對保留完整 `items` 答法回覆「不要，我傾向一律不兼容舊邏輯來減少維護難度。」
- 由 adapter 決定分析結果的內容與格式。使用者問「這應該是gui adpater決定內容與格式吧？」並同意第一版直接使用 adapter 現有輸出。
- 一開始考慮只帶圖名或保存路徑。使用者指出「是否要總是傳圖，因為數值會騙人，圖不會」，確認每道題首次附圖並給路徑。

## 邊界

是否提問仍由 recipe 決定。使用者說「這個實驗本來就不用agent決定什麼，那就連ask都不用，如果需要那就要問」，並就存圖失敗確認「簡單就好，比如就讓他報錯」。分析與圖按 Run、分析階段和 operation 綁定，框架沿用 adapter 的量測欄位和單位。

既有 owner 每次提交核對當下草稿，確認候選編輯後依 pane 順序寫入。保留已確認的成功項目與原錯誤。寫回 helper 的呼叫契約見 [Measure MCP](../../lib/zcu_tools/mcp/measure/README.md#recipe-與-execution)。
