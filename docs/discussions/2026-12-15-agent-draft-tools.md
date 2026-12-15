---
date: 2026-12-15
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../adr/0068-remote-transport.md
  - 2026-12-05-agent-edit-contract.md
  - 2026-11-20-logical-cfg-paths-and-overrides.md
  - 2026-12-03-recipe-writeback-review.md
basis:
  repo:
    main: 33e24380085ed6a82be9c02f605e91a60815a38b
    integration: 1aab0cf1d324f914c61d8c6870256284441c3c83
  external_sources: none
---

# Agent 讀寫 GUI 草稿共用三個工具

## 結論

Agent 讀寫 GUI 草稿改用 `draft_read`、`draft_describe`、`draft_edit` 三個工具。草稿指 measure tab 的 cfg、workflow 的 plan 或 tunables，以及寫回 pane 的單一項目。路徑不含表單生成的包裝層，回覆的 `input` 也不含。這次刪除了 tab 的 7 個讀寫方法、workflow 的 3 個表單 RPC，以及對應的 3 個 MCP 工具。Reset、Refresh、workflow Start、tunables Apply 與寫回 Accept 保留各自的入口，帶的編輯改用同一套 ops。

規則見 [ADR-0075〈Agent 草稿工具〉](../adr/0075-agent-interface-layers.md#agent-草稿工具)與[〈Captured writeback acceptance〉](../adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。`tab.get_cfg` 例外的取消見 [ADR-0068〈Method 與一致性〉](../adr/0068-remote-transport.md#method-與一致性)。工具的參數與錯誤見 [Tab cfg 協定](../../lib/zcu_tools/mcp/measure/README.md#tab-cfg-協定)。

## 問題

[Agent 編輯規則討論](2026-12-05-agent-edit-contract.md)決定持久文件只用檔案，並把草稿工具拆成另一個 task。當時草稿有三組做同一件事的介面：

- Tab 有 4 個讀取方法（`tab.get_cfg`、`tab.read_recipe_field`、`tab.read_elements`、`tab.check_recipe_ready`）與 3 個寫入方法（`tab.edit_recipe_fields`、`tab.select_recipe_option`、`tab.run_recipe_command`）。寫入用 logical 路徑，`tab.get_cfg` 卻回含包裝層的 canonical 路徑。
- Workflow 的 `workflow_form`、`workflow_describe_form`、`workflow_edit_form` 用 canonical 路徑，只能寫值，不能 select 或執行 command。`workflow_start` 與 `workflow_tunables` 的 batch 也用 canonical 路徑。
- 寫回的 `{id, edits}` 用 canonical 路徑，只能寫值。

同一種欄位在不同入口要寫不同路徑。Tab 改 readout 頻率寫 `["readout","freq"]`，workflow plan 要寫 `["readout","module","freq"]`。寫回項目改 pulse 長度要寫 `["waveform","module","length"]`，library 存的卻是 `waveform.length`。回覆的 `input` 照表單內部編碼原樣回傳，例如 `"drive": {"kind": "inline", "module": {"freq": 4500.0}}`。路徑寫 `["drive","freq"]`，值卻在 `input` 的 `drive.module.freq`。

## 考慮過的選項與比較

**方向（2026-12-05）。**
- A：草稿共用少數通用工具。
- B：草稿也寫成檔案，比照持久文件。
- C：保留各組介面。

選 A。B 要新做檔案生命週期、revision，以及人與 agent 同時編輯的衝突處理。MCP 呼叫紀錄裡 agent 編輯草稿的次數很少，recipe overrides 也仍需要 ops 格式。C 留下三組介面。使用者在 [Agent 編輯規則討論](2026-12-05-agent-edit-contract.md)的方向題一併裁定：「10A 11A  9A 12A」。

**路徑與操作（2026-12-05）。** 使用者指出 Spec 路徑直覺、接近存檔格式，但看起來無法套用 converter 或表達式。
- A：路徑是草稿自己保存的資料的路徑，不含包裝層。Tab 與 workflow 用 logical 路徑，寫回 module 項目用 Spec 路徑。編輯是 value、select 或 command，分支選擇欄位只能用 select 或 command 切換。
- B：分支選擇欄位也可以直接寫存檔形狀的值，例如 key 字串或 inline Spec。
- C：只用 Spec 路徑加 value，不提供 select 與 command。

選 A。值可以寫 `{"expr": text}`，草稿保留原文，到 preview、Run 或 Apply 才求值，所以 Spec 形狀的路徑仍能用表達式。B 讓選 library key 有兩種寫法。C 讓 agent 用不到 `to_inline`，各草稿的操作也分成兩套。使用者：「其他没有意见，都采用建议。」

實作時把「分支選擇欄位」限定為 Form 生成的 module 選擇欄位，即 ref／inline 與可清空的 module。Sweep 的 Range／Center 與一般 tagged model 照 core 的寫入語意，可以整筆寫值。普通 mapping 或純量清單內部的驗證位置不能單獨寫，請求要用整個欄位的路徑。

**Select 的識別（2026-12-05）。**
- A：維持 GUI 選項文字與 library key，例如 `"Inline: const"`，只有一種 inline 時是 `"Inline"`。
- B：改用資料 tag，例如 `{"inline": "const"}`。

選 A。選項文字由 kind 固定生成，可以預測。B 要改 recipe guide、MCP README 與多個測試，目前沒有具體失敗。B 另登記待議。使用者的答覆同上。

**`tab.get_cfg` 的例外（2026-12-05）。** 2026-11-20 收窄 canonical 方法時，`tab.get_cfg` 留作公開方法，因為整表 diagnostics 只有 canonical 版本，見 [logical cfg 路徑與 recipe overrides](2026-11-20-logical-cfg-paths-and-overrides.md)。
- A：比照 `tab.reset_cfg`，values、errors、diagnostics 都改用 logical 路徑，取消例外。
- B：維持例外。

選 A。B 讓 agent 在同一張 tab 看到兩套路徑。後來 `tab.get_cfg` 本身由 tab 目標的 `draft_read` 取代。使用者：「7采用建議，8A」。

**回覆的 `input` 形狀（2026-12-05）。**
- A：去掉包裝層。引用寫成 library key 字串，inline 寫成內容本身，表達式保留 `{"expr": ...}`。
- B：大批讀取不附 `input`，逐欄讀原文。
- C：維持原樣，在文件寫明 `input` 是表單內部編碼。

選 A。讀到的 tab input、library snapshot 與 YAML 因此是同一種形狀，路徑可以直接索引 `input`。B 看不到整份表達式原文。C 讓形狀與路徑繼續不一致。使用者的答覆同上一題。

**三個工具（2026-12-05）。** `draft_read` 回 input、values、errors 與 diagnostics。`draft_describe` 回選項、指令、唯讀屬性與子欄位。`draft_edit` 依序套用 ops。三個工具取代上面列出的 tab 方法、workflow 表單工具，以及寫回 `{id, edits}` 的編輯格式。這是方向題 A 的具體內容，沒有另外裁定。

**`target` 的形狀（2026-12-15）。**
- A：帶 `kind` 的物件，例如 `{"kind":"writeback","tab_id":"t3","pane":"analysis","id":"ml-1"}`。
- B：攤平成 `tab_id`、`form`、`pane`、`id` 參數，由參數組合推斷草稿種類。
- C：字串定位，例如 `"writeback/t3/analysis/ml-1"`。

選 A。B 多填或少填一個參數就變成另一種草稿。C 要解析字串，和陣列路徑的方向相反。

**寫回的 `edits`（2026-12-15）。** 「三個工具取代寫回 `{id, edits}` 的編輯格式」有兩種讀法。涉及 `tab.writeback_write`、`tab.writeback_accept` 與 recipe 寫回題的答案。
- A：三處都保留 `edits`，格式改成 ops，路徑是 module Spec 路徑。
- B：三處都移除 `edits`，agent 先用 `draft_edit` 改寫回項目，再答 `{"id":"ml-1"}`。

選 A。同一題仍可選擇並覆寫，維持 [Recipe 寫回題的分析證據與選擇](2026-12-03-recipe-writeback-review.md)的結論。B 把 module 欄位的覆寫移出答案，參數值與 module 欄位的覆寫方式也變得不對稱。使用者對 `target` 與 `edits` 兩題：「1a 2a」。

**沒有移植的能力。** 下列三項隨舊方法刪除，元素身分改由 `draft_describe` 的 `elements` 與 tab diagnostics 的 name／index 提供：
- `tab.edit_recipe_fields` 的 `require_valid`：repo 內沒有呼叫者。
- `tab.read_elements` 的 `fields` 逐元素聚合。
- `workflow_form` 與 `workflow_describe_form` 帶 batch 的不提交預覽：MCP 呼叫紀錄裡 0 次。

**落地前審查的一項取捨。** 審查提議讓寫回項目的 `draft_describe` 也回 Spec 驗證錯誤。沒有採用。三種草稿的 `draft_describe` 局部錯誤都是 Form preview 錯誤，tab 的 describe 也不含 lowered cfg 錯誤。Spec 驗證錯誤由 `draft_read` 與 `draft_edit` 回報。

## 被否決的選項與理由

- **草稿也寫成檔案。** 要新做檔案生命週期、revision 與衝突處理；agent 編輯草稿的次數很少，recipe overrides 仍需要 ops。
- **保留各組介面。** 三組做同一件事的介面並存，路徑寫法各不相同。
- **分支選擇欄位可直接寫值。** 選 library key 會有兩種寫法。
- **只用 Spec 路徑加 value。** Agent 用不到 `to_inline`，操作分成兩套。
- **Select 改用資料 tag。** 改動面廣，目前沒有具體失敗。
- **維持 `tab.get_cfg` 例外。** 同一張 tab 有兩套路徑。
- **大批讀取不附 `input`。** 看不到整份表達式原文。
- **`input` 維持表單編碼。** 形狀與路徑不一致。
- **`target` 攤平成參數。** 參數組合錯一個就換成另一種草稿。
- **`target` 用字串定位。** 要解析字串。
- **移除寫回的 `edits`。** 覆寫移出答案，參數與 module 的覆寫方式不對稱。

## 留下的問題

- Select 以 GUI 選項文字識別。改用資料 tag 已登記待議。
- 寫回項目的 module metadata 不在 Form 欄位內，草稿工具定址不到。
- 寫回的目的地參照（`tab.writeback_write` 的 `target`、preview 的 `target_name`、receipt 的 `destination.path`）是 library key 或參數參照，可含 `$alias`。它們不是草稿內的路徑，維持點字串，和 `tab.parameter_read` 同一套寫法。
- 內部 canonical 方法 `tab.describe_cfg`、`tab.edit_cfg`、`tab.run_cfg_command` 仍供 GUI 使用，存廢未議。

## 依據

- **承接 [Agent 編輯規則討論](2026-12-05-agent-edit-contract.md)。** 方向題 A 的草稿部分，以及該篇第一版提案中的 value、select、command 格式。
- **延伸 [logical cfg 路徑與 recipe overrides](2026-11-20-logical-cfg-paths-and-overrides.md)。** 2026-11-19 的裁決「agent 只看 logical 路徑」延伸到 workflow 與寫回。使用者推翻該篇保留 `tab.get_cfg` 例外的取捨，該篇文末已加後記。
- **遵循 [Recipe 寫回題的分析證據與選擇](2026-12-03-recipe-writeback-review.md)。** 同一題可以選擇並覆寫。
- **遵循 [ADR-0075〈不遷就 GUI 的操作方式〉](../adr/0075-agent-interface-layers.md#不遷就-gui-的操作方式)。** Agent 不再需要知道表單的包裝層。

盤點表、MCP 呼叫紀錄與討論對話未入庫。
