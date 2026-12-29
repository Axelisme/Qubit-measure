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

Agent 讀寫 GUI 草稿改用三個工具：`draft_read`、`draft_describe`、`draft_edit`。草稿是 GUI 裡尚未提交的編輯內容，共有三種：measure tab 的 cfg 表單、workflow 的 plan 或 tunables 表單，以及寫回 pane 裡的單一項目。三種草稿的路徑都寫成陣列，而且都不含表單的包裝層；回覆的 `input` 也不含。

這次刪除了 tab 的 7 個讀寫方法、workflow 的 3 個表單 RPC，以及對應的 3 個 MCP 工具。Reset、Refresh、workflow Start、tunables Apply 與寫回 Accept 是動作，各自保留入口，帶的編輯改用同一套格式。

使用者 2026-12-29 裁定刪除 `draft_read` 的 diagnostics，以及文末尚未討論的三個含包裝層方法。現行回覆見 [Measure RPC〈草稿讀寫〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#草稿讀寫)。元素的名稱與原始索引只由 `draft_describe` 的 `elements` 提供。

規則見 [ADR-0075〈Agent 草稿工具〉](../adr/0075-agent-interface-layers.md#agent-草稿工具)與[〈Captured writeback acceptance〉](../adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。`tab.get_cfg` 例外的取消見 [ADR-0068〈Method 與一致性〉](../adr/0068-remote-transport.md#method-與一致性)。工具的參數與錯誤見 [Tab cfg 協定](../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定)。

## 問題

先說明三個名詞。

- **包裝層。** GUI 表單讓使用者選擇引用 library 條目，或直接填內容（inline）。表單為了記住這個選擇，在資料外多包一層。Inline 存成 `{"kind": "inline", "module": {...}}`，引用存成 `{"kind": "ref", "name": "R1.readout.mux"}`。Library 檔案沒有這一層：引用就是 key 字串，inline 就是內容本身。
- **Canonical 路徑與 logical 路徑。** 含包裝層的路徑是 canonical 路徑，例如 `["readout","module","freq"]`。去掉包裝層的是 logical 路徑，例如 `["readout","freq"]`。
- **Spec 路徑。** Library 保存的 module 資料叫 Spec。Spec 路徑是 Spec 裡的路徑，例如 `["waveform","length"]`。

2026-12-05 的 [Agent 編輯規則討論](2026-12-05-agent-edit-contract.md)決定 agent 改持久文件時只用檔案，草稿的讀寫介面另外處理。當時三種草稿各有一組介面：

- Tab 有 4 個讀取方法（`tab.get_cfg`、`tab.read_recipe_field`、`tab.read_elements`、`tab.check_recipe_ready`）與 3 個寫入方法（`tab.edit_recipe_fields`、`tab.select_recipe_option`、`tab.run_recipe_command`）。寫入用 logical 路徑，`tab.get_cfg` 卻回 canonical 路徑。
- Workflow 的 `workflow_form`、`workflow_describe_form`、`workflow_edit_form` 用 canonical 路徑，只能寫值，不能選選項或執行指令。`workflow_start` 與 `workflow_tunables` 帶的編輯也用 canonical 路徑。
- 寫回的 `{id, edits}` 用 canonical 路徑，只能寫值。

結果同一種欄位在不同入口要寫不同路徑。Tab 改 readout 頻率寫 `["readout","freq"]`，workflow plan 要寫 `["readout","module","freq"]`。寫回項目改 pulse 長度要寫 `["waveform","module","length"]`，library 存的卻是 `waveform.length`。回覆的 `input` 也照表單內部編碼回傳，例如 `"drive": {"kind": "inline", "module": {"freq": 4500.0}}`。路徑寫 `["drive","freq"]`，值卻在 `input` 的 `drive.module.freq`。Agent 要懂表單的包裝層，還要記三組方法。

## 考慮過的選項與比較

### 方向

這題在 2026-12-05 的 Agent 編輯規則討論中裁定，草稿的部分在這裡記錄。考慮過三種做法：

- 草稿共用少數通用工具。
- 草稿也寫成檔案，比照持久文件。
- 保留 tab、workflow、寫回各自的介面。

寫成檔案要新做檔案的生命週期、revision，以及人與 agent 同時編輯時的衝突處理。2026-11-27 至 12-05 的 MCP 呼叫紀錄共 887 次呼叫，其中寫入草稿的只有 15 次：`tab.edit_recipe_fields` 12 次、`tab.writeback_write` 3 次；選選項、執行指令與 workflow 表單寫入都是 0 次。紀錄混有 preview 與測試 session，只能當參考，但已足以說明不值得為草稿做這套機制。Recipe overrides，也就是 agent 啟動 recipe 時在預設值之外指定要改的欄位，也仍需要一套編輯格式。保留各自的介面，三組做同一件事的介面就繼續並存。

使用者 2026-12-05 裁定草稿共用少數通用工具。

### 路徑與編輯操作

使用者指出 Spec 路徑直覺、接近存檔格式，但擔心這種路徑用不到表單的 converter 與表達式。Converter 是表單切換選項時換算內容的程式，例如從引用切到 inline 時，決定沿用還是新建內容。考慮過三種做法：

- 路徑跟著草稿自己保存的資料走。Tab 與 workflow 保存表單輸入，用 logical 路徑；寫回的 module 項目保存 Spec，用 Spec 路徑。每筆編輯是寫值（value）、選選項（select）或執行指令（command）之一。分支選擇欄位只能用選選項或執行指令切換。
- 路徑同上，但分支選擇欄位也可以直接寫存檔形狀的值，例如寫 key 字串或 inline 內容。
- 只用 Spec 路徑，只能寫值，不提供選選項與執行指令。

分支選擇欄位指表單生成的引用／inline 選擇欄位，例如 pulse 的 `waveform`。

路徑的形式不影響這兩項功能。Converter 在切換選項時執行；分支選擇欄位只能用選選項或執行指令切換，所以每次切換都會經過 converter。表達式則存在欄位的值裡，寫成 `{"expr": text}`；草稿保留原文，等到 GUI 顯示預覽（preview）、執行實驗（Run）或提交草稿（Apply）時才求值。因此改用 Spec 形狀的路徑後，converter 與表達式都照常可用。

另外兩種做法各有問題。若分支選擇欄位可以直接寫值，選 library key 就有選選項與寫字串兩種寫法。若只能寫值，agent 無法執行 `to_inline`，也就是把引用的 library 內容複製成 inline 再修改。Tab 已經有選選項與執行指令，只能寫值會讓各草稿的操作分成兩套。

使用者 2026-12-05 裁定路徑跟著草稿保存的資料走，分支選擇欄位只能用選選項或執行指令切換。

2026-12-15 實作時，整合的 agent 代裁把分支選擇欄位限定為表單生成的 module 選擇欄位，包括引用／inline，以及可以清空的 module。這項限縮使用者未另外覆核。其他選擇沒有 library key，不會有兩種寫法的問題，所以可以整筆寫值。例如 sweep 可以寫成 Range（起點、終點）或 Center（中心、寬度），agent 直接寫整個 sweep 值即可。

另有一條相關限制，沿用表單既有的寫法，這次沒有改。表單把普通 mapping 與純量清單當成一整個欄位來寫，不逐項寫入。驗證錯誤可能指向裡面的某一項，例如 `["mapping","a.b",1]`，但寫入時要用整個欄位的路徑。

### 選選項時怎麼指定選項

選選項時，目前用 GUI 的選項文字或 library key 指定。選項文字像 `"Inline: const"`；只有一種 inline 時是 `"Inline"`。選項文字屬於 GUI 呈現，所以考慮過改用資料本身的 tag，例如 `{"inline": "const"}`。

選項文字由 module 種類固定生成，可以預測。改用 tag 要改 recipe guide、MCP README 與多個測試，目前也沒有因選項文字出錯的案例。

使用者 2026-12-05 裁定維持選項文字與 library key。改用 tag 另行登記待議。

### `tab.get_cfg` 的例外

2026-11-20 把含包裝層的 tab 方法改成 GUI 內部專用時，留下 `tab.get_cfg` 作公開方法，因為整表 diagnostics 只有 canonical 路徑的版本，見 [logical cfg 路徑與 recipe overrides](2026-11-20-logical-cfg-paths-and-overrides.md)。Diagnostics 是 tab 逐 tone 列出的診斷，包括每個 tone 初值的來源與是否已校準。這次考慮讓它比照 `tab.reset_cfg`，values、errors、diagnostics 都改用 logical 路徑。維持例外的話，agent 在同一張 tab 會看到兩套路徑。

使用者 2026-12-05 裁定取消例外。後來 `tab.get_cfg` 本身被刪除，由 tab 草稿的 `draft_read` 取代。

### 回覆的 `input` 形狀

考慮過三種做法：

- 去掉包裝層。引用寫成 library key 字串，inline 寫成內容本身，表達式保留 `{"expr": ...}`。
- 大批讀取不附 `input`，agent 要看原文時逐欄讀。
- 維持表單內部編碼，在文件寫明 `input` 的形狀。

去掉包裝層後，讀到的 tab input、library snapshot 與 YAML 是同一種形狀，路徑也能直接索引 `input`。不附 `input` 的話，agent 看不到整份表達式原文。維持原樣的話，形狀與路徑仍然對不上。

使用者 2026-12-05 裁定去掉包裝層。

### 三個工具

`draft_read` 回 `input`、普通葉值、錯誤與 diagnostics。`draft_describe` 回欄位的選項、指令、唯讀屬性與子欄位。`draft_edit` 依序套用編輯。它們取代上面列出的 tab 方法、workflow 表單工具，以及寫回 `{id, edits}` 的編輯格式。這是方向題「草稿共用少數通用工具」的具體內容，沒有另外裁定；替代方案就是方向題的另外兩種做法。

### 怎麼指定要讀寫哪份草稿

三個工具的第一個參數 `target` 指定草稿。考慮過三種寫法：

- 帶 `kind` 的物件，例如 `{"kind":"tab","tab_id":"t3"}`、`{"kind":"workflow","tab_id":"w1","form":"plan"}`、`{"kind":"writeback","tab_id":"t3","pane":"analysis","id":"ml-1"}`。
- 攤平成 `tab_id`、`form`、`pane`、`id` 四個參數，由填了哪些參數推斷草稿種類。
- 一個字串，例如 `"writeback/t3/analysis/ml-1"`。

攤平的寫法多填或少填一個參數，就會變成另一種草稿。字串要另外解析，而草稿內的路徑已經改成陣列，字串方向相反。

使用者 2026-12-15 裁定用帶 `kind` 的物件。

### 寫回的 `edits`

方向題寫「三個工具取代寫回 `{id, edits}` 的編輯格式」，這句有兩種讀法。涉及三處：`tab.writeback_write`、`tab.writeback_accept`，以及 recipe 寫回題的答案。

Recipe 寫回題是 recipe 分析完成後問 agent 的一題。題目列出可以寫回 library 或參數檔的候選，agent 在答案裡選要寫回哪些，也可以先改候選的值再寫回。

- 三處都保留 `edits`，格式改成 `draft_edit` 的編輯格式，路徑是 module 的 Spec 路徑。例如答案寫 `{"id":"ml-1","edits":[{"path":["waveform","length"],"value":5.0}]}`。
- 三處都移除 `edits`。Agent 先用 `draft_edit` 改寫回項目，再答 `{"id":"ml-1"}`。

保留 `edits` 時，agent 仍可在 recipe 寫回題的同一題答案裡選擇候選並覆寫，維持 [Recipe 寫回題的分析證據與選擇](2026-12-03-recipe-writeback-review.md)的結論。移除的話，module 欄位的覆寫移出答案，但參數值仍在答案裡覆寫，兩者的做法不對稱。

使用者 2026-12-15 裁定保留 `edits`，格式改成 `draft_edit` 的編輯格式。

### 沒有移植的能力

下列三項隨舊方法刪除，列在使用者 2026-12-15 核准的設計裡：

- `tab.edit_recipe_fields` 的 `require_valid`：設為 true 時，先把整批編輯後的表單轉成實驗執行用的 cfg 並驗證，不合法就整批不安裝。Repo 內沒有呼叫者。
- `tab.read_elements` 的 `fields`，即一次讀出每個元素的指定欄位。元素的名稱與原始索引改由 `draft_describe` 的 `elements` 與 tab diagnostics 提供。
- `workflow_form` 與 `workflow_describe_form` 帶編輯、但不提交的預覽：MCP 呼叫紀錄裡沒有呼叫。

### 落地前審查提出的一項修改

2026-12-15 落地前的程式碼審查提議讓寫回項目的 `draft_describe` 也回 Spec 驗證錯誤。整合這次修改的 agent 代裁不採用，使用者未另外覆核。理由是三種草稿的 `draft_describe` 只回表單層的局部錯誤；tab 的 `draft_describe` 也不含 cfg 轉換後才發現的錯誤。Spec 驗證錯誤由 `draft_read` 與 `draft_edit` 回報。

## 被否決的選項與理由

- **草稿也寫成檔案。** 要新做檔案生命週期、revision 與衝突處理；agent 編輯草稿的次數很少，recipe overrides 仍需要編輯格式。
- **保留各自的介面。** 三組做同一件事的介面並存，路徑寫法各不相同。
- **分支選擇欄位可直接寫值。** 選 library key 會有兩種寫法。
- **只用 Spec 路徑寫值。** Agent 無法執行 `to_inline`，各草稿的操作分成兩套。
- **選選項改用資料 tag。** 改動範圍大，目前沒有出錯案例。
- **維持 `tab.get_cfg` 例外。** 同一張 tab 有兩套路徑。
- **大批讀取不附 `input`。** 看不到整份表達式原文。
- **`input` 維持表單內部編碼。** 形狀與路徑對不上。
- **`target` 攤平成參數。** 多填或少填一個參數就變成另一種草稿。
- **`target` 用字串。** 要另外解析，和陣列路徑方向相反。
- **移除寫回的 `edits`。** Module 欄位的覆寫移出答案，和參數值的覆寫不對稱。

## 留下的問題

- 選選項時用 GUI 選項文字指定。改用資料 tag 已登記待議。
- 寫回項目的 module metadata 是 library 條目附帶、表單不顯示的資料，例如擬合品質 `fit.r2`。它不在表單欄位裡，草稿工具讀寫不到。
- 寫回的目的地參照仍是用點連接的字串，例如 `Q1.pulses.pi_amp` 或 `$qubit.freq`，包括 `tab.writeback_write` 的 `target`、preview 的 `target_name` 與收據的 `destination.path`。它們是 library key 或參數參照，可以含 `$alias`，不是草稿內的路徑，和 `tab.parameter_read` 用同一套寫法。
- 含包裝層的 `tab.describe_cfg`、`tab.edit_cfg`、`tab.run_cfg_command` 仍供 GUI 內部使用，要不要刪除還沒討論。

## 依據

- **承接 [Agent 編輯規則討論](2026-12-05-agent-edit-contract.md)。** 方向題裡草稿的部分，以及該篇第一版提案的編輯格式，也就是 `{path, value}`、`{path, select}`、`{path, command}` 三種。
- **延伸 [logical cfg 路徑與 recipe overrides](2026-11-20-logical-cfg-paths-and-overrides.md)。** 2026-11-19 的裁決「agent 只看 logical 路徑」延伸到 workflow 與寫回。使用者推翻該篇保留 `tab.get_cfg` 例外的取捨，該篇文末已加後記。
- **遵循 [Recipe 寫回題的分析證據與選擇](2026-12-03-recipe-writeback-review.md)。** 同一題可以選擇並覆寫。
- **遵循 [ADR-0075〈不遷就 GUI 的操作方式〉](../adr/0075-agent-interface-layers.md#不遷就-gui-的操作方式)。** Agent 不再需要知道表單的包裝層。

盤點表、MCP 呼叫紀錄與討論對話未入庫。
