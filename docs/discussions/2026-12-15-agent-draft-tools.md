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

使用者在 2026-12-05 選讓三種 GUI 草稿共用少數工具，2026-12-15 確認 `target` 的形狀和寫回時如何帶編輯。實作以 `draft_read`、`draft_describe`、`draft_edit` 接替 tab、workflow 與寫回草稿的各組入口。路徑與回覆的 `input` 都不含 GUI 表單的包裝層。Reset 和 Refresh 保留原動作；workflow Start、tunables Apply 和寫回 Accept 也不併入草稿工具，所附的編輯改用同一格式。

現行規則見 [ADR-0075〈Agent 草稿工具〉與〈Captured writeback acceptance〉](../adr/0075-agent-interface-layers.md)。公開方法邊界見 [ADR-0068〈Method 與一致性〉](../adr/0068-remote-transport.md)；參數與錯誤查 [Measure MCP〈Tab cfg 協定〉](../../lib/zcu_tools/mcp/measure/README.md#tab-cfg-協定)。

## 三份資料原本怎麼編輯

草稿是 GUI 裡尚未提交的編輯：measure tab 的 cfg、workflow 的 plan 或 tunables，以及寫回 pane 裡的單一項目。[12-05 另定的持久文件寫法](2026-12-05-agent-edit-contract.md)沒有把這三份資料寫成檔案。

GUI 表單用包裝層區分引用和 inline。例如引用存成 `{"kind":"ref","name":"R1.readout.mux"}`，inline 存成 `{"kind":"inline","module":{...}}`。Canonical 路徑會穿過包裝，例如 `["readout","module","freq"]`；logical 路徑略過它，寫成 `["readout","freq"]`。Library 保存的 module 資料叫 Spec，本身沒有包裝：引用就是 key 字串，inline 就是內容；Spec 路徑指裡面的欄位，例如 `["waveform","length"]`。

| 舊入口 | 當時的不一致 |
| --- | --- |
| Tab 的 `tab.get_cfg`、`tab.read_recipe_field`、`tab.read_elements`、`tab.check_recipe_ready`、`tab.edit_recipe_fields`、`tab.select_recipe_option`、`tab.run_recipe_command` | 寫入用 logical，`tab.get_cfg` 卻回 canonical。 |
| Workflow 的 `workflow_form`、`workflow_describe_form`、`workflow_edit_form` ，對應 `workflow.form`、`workflow.describe_form`、`workflow.edit_form` | 用 canonical，只能寫值，不能 select 或 command；`workflow_start`、`workflow_tunables` 附的編輯也用 canonical。 |
| 寫回的 `{id, edits}` | 用 canonical，只能寫值。 |

同是改 readout 頻率，tab 用 `["readout","freq"]`，workflow 多一段 `"module"`。改寫回 pulse 長度要寫 `["waveform","module","length"]`，存到 library 的路徑卻沒有 `"module"`。Tab 即使給出 `["drive","freq"]`，`input` 裡的值仍可能在 `drive.module.freq`，因回覆原樣帶了表單編碼。

## 2026-12-05 的取捨

**共用草稿工具，不為草稿建檔。** 獨立檔案要管理壽命、revision 和人與 agent 同時編輯的衝突，recipe 啟動的 overrides 仍要有編輯格式。2026-11-27 至 12-05 共 887 次 MCP 呼叫中，寫草稿的只有 `tab.edit_recipe_fields` 12 次、`tab.writeback_write` 3 次；選選項、執行指令、寫 workflow 表單各 0 次。該總和混有 preview 和測試 session，不是完整使用分布。使用者也沒選保留三套入口，因它們做同一件事卻用不同路徑。

**路徑照資料本身的形狀。** Tab 和 workflow 用 logical，寫回 module 用 Spec。每筆都是 `{path, value}`、`{path, select}` 或 `{path, command}` 之一。分支選擇不能直接寫值，否則選一個 library key 會同時有寫字串與 select 兩種做法。只給 Spec 路徑和寫值也沒選，否則 agent 不能用 `to_inline` 複製引用的內容再改，tab 等處又會分成兩套操作。

使用者認為 Spec 路徑較直覺、接近存檔格式，但擔心用不到表單轉換器和表達式。Converter 仍在切換選項時執行，例如從引用切成 inline，由它決定沿用或新建內容。切換只走 select 或 command，仍經轉換器。表達式以 `{"expr":text}` 原文存於欄位值，在 GUI 生成預覽（preview）、執行 Run 或提交 Apply 時才求值，不因改路徑而消失。這次取捨不是三種 target 的逐工具求值規格。

**選項保留顯示文字或 library key。** 例如 `"Inline: const"`，只有一種 inline 時是 `"Inline"`。文字由 module 種類固定生成，當時沒有出錯案例；改資料 tag，例如 `{"inline":"const"}`，要同步改 guide、MCP README 和多個測試。使用者照現狀，tag 另列待議。

**讓讀到的路徑能索引 input。** 使用者取消 [11-20 留下的 `tab.get_cfg` 例外](2026-11-20-logical-cfg-paths-and-overrides.md)。原本例外只因整表 diagnostics（逐 tone 的初值來源與校準狀態）只有 canonical 版本。先考慮比照 `tab.reset_cfg` 將 values、errors、diagnostics 都轉 logical，再由 `draft_read` 接替整個方法。使用者也選把 `input` 的引用改成 key 字串、inline 攤回內容，表達式保留原文。若不回 `input`，看不到整份表達式；若保留內部編碼，路徑仍對不上 input。

## 2026-12-15 的定案與刪除

三個工具是 12-05 所選方向的實作，不是另一次裁定：`draft_read` 回 input、普通葉值、錯誤和 diagnostics；`draft_describe` 回欄位選項、指令、唯讀屬性和子欄位；`draft_edit` 依序套用。Tab 的七個方法、workflow 的三個表單 RPC 及其三個 MCP 工具不保留。

使用者選用帶 `kind` 的 `target` 物件。當時的例子是 `{"kind":"tab","tab_id":"t3"}`、`{"kind":"workflow","tab_id":"w1","form":"plan"}`、`{"kind":"writeback","tab_id":"t3","pane":"analysis","id":"ml-1"}`。將 `tab_id`、`form`、`pane`、`id` 攤平會讓多填或漏填一欄就換對象；`"writeback/t3/analysis/ml-1"` 又要另做字串解析。

對 `tab.writeback_write`、`tab.writeback_accept` 和 recipe 寫回題，曾考慮先 `draft_edit` 再只帶 ID。使用者選保留帶 `edits` 的能力，改用同一編輯格式及 module Spec 路徑，例如 `{"id":"ml-1","edits":[{"path":["waveform","length"],"value":5.0}]}`。這承接 [前案允許一題同時挑選與覆寫](2026-12-03-recipe-writeback-review.md)；若移出 module 覆寫，參數值仍留在答案，兩者不對稱。

使用者核准的設計列出三項不移植的舊能力：

- `tab.edit_recipe_fields` 的 `require_valid`。原先可先把整批暫改的表單轉成實驗 cfg 並驗證，不合法就不安裝；repo 無呼叫者。
- `tab.read_elements` 的 `fields`。不再一批讀指定欄位；名稱和原始索引由 `draft_describe.elements` 和 tab diagnostics 供應。
- `workflow_form`、`workflow_describe_form` 原可帶編輯做不提交的預覽；呼叫紀錄沒有使用。

## 未經覆核的限縮與既有邊界

2026-12-15，整合 agent 代裁「分支選擇」只指表單生成的 module 選擇欄位，包括引用／inline 和可清空的 module。其他選擇沒 library key，不會有兩種寫法；例如 Range（起點、終點）或 Center（中心、寬度）可整筆當 sweep 值寫入。另一項代裁是不讓寫回的 `draft_describe` 加入 Spec 驗證錯誤；三種 describe 都只回表單局部錯誤，如 tab 也不帶轉成 cfg 後的錯誤。Spec 驗證錯誤由 read 和 edit 回。兩項都未另外經使用者覆核。

普通 mapping 和純量清單仍視為整個欄位。錯誤可指到 `["mapping","a.b",1]`，寫入則要用整欄位路徑。寫回 module 的 metadata（如 `fit.r2`）不在表單欄位裡，草稿工具讀寫不到。目的地參照仍用 `Q1.pulses.pi_amp` 或 `$qubit.freq` 之類點字串，包括 `tab.writeback_write.target`、preview 的 `target_name` 和收據的 `destination.path`；它們不是草稿內路徑，和 `tab.parameter_read` 用同一參照語法。GUI 內部仍用 canonical 的 `tab.describe_cfg`、`tab.edit_cfg`、`tab.run_cfg_command`，是否刪除未討論。

盤點、MCP 呼叫紀錄與對話未入庫。
