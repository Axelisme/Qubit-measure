---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../adr/0075-agent-interface-layers.md
  - ../adr/0081-point-data-disk-sync.md
  - ../adr/0065-cfg-editing.md
  - ../adr/0068-remote-transport.md
  - 2026-12-05-module-metadata.md
  - 2026-11-20-logical-cfg-paths-and-overrides.md
basis:
  repo:
    inventory: de076f5488fbd0d446c425064f86665f5cdd44e3
    main: 27223e852f45194bdcb42fc93a5d1feb60861713
    integration: ef5175f9cae6262102c72f56f849ce4d3ad2a505
  external_sources: none
---

# Agent 只用檔案改持久文件，路徑參數改用陣列

## 結論

Agent 改 parameters、library、aliases 時，一律直接編輯檔案，再呼叫 `context.reload`。這次移除了 `context.set_parameter`、`context.aliases_set` 與 `context.ml_edit` 三個 RPC 方法。`context.ml_create_from_role` 由唯讀的 `context.ml_render_role(role_id)` 取代。後者回傳 `{kind, partition, default_name, content, errors}`，不寫 library。Agent 補齊 `errors` 列出的欄位後，把 `content` 寫進 `library.yaml`，再 reload。

`context.snapshot` 的 `path` 與 recipe overrides 的 `path` 改成陣列。字串段是欄位名或 key，字串裡的點不拆開；整數段是清單索引。下列三類維持點字串：值裡的表達式與 alias 連結、`tab.parameter_read` 的參數查詢，以及 lab-author 的 Python API。

GUI 草稿的讀寫介面不在這次範圍。草稿指 tab cfg、workflow plan 與 tunables，以及寫回項目。改成三個通用工具的計畫由另一個疊在本次之上的 task 處理，目前尚未實作。Library、point 參數與 aliases 的檔案格式沒有改。規則見 [ADR-0075〈Agent 編輯規則〉](../adr/0075-agent-interface-layers.md#agent-編輯規則)，操作步驟見 [Point 檔案讀寫](../../lib/zcu_tools/mcp/measure/README.md#point-檔案讀寫)與 [Library template RPC](../../lib/zcu_tools/mcp/measure/README.md#library-template-rpc)。

## 問題

`context.ml_edit` 與 `context.ml_create_from_role` 的路徑跟著 GUI 表單的包裝層。改 pulse 長度要寫 `['waveform','module','length']`，library 存的卻是 `waveform.length`。Agent 因此得懂表單的內部編碼。表單呈現一改，agent 介面也跟著改。表單沒畫出的內容，例如 module metadata，也無法定址。使用者在 [module metadata 討論](2026-12-05-module-metadata.md)中判定這是瑕疵，另案處理。

處理這個瑕疵時，使用者要求把同類機制放在一起看。2026-12-05，使用者：「我认为有一些设计的张力，我们应该把类似的机制都放在一起讲。……我觉得要做一下一致性的讨论，打磨一下。」

盤點以 main `de076f548` 為準。GUI remote 有 94 個方法：rpc 59 個、tool 20 個、internal 15 個。MCP 另有 28 個固定工具，以及約 48 個 recipe 工具。設定類的讀寫入口約 35 個。路徑有四種寫法：含包裝層的 canonical 陣列、logical 陣列、存檔形狀的點字串、整表。提交方式有三種：整檔或整批直接寫入、只改草稿、改草稿後 Apply。

持久文件有兩條寫入路。一條是 [ADR-0081](../adr/0081-point-data-disk-sync.md#agent-直接讀寫檔案) 定的改檔再 reload，另一條是三個 RPC。MCP 呼叫紀錄共 11 檔，涵蓋 2026-11-27 至 2026-12-05，合計 887 次呼叫。其中 `context.set_parameter` 2 次，`context.aliases_set` 0 次，`context.ml_edit` 0 次。`context.ml_list_roles` 1 次，`context.ml_create_from_role` 3 次，`context.snapshot` 82 次。紀錄混有 preview 與測試 session，只能當參考。改檔不經 MCP，不會出現在紀錄裡。盤點表與呼叫紀錄都未入庫。

路徑語法也不一致。Tab RPC、寫回、workflow 與所有回覆的 errors、values、diagnostics 用陣列。`context.snapshot`、recipe overrides 與 `context.set_parameter` 用點字串。點字串無法區分含點的 key 與巢狀欄位，例如 metadata 的 `fit.r2`；它也無法表示清單索引。回覆裡的陣列路徑因此不能直接貼回請求。

## 考慮過的選項與比較

**第一版：保留 RPC，統一路徑與操作。** 最初的提案保留各組 RPC。所有對象的路徑都改成不含包裝層：library 與寫回 module 用 Spec 路徑，草稿用 logical 路徑。操作統一成 `{path, value}`、`{path, select}`、`{path, command}`，沿用 [2026-11-20 recipe overrides](2026-11-20-logical-cfg-paths-and-overrides.md) 的格式。範圍先涵蓋 library、寫回與 workflow 三類入口，使用者答「其他没有意见，都采用建议。」之後範圍擴大到五張票，加上 tab 讀取與路徑語法。

**路徑語法。** 這題在第一版階段裁定，後來的方向調整沒有改它。
- A：路徑參數全部用陣列。
- B：統一成點字串，並全域規定名字不得含 `.`。

使用者先問：規定名字不得含點，能否統一成字串？陣列是否較適合 code mode？B 要限制 module metadata 的 key，所有回覆路徑也要改成字串。此後每個新的自由 mapping 都得遵守這條命名規定。A 以型別區分索引與 key，回覆已經是陣列，code mode 可以直接組合與切片，不用解析字串。選 A。

- 2026-12-05，使用者：「6A 7A」。其中 7A 是筆誤，使用者隨即更正：「對，我打錯，9A才對」。9A 是第一版的範圍題，選擇五張票都放在同一個 task，已被下方的範圍裁定取代。

**方向。** 使用者接著問能否精簡：「能不能精簡啊，就像我把library的修改改成讓agent直接去改檔案，或是像pi agent框架那樣只有四個工具，但覆蓋所有用途」。這個問題取代了第一版的方向，於是重新比較：
- A：持久文件只用檔案，草稿共用少數通用工具。
- B：草稿也寫成檔案，完全比照少數工具的做法。
- C：保留現有各組介面。

選 A。持久文件已有檔案入口與 reload 驗證，RPC 寫入在紀錄裡幾乎沒人用。草稿沒有對應的檔案。

**持久文件的 RPC 寫入。**
- A：移除三個寫入方法，`ml_create_from_role` 改成只產生內容、不寫入。
- B：移除三個寫入方法，`ml_create_from_role` 保留建立並寫入。
- C：全部保留。

選 A。Library 只剩檔案一條寫入路。

**範圍。** 有兩種切法：一是本 task 只做持久文件與路徑語法，草稿工具另開 task 疊在本 task 上；二是全部放在同一個 task。持久文件的改動小而獨立，草稿工具規模大，拆開後可以先落地前者。選前者。

- 2026-12-05，使用者對方向、RPC 寫入與範圍裁定：「10A 11A  9A 12A」。

**`tab.parameter_read` 的路徑。**
- A：維持點字串。
- B：改成陣列，`$alias` 放第一段，例如 `["$qubit", "freq"]`。

這兩個參數可以寫 `$qubit.freq`，解析方式和表達式裡的引用相同。若選 B，同一個引用在表達式裡寫點字串，在這裡寫陣列。選 A，把它歸到和表達式同一套的參數查詢語法。

- 2026-12-05，使用者：「採用建議。」

**Render 的回覆。**
- A：回 `{kind, default_name, content, errors}`。範本不完整時，`content` 只含已有值，`errors` 以存檔欄位的陣列路徑列出缺漏，例如 `{"path": ["tones"], "message": "Field required"}`。
- B：只回合法的 Spec，不完整就報錯。

選 A。選 B 的話，agent 用空白範本時拿不到任何內容，只能從錯誤訊息拼出整個條目。

寫使用範例時發現，回覆沒說條目該放哪個分組（`pulses`、`readout`、`reset`、`gates`、`waveforms`）。Agent 要從 `type` tag 自己推，推錯時 reload 回 `Wrong module family for partition`。追問的選項有兩個：回覆加 `partition` 欄位，或在文件列出 family 與分組的對應。選前者。

- 2026-12-05，使用者：「採用建議。」追問：「虽然我之后预计会想办法把分组的机制给去掉，因为我觉得很碍事。不过，为了不影响你这个 task，选 A 吧。」

## 被否決的選項與理由

- **保留 RPC、統一路徑與操作。** 持久文件仍有兩條寫入路，三個 RPC 也還要各自維護 value、select、command。
- **草稿也寫成檔案。** 這需要新的機制，包括檔案生命週期、revision，以及人與 agent 同時編輯時的衝突處理。紀錄中 agent 編輯草稿的次數很少。Recipe overrides 仍需要 ops 格式。
- **保留現有各組介面。** 兩條寫入路與三組草稿介面會繼續並存。
- **`ml_create_from_role` 保留寫入。** Library 會留下檔案以外的第二條寫入路。
- **點字串加命名規定。** 這會限制自由 mapping 的 key，回覆路徑也要全部改寫。
- **`tab.parameter_read` 改陣列。** 同一個引用會有兩種寫法。
- **Render 只回合法 Spec。** 空白範本會沒有可用的內容。
- **文件列出分組對應。** Agent 要多推一步，推錯時多跑一輪 reload。

## 留下的問題

- GUI 草稿的通用讀寫工具（`draft_read`、`draft_describe`、`draft_edit`）還沒寫 spec。`tab.get_cfg`、workflow 表單工具與寫回的 `{id, edits}` 仍用含包裝層的路徑。ADR-0075〈Agent 編輯規則〉的草稿部分等該 task 落地再補。
- Select 選項目前以 GUI 選項文字識別，例如 `"Inline: cosine"`，不是資料 tag。已登記另議。
- 使用者預計日後移除 library 的分組機制，屆時 `partition` 欄位也要跟著改。
- 落地前的審查發現一處缺口。範本不完整時，render 先驗 model，model 有錯就不再驗 choice，因此可能漏列無效的 arb asset。這段驗證和 GUI New 共用，這次沒有改。Reload 時仍會報出該錯誤及其路徑。

## 依據

- **遵循 [ADR-0081〈Agent 直接讀寫檔案〉](../adr/0081-point-data-disk-sync.md#agent-直接讀寫檔案)。** 2026-10-23，使用者：「我考慮將parameter/modules/alias的特化讀取工具從mcp tool中移除，寫入也可能？因為直接edit/read/write檔案好像對agent最友好？」當時保留了既有的 RPC 寫入，這次把它們移除。
- **使用者推翻 [module metadata 討論](2026-12-05-module-metadata.md)〈被否決的選項與理由〉中的一條。** 那篇否決了「agent 只能改檔再 reload 來改 metadata」，理由是能否編輯不應取決於 GUI 是否畫出欄位。現在 agent 改每個欄位都走檔案，metadata 和其他欄位用同一個入口，那條理由仍然成立。被推翻的是入口的選擇，從 `ml_edit` 換成檔案。為 `ml_edit` 加 metadata 路徑的程式隨 `ml_edit` 一起移除。那篇文末已加後記。
- **遵循 [ADR-0065〈Library 與 Inspect〉](../adr/0065-cfg-editing.md#library-與-inspect) 的兩個入口。** GUI 用生成表單，agent 用自己的入口，兩者改同一份 Spec。這次只換了 agent 的入口。
- **遵循 [ADR-0075〈不遷就 GUI 的操作方式〉](../adr/0075-agent-interface-layers.md#不遷就-gui-的操作方式)。** Agent 不再需要知道表單的包裝層與選項標籤。
- **遵循 [ADR-0075〈先做簡單設計，再按需加法〉](../adr/0075-agent-interface-layers.md#先做簡單設計再按需加法)。** `set_parameter`、`aliases_set`、`ml_edit` 在紀錄中合計只被呼叫 2 次，改檔已能涵蓋它們的用途。
- **區別 [2026-11-20 logical cfg 路徑與 recipe overrides](2026-11-20-logical-cfg-paths-and-overrides.md)。** 那篇的 value、select、command 操作與各 recipe 自行宣告 overrides 都保留。那篇 override 範例裡的點字串路徑 `"modules.cz"`，現在要寫成陣列。
- **遵循 [ADR-0068](../adr/0068-remote-transport.md) 中 tab RPC 的陣列路徑。** Snapshot 與 overrides 改成和它們相同的寫法。

原始盤點表、MCP 呼叫紀錄與討論對話未入庫。

## 後記

〈留下的問題〉第一項已由 [Agent 讀寫 GUI 草稿共用三個工具](2026-12-15-agent-draft-tools.md)處理。ADR-0075 的草稿部分寫在[〈Agent 草稿工具〉](../adr/0075-agent-interface-layers.md#agent-草稿工具)。
