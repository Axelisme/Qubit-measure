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

2026-12-05，使用者選擇讓 agent 只以檔案修改 parameters、library 與 aliases，再以 `context.reload` 驗證載入。三個直接編輯持久文件的 RPC 退場；recipe 的寫回接受流程不在這次移除範圍。由角色建立 library 條目的方法改成唯讀 render。另將 `context.snapshot` 和 recipe overrides 的路徑改用陣列，不改檔案格式。當時只交付這兩件事，GUI 草稿另案，接在這次改動之上，後來改用[三個共用草稿工具](2026-12-15-agent-draft-tools.md)；canonical、logical 與 Spec 路徑的並列範例見該篇[〈問題〉](2026-12-15-agent-draft-tools.md#問題)。

規則見 [ADR-0075〈Agent 編輯規則〉](../adr/0075-agent-interface-layers.md#agent-編輯規則)；使用方式見 [Point 與全域檔案的 holder、revision 及 reload 流程](../../lib/zcu_tools/mcp/measure/operations.md#point-檔案讀寫)和 [Library template RPC](../../lib/zcu_tools/mcp/measure/operations.md#library-template-rpc)。

## 為什麼刪掉持久文件的 RPC 寫入

Library 當時有兩條寫入路：走檔案再 reload，或走專用 RPC。`context.ml_edit` 和 `context.ml_create_from_role` 依 GUI 表單編碼定址。例如改 pulse 長度要寫 `["waveform","module","length"]`，library 檔卻存成 `waveform.length`；表單沒畫出的 module metadata 也不能定址。使用者在 [module metadata〈留下的問題〉](2026-12-05-module-metadata.md#留下的問題)認為這是瑕疵並先另案處理。處理時，使用者要求把同類介面一起檢查。

以盤點時的 main `de076f548` 比對（不同於 frontmatter 的 `main`），GUI remote 有 94 個方法：59 個 rpc、20 個 tool、15 個 internal。MCP 另有 28 個固定工具和約 48 個 recipe 工具，設定讀寫入口約 35 個。路徑有 canonical 陣列、logical 陣列、存檔形狀的點字串、整表四種；寫入有直接提交整檔或整批、改草稿、改草稿再 Apply 三種。

2026-11-27 至 12-05 的 11 份 MCP 紀錄共 887 次呼叫。`context.set_parameter` 2 次，`context.aliases_set`、`context.ml_edit` 都是 0 次；`context.ml_list_roles` 1 次、`context.ml_create_from_role` 3 次、`context.snapshot` 82 次。這是混有 preview 和測試 session 的實測總和，改檔不會進這些紀錄；盤點表、原始呼叫與對話未入庫。

第一版提案保留各組 RPC，只統一 `{path, value}`、`{path, select}`、`{path, command}`。Library 與寫回 module 用不帶包裝層的 Spec 路徑，草稿用 logical 路徑。使用者起初同意整理 library、寫回與 workflow，後來也納入 tab 讀取和路徑語法，原想五項同批。接著使用者改問能否減少工具。保留 RPC 即使統一路徑，也要維護另一條持久寫入路；草稿也寫成檔案則要新增壽命、revision 和人與 agent 的衝突處理。草稿寫入很少，recipe overrides 仍需要編輯格式；維持三組草稿介面也沒解決重複。使用者選持久文件只走檔案、草稿共用少量通用工具；持久文件與路徑小而獨立，先交付；較大的草稿工具另批接手。

這使 `context.set_parameter`、`context.aliases_set`、`context.ml_edit` 得以移除。沒有讓 `ml_create_from_role` 繼續寫入，否則 library 仍有第二個入口。這延續 [ADR-0081〈Agent 直接讀寫檔案〉](../adr/0081-point-data-disk-sync.md#agent-直接讀寫檔案)的 2026-10-23 方向；連結說明現行檔案與 reload 契約，並不列那次仍保留的 RPC 寫入方法。也保留 [ADR-0089〈Library 與 Inspect〉](../adr/0089-inspect-document-commit.md#library-與-inspect)的分工：GUI 用生成表單，agent 走自己的入口，兩者改同一份 Spec。

當天推翻了早先對「只用檔案改 metadata」的否決，見 [module metadata 討論的後記](2026-12-05-module-metadata.md#後記)：原理由仍成立，能否編輯不該取決於 GUI 有沒有畫出欄位；現在所有欄位一律走檔案，因此為 `ml_edit` 加的 metadata 路徑程式也隨它移除。這也沿用 [ADR-0075〈不遷就 GUI 的操作方式〉](../adr/0075-agent-interface-layers.md#不遷就-gui-的操作方式)與[〈先做簡單設計再按需加法〉](../adr/0075-agent-interface-layers.md#先做簡單設計再按需加法)的取捨。

## 為什麼路徑改陣列

當時 tab RPC、寫回、workflow 及回覆的 errors、values、diagnostics 已用陣列，`context.snapshot`、overrides、`context.set_parameter` 卻收點字串。點字串拆不出 `fit.r2` 是包含點的 key 還是兩層路徑，也不能定址清單索引。若規定所有名字不得含點，每個新的自由 mapping 都要實施限制，回覆也得改，不如讓 code mode 直接組合、切片並重用回覆路徑。

使用者先定欄位路徑參數改陣列，持久文件方向改變後仍保留。字串段是欄位或 key，不拆點；整數段是清單索引。`context.reload` 的檔案路徑不是此次所說的欄位路徑。[11-20 為啟動輸入定下的 overrides 操作與作者分工](2026-11-20-logical-cfg-paths-and-overrides.md#當時選定的-tab-與-override-契約)不變，範例的 `"modules.cz"` 改為 `["modules","cz"]`。現行 tab 的 logical 路徑見 [ADR-0068〈Method 與一致性〉](../adr/0068-remote-transport.md#method-與一致性)，snapshot 可貼回的路徑段見 [Measure MCP〈Context snapshot〉](../../lib/zcu_tools/mcp/measure/operations.md#context-snapshot)。草稿回覆另有[只用來標錯、不能逐項寫入的 mapping 和純量清單子路徑](2026-12-15-agent-draft-tools.md#路徑與編輯操作)。

值中的表達式與 alias 連結、`tab.parameter_read` 和 lab-author 的 Python API 仍用點字串。使用者沒有選將參數查詢改為 `["$qubit","freq"]`，因 `$qubit.freq` 已和表達式引用共用解析方式，改了會讓同一參照有兩種寫法。

## Render 怎麼回範本

`context.ml_render_role(role_id)` 取代建立並寫入的入口。使用者選讓不完整範本也回已有內容，而不是只允許合法 Spec。若只有錯誤，agent 得從錯誤訊息重建空白範本。當時定錯誤用存檔形狀的陣列路徑，不用 GUI 表單路徑。例如缺欄位時以 `path: ["tones"]` 定位 `Field required`。回覆欄位、補值後寫入 library 與 reload 的做法見 [Library template RPC](../../lib/zcu_tools/mcp/measure/operations.md#library-template-rpc)。

`partition` 是後加的。只在文件列 family 對應的話，agent 要從 type tag 推出應放 `pulses`、`readout`、`reset`、`gates` 或 `waveforms`；推錯到 reload 才報 `Wrong module family for partition`。使用者同意先回欄位，也表示日後預計移除分組。落地前審查發現，範本不完整時先驗 model；model 有錯就不再驗 choice，可能漏列無效的 arb asset。該驗證與 GUI New 共用，當時不改；reload 仍會報錯與路徑。

## 當時另案與後續

當時還未為 `draft_read`、`draft_describe`、`draft_edit` 寫規格；使用者已在 12-05 裁定取消 `tab.get_cfg` 例外；當次未更換該方法。它和 workflow plan／tunables 表單及寫回 `{id, edits}` 的包裝層問題留待草稿案交付。該案的交付與覆核邊界見[12-15 討論](2026-12-15-agent-draft-tools.md)。Select 仍以 GUI 選項文字（如 `"Inline: cosine"`）指定，改以資料 tag 已另登記。移除 library 分組時如何調整 `partition` 未定。
