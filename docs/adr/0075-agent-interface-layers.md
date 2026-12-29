---
status: accepted
---

# 0075 — Agent 的操作層級與工具介面

Agent 要能判斷從哪一層開始、何時介入、去哪裡取得前一步的結果。傳輸見 [ADR-0068](0068-remote-transport.md#分層與連線)，控制權見 [ADR-0070](0070-control-identity.md#owner-與身份)。

## 決策

### 四層

**規則。** 按執行責任與 agent 可介入的粒度分層，並不按一次做幾個實驗分類。

| 層 | 執行責任與入口 | Agent 的控制粒度 |
| --- | --- | --- |
| L0 實驗環境與硬體 | SoC、driver、program 由 L1 owner 操作，使用者與 agent 均不直接控制 | 沒有直接入口 |
| L1 GUI／Notebook | 儀器、實驗、完整 cfg、單次分析與保存。Notebook 供使用者；agent 用 [Measure 固定工具與 RPC](../../lib/zcu_tools/mcp/measure/README.md#固定工具與-rpc) | Agent 決定何時在實驗步驟間介入 |
| L2 Recipe | [Recipe 工具](../../lib/zcu_tools/mcp/measure/execution.md#recipe-與-execution)編排 GUI，可串多個 tab 或實驗 | Agent 選 recipe 檔與輸入、接受輸出，也可執行自己改寫的副本；執行中只在作者交接時介入 |
| L3 Workflow | [Workflow 工具](../../lib/zcu_tools/mcp/measure/operations.md#workflow-tools)啟動 Measure 承載的實驗流程，不經實驗 tab | 作者決定何時提問，agent 可控制 Stop 與 tunables |
| [L3 跨實驗整合分析](#l3-跨實驗整合分析) | 腳本直接使用 lib 分析工具 | Agent 判讀證據並選下一步 |

Recipe 透過 GUI owner 操作。Workflow 在 Measure 宿主持有的[同一次 workflow lease](0062-experiment-workflow.md#一個-run-的-operation)內執行，不靠 L1 實驗 tab，也不提供直接的 L0 入口。Engine 持有執行事實，作者負責流程的資料保存，見 [ADR-0062〈Iteration 目錄與保存責任〉](0062-experiment-workflow.md#iteration-目錄與保存責任)。共用 session 的位置見 [Measure GUI〈Workflow hosting〉](../../lib/zcu_tools/gui/app/measure/README.md#workflow-hosting)。

**依據。** 使用者 2026-10-12 裁定[分層及 L0 邊界](../discussions/2026-10-12-agent-interface-layers.md)，2026-10-21 裁定 [recipe 可編排多個 GUI 步驟](../discussions/2026-10-21-recipe-interface-redesign.md)及 [workflow 由 Measure 承載](../discussions/2026-10-21-workflow-positioning-and-hosting.md)。

### L3 跨實驗整合分析

**規則。** Agent 直接呼叫 lib 的分析工具，見 [Fluxdep 的腳本範例](../../lib/zcu_tools/gui/app/fluxdep/README.md#quick-start)與 [Dispersive 的分析模組入口](../../lib/zcu_tools/gui/app/dispersive/README.md#quick-start)。兩個 GUI 只供使用者本機操作。整個 repo 的 GUI 只有在進程握有 agent 另外拿不到的資源時才開遠端，例如 Measure 的硬體連線與量測 session。硬體操作仍須 [MEASUREMENT 角色的當次授權](../../CLAUDE.md#measurement)。能否經正常入口拿到資源，與 shell 技術上能否旁路，是不同的問題。

分析腳本與 GUI 能讀寫同一批檔案時，不需為第二個記憶體狀態寫入者維護控制權、寫入保護、跟隨或 owner 排程。遠端入口不增加分析可測性：把分析留在 lib 的純函式接縫測試，GUI 負責操作與呈現。只有資源條件變了，或人與 agent 頻繁交接而檔案跟不上，才重新檢查這個取捨。

**依據。** 使用者 2026-12-12 裁定；原始討論未入庫。移除前的成本依 main `480c1e279`：Fluxdep GUI 本體有 10,037 行 tracked Python，不含 `lib/zcu_tools/gui/app/fluxdep/remote`。該 `remote` 與 `lib/zcu_tools/mcp/fluxdep` 合計 3,572 行，不含測試。自 2026-09-01 起，兩組路徑去重後的 335 個 commit 中，213 個改到遠端。遠端 commit 計數也納入 `tests/mcp/fluxdep` 與 `tests/gui/app/fluxdep/remote`。

### Agent 介入點

**規則。** L1 由 agent 選擇何時停下或修正。L2 與 L3 workflow 由作者決定交接；等待 Run 或 Analyze 不等於提問。驗證答案後，是否採用寫回仍由作者決定。跨實驗分析則由程式管理前置條件、計算與發布，agent 可判讀、中途改選分析或重做。Recipe 與 workflow 共用 [ADR-0095 的等待、Ask 及取消契約](0095-workflow-recipe-cooperation.md#async-協作與控制命令)；需要向 agent 補問輸入時走 [Ask 的輸入題](0095-workflow-recipe-cooperation.md#通用契約只有-ask-與正常結束)，不同於 [Recipe 因缺參結束](../../lib/zcu_tools/mcp/measure/execution.md#取消與缺參)。

Recipe 輸入由作者宣告。Framework 用作者的 pydantic `BaseModel` 驗證輸入，拒絕時才把它的 JSON schema 回給 agent，不渲染 GUI Form；lab 用 [RecipeInputs 慣例](../../zcu_lab/recipes/README.md)，workflow 表單則由宿主提供。`reuse_tab_id`、`overrides` 是各 recipe 按需宣告的欄位，不放在基底；避免把重用或覆寫的選擇變成 framework 政策。Recipe 不收換 qubit 的輸入，理由見 [ADR-0065〈固定來源與 Form library key〉](0065-cfg-editing.md#固定來源與-form-library-key)。各欄位與開 tab、Reset 的用法見 [Measure recipe 輸入](../../lib/zcu_tools/mcp/measure/execution.md#共用輸入與自訂步驟)。

**依據。** 使用者 2026-10-12 裁定[誰選交接點](../discussions/2026-10-12-agent-interface-layers.md#討論中使用者的判斷與修正)，2026-10-21 裁定[作者慣例與實驗無關的驅動分開](../discussions/2026-10-21-recipe-interface-redesign.md)，2026-11-20 確認[自行宣告 overrides](../discussions/2026-11-20-logical-cfg-paths-and-overrides.md)與 [reuse_tab_id](../discussions/2026-11-20-two-qubit-recipes.md)。同一討論確認的 `target` 由使用者 2026-12-29 裁定移除。

### 用路徑執行 recipe

**規則。** 一個 recipe 是一個 Python 檔。Agent 先讀檔看流程與輸入，再用 `recipe_run(path, inputs)` 執行。MCP 不替 recipe 註冊工具，也不按檔名發現 recipe。每次執行都丟掉 MCP process 裡整個 lab 套件的舊模組，從磁碟上現在的原始碼載入；執行中的 recipe 一直用啟動時的程式碼。這樣 agent 看得到也改得了流程，改完不必重啟 MCP，工具清單也不隨 recipe 數量變長。載入範圍與錯誤見 [Measure MCP〈執行 recipe 檔〉](../../lib/zcu_tools/mcp/measure/execution.md#執行-recipe-檔)。

**邊界。** `recipe_run` 在 MCP process 執行可信的 Python，不是 sandbox。Agent 本來就有 shell，能力沒有變大。Recipe 對 GUI 與硬體的操作仍只經 `RecipeSession`，每個命令由 GUI owner 放行。量測 agent 對共用的 `zcu_lab/recipes/` 只讀，改寫的副本放在自己的任務目錄，以免臨時改動影響別的任務。這是角色規則，`recipe_run` 不按路徑攔截。實驗與 workflow 仍明確註冊。

**否決的選項。**
- 每個 recipe 註冊一個工具：在 main `b6097998d`，80 個工具的定義共 203,896 字元，52 個 recipe 佔 89%（實測 `tools/list`，把每個工具的 compact JSON 字元數加總，非 ASCII 不跳脫）。Agent 看得到參數，看不到流程，改檔也要重啟 MCP。
- `recipe_run(name)` 加查詢 schema 的工具，保留註冊表：清單會變短，但改檔仍要重啟，agent 也不能執行自己的 recipe。
- 用 YAML 描述 recipe：recipe 有分支與寫回問答，要另造一套流程語法。
- 由 lab 列出要重新載入的模組：重載整個 lab 套件一樣快，不必多維護一份清單。

**依據。** 使用者 2026-12-20 裁定。

### Async 協作與控制命令

見 [ADR-0095〈Async 協作與控制命令〉](0095-workflow-recipe-cooperation.md#async-協作與控制命令)：作者 coroutine、等待與 host 控制的共用邊界。硬體放行見 [ADR-0066〈問題與決策〉](0066-operation-lifecycle.md#問題與決策)。

#### 顯式 Scope 與取消出口

見 [ADR-0095〈顯式 Scope 與取消出口〉](0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)：根與下層停止如何交付給作者。

#### 路徑、選擇器與跨 process 投影

見 [ADR-0095〈路徑、選擇器與跨 process 投影〉](0095-workflow-recipe-cooperation.md#路徑選擇器與跨-process-投影)：同一時刻的 scope 怎麼定位，以及 recipe 與 GUI 的取消身分如何對應。

#### 通用契約只有 ask 與正常結束

見 [ADR-0095〈通用契約只有 ask 與正常結束〉](0095-workflow-recipe-cooperation.md#通用契約只有-ask-與正常結束)：何時應修 helper，而不擴充協作介面。

### 層與層之間以共享狀態交接

**規則。** 下層寫共享狀態，上層再讀同一份狀態。後續實驗不從對話取記住的數值。寫回也不從對話補來源資料，要明確接受並保留來源證據。寫回來源見 [ADR-0008〈Writeback proposal 與提交〉](0008-cfg-editor-session.md#writeback-proposal-與提交)；交接與紀錄的分界見 [ADR-0091〈Ledger 只作紀錄〉](0091-records-ledger.md#ledger-只作紀錄)。共享狀態不會刷新既有 tab 的 source capture，何時取新值見 [ADR-0065](0065-cfg-editing.md#固定來源與-form-library-key) 的〈固定來源與 Form library key〉。保存目的和 owner 見 [ADR-0063](0063-persistence-ownership.md#保存目的與-owner) 的〈保存目的與 owner〉，工作文件的安裝與同步見 [ADR-0081](0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)。跨 app 的檔案交接見 [Dispersive 如何依路徑讀取 Fluxdep 的 predictor](../../lib/zcu_tools/gui/app/dispersive/README.md#predictor)；這與[分析 app 選填的 global 寫回](0072-module-boundaries.md#分析-app-的輸出與寫回)分開。

**依據。** 使用者 2026-10-16 歸檔時確認（Git `854f4198b`）。[分層及交接的方案比較](../discussions/2026-10-12-agent-interface-layers.md#考慮過的選項與比較)記早期取捨。

### Agent 編輯規則

**規則。** Agent 改作用中的 `parameters.yaml`、`library.yaml`、`aliases.yaml` 這三份持久文件時，直接編輯檔案，再呼叫 `context.reload(path, expected_revision)`。作用中的三份文件由 GUI 目前開啟的 entry 決定。Entry 是用 `entry.new` 或 `entry.open` 開啟的工作區，有一組 global 檔案，也可以有多個工作點（point）。未選 point 時用 global 檔案，選了 point 之後整組換成該 point 的檔案。`expected_revision` 是編輯前已安裝的 revision，可以從 `entry.info` 或 `status` 讀到。Reload 會改變 GUI 已安裝的內容，所以 agent 必須是 holder，即目前持有 GUI 控制權的一方，見 [[0070]]。RPC 沒有這三份文件的寫入方法。檔案裡引用既有條目時寫 library key 字串，用 inline 時寫 Spec 內容本身，不寫 GUI 表單內部的 `{"type": "ref", "name": ...}`。

新建 library 條目時，agent 先用 `context.ml_list_roles` 選範本，再呼叫唯讀的 `context.ml_render_role(role_id)`。回覆包含存檔形狀的內容、建議的 library key，以及還缺的欄位。Agent 補齊欄位，把內容寫進 `library.yaml`，再 reload。

Agent 傳給 API 的路徑參數一律寫成陣列。字串段是欄位名或 mapping key，字串裡的點不拆開；整數段是清單索引。回覆與錯誤裡的路徑也是陣列，可以直接貼回請求。

**例子。** 要把 Q1 的 `pi_amp` 改成長度 5.0 的 const 波形，agent 在 `library.yaml` 的 `components.Q1.pi_amp` 下寫 `waveform: {style: const, length: 5.0}`，再 reload。改用既有波形時寫 `waveform: Q1.base`。讀 metadata 裡名為 `fit.r2` 的 key 時寫 `context.snapshot(path=["library", …, "metadata", "fit.r2"])`，`"fit.r2"` 是一整段。Recipe override 是 agent 啟動 recipe 時一併傳入的欄位修改，寫成 `{"path": ["tones", 2, "drive", "waveform"], "select": "Inline: cosine"}`。

**邊界。** 範圍是全 repo 的 agent 入口，效期是長期規則。
- 下列路徑維持點字串：值裡的表達式與 alias 連結，例如 `{"expr": "$qubit.freq"}` 與 `$alias.field`；`tab.parameter_read` 的 `paths` 與 `module_refs`，它們和表達式用同一套參數查詢語法；lab-author（擴充 `zcu_lab/` 的人）用的 Python API，即 RecipeTab 的 `set`／`select`／`command`／`read`、`read_parameter` 與 `Template.set`／`Slot.set`。
- 本節只管 agent 的入口。使用者在 GUI 裡的操作，即 Inspect 修改 library 條目、New 新建條目與寫回 Apply，以及 recipe 程式內部的寫入，仍經 GUI 內負責該文件的 owner 程式寫入，不經 agent 的檔案編輯。
- GUI 草稿（tab cfg、workflow plan 與 tunables、寫回項目）不是持久文件，不寫成檔案，改用[〈Agent 草稿工具〉](#agent-草稿工具)的三個工具。
- Reload 的驗證、revision 與 holder 規則見 [[0081]]；操作步驟見 [Point 檔案讀寫](../../lib/zcu_tools/mcp/measure/operations.md#point-檔案讀寫)與 [Library template RPC](../../lib/zcu_tools/mcp/measure/operations.md#library-template-rpc)。

**否決的選項。**
- 保留各組寫入 RPC，只統一路徑與操作：持久文件仍有檔案與 RPC 兩條寫入路，三個 RPC 也要各自維護 value、select、command。
- `context.ml_create_from_role` 保留建立並寫入：library 會留下檔案以外的第二條寫入路。
- 路徑統一成點字串，並規定名字不得含 `.`：module metadata 這類自由 mapping 的 key 要受限，回覆路徑也要全部改成字串。
- `tab.parameter_read` 的路徑改成陣列，例如 `["$qubit", "freq"]`：同一個引用在表達式裡寫點字串，在這裡寫陣列。
- `context.ml_render_role` 只回合法 Spec，不完整就報錯：agent 用空白範本時拿不到任何內容，只能從錯誤訊息拼出整個條目。

**依據。** 使用者 2026-12-05 盤點 agent 入口時，要求把同類機制放在一起檢討一致性。使用者並以 pi 為例，問 agent 介面能否同樣精簡；pi 是一個 coding agent 框架，只用讀檔、寫檔、改檔與執行指令四個工具涵蓋所有用途。同日使用者裁定本節規則。見 [Agent 編輯規則討論](../discussions/2026-12-05-agent-edit-contract.md)。使用者 2026-12-24 裁定 library 不再分組，見 [ADR-0072〈Library key 與 module slot〉](0072-module-boundaries.md#library-key-與-module-slot)。

### Agent 草稿工具

上述陣列路徑規則指資料欄位，不含 `context.reload` 的磁碟檔名；草稿回覆中只用來定位錯誤的路徑，不是編輯入口。

**規則。** 全 repo 的 agent 草稿讀寫採同一長期規則。Agent 讀寫 Measure tab cfg、workflow plan／tunables 與單一寫回項目，用 `draft_read`、`draft_describe`、`draft_edit`。以帶 kind 的物件指定草稿，避免用一組可省略的參數猜是哪一種。草稿由 GUI 持有，不為它另做持久檔、revision 與人機寫入衝突協定。

路徑及回覆的 `input` 用草稿自己的資料形狀，地址規則見 [ADR-0079〈一個欄位一個地址〉](0079-form-field-transitions.md#一個欄位一個地址)。採同一組 `value`、`select`、`command` 操作，草稿有對應機制才接受。引用用 key，inline 用 Spec，保留表達式原文供檢查。分支選擇用 select 或 command；可寫選項與格式見 Measure MCP 的 [Tab cfg 協定](../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定)、[Workflow tools](../../lib/zcu_tools/mcp/measure/operations.md#workflow-tools)及[分析與寫回](../../lib/zcu_tools/mcp/measure/operations.md#分析與寫回)。選項仍用 GUI 標籤或 library key，未改成資料 tag。

Reset、Refresh、Start、Apply 與 Accept 是動作，各留自己的入口。Apply 與 Accept 可帶編輯，沿用同一套 ops；其餘不帶編輯。操作清單依序執行，停在第一筆被拒的操作，前面的留在草稿，後面的不執行，錯誤指出停在哪一筆。寫回仍要全部通過才寫入目的地。GUI editor 與 lab-author Python API 不改。持久檔案與點字串例外見[〈Agent 編輯規則〉](#agent-編輯規則)。

**依據。** 使用者 2026-12-05 裁定工具、路徑、操作、select 識別與 input 形狀，2026-12-15 裁定 target 形狀與保留寫回題內的覆寫，2026-12-29 裁定清單遇拒即停、保留前面成功的操作，寫回草稿也一樣。生成 selector 的限縮由整合 agent 代裁，使用者未覆核。見[草稿工具的取捨與實作邊界](../discussions/2026-12-15-agent-draft-tools.md)。

### Captured writeback acceptance

**規則。** Recipe 問答捕捉候選，接受時把選擇和同題的可選覆寫交給 GUI owner。問答期間 holder 編輯或替換草稿是有效意圖，不用舊 proposal 覆蓋或用 revision 拒絕。檢查、寫入順序和失敗時的行為，與 GUI 按鈕、agent 直接寫回相同，見 [ADR-0008〈Writeback proposal 與提交〉](0008-cfg-editor-session.md#writeback-proposal-與提交)。哪些項目已提交要看當次回覆，不能從候選順序或回答 accepted 推定。

寫入是一次同步呼叫，已確認的項目都在當次回覆裡，不另設提交 ID 或收據查詢。逾時或斷線時不知道寫了沒有，照一般 RPC 錯誤回報；agent 重讀 preview 比對目的地後再決定，不自動重送。寫回一次的時間遠短於 handler 時限，為逾時保留收據會讓每次寫入多一次往返，GUI 和 MCP 也要各維護一份提交狀態。真的出現逾時再加機制。呼叫與回覆欄位見 [Measure RPC〈Captured writeback〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#captured-writeback)。

把覆寫移出問題會讓參數與 module 的答法不對稱；同一題可直接表達選擇和編輯。

**依據。** 使用者 2026-10-23 裁定問答期間的草稿編輯有效，因為 holder 改稿是有意的操作（Git `acab11b8e`）。使用者 2026-12-03 裁定[同題逐筆選擇與覆寫](../discussions/2026-12-03-recipe-writeback-review.md)，2026-12-15 裁定[保留覆寫並統一成 ops](../discussions/2026-12-15-agent-draft-tools.md)。使用者 2026-12-29 裁定取消提交 ID 與收據查詢，2026-12-30 裁定維持同步寫入與原有時限。

### Recipe 寫回審查圖

**規則。** 寫回題的圖是當次分析的證據，不是正式存檔。GUI 提供已提交的分析圖；MCP 保管當次審查 PNG，首次交付問題時附圖，服務關閉才清理。正式存檔仍由 GUI owner 核對 Run，recipe 收尾保存進入區塊時固定的 Run，收據歸到該 Run。暫存圖不影響正式圖的路徑或存檔成敗，見 [寫回題與審查圖](../../lib/zcu_tools/mcp/measure/execution.md#寫回題與審查圖)、[固定 Run](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#保存-run)與 [Save 診斷](../../lib/zcu_tools/mcp/measure/execution.md#保存收據)。

**依據。** 使用者 2026-12-04 裁定[審查圖與正式存檔分開](../discussions/2026-12-04-recipe-review-figures.md)，同日確認[收尾固定 Run 與收據歸屬](../discussions/2026-12-04-recipe-run-save-scope.md)。

### 自動推導的 owner

**規則。** Recipe、workflow 在自己的流程推導；實驗初值的推導見 [ADR-0073〈Form 的形狀與初值〉](0073-measure-form-derivation.md#form-的形狀與初值)。量測流程不同，推導也可能不同。Recipe framework 不理解 calibration，不替作者選來源或退回策略。Recipe 作者只曝露入口需要 agent 選的參數，取值退回順序和欄位選擇不進 framework，實驗 helper 留在 lab，用共用 cfg 操作組合，不讓 framework 生成一份通用實驗參數介面。各 owner 可獨立改推導，若重複或不一致，由各 owner 對齊。

**依據。** 使用者 2026-10-12 裁定[推導的歸屬](../discussions/2026-10-12-agent-interface-layers.md)；framework 不理解 calibration 與輸入由作者決定兩項規則在 2026-10-16 歸檔時確認沿用（Git `854f4198b`）。

### 選層

**規則。** 先找符合目標的 L3，再找 L2，最後才用 L1。降層要說明上層缺少什麼；不要長期在 L1 手動重組同一流程，反覆缺同一項能力才補上層。臨時排查或修正步驟可以直接用 L1。這是選工具的指引，不是權限。

**依據。** 使用者 2026-10-16 歸檔時確認（Git `854f4198b`）。[分層討論](../discussions/2026-10-12-agent-interface-layers.md)比較如何用較高層省下重複推理與操作，保留 L1 排查的代價是工具較多，agent 也可能太早降層。

## MCP 設計原則

### RPC 是控制接口，MCP 面向 agent

[ADR-0068〈分層與連線〉](0068-remote-transport.md#分層與連線)定義兩層分工。以下策略適用於 GUI agent MCP，不要求覆蓋所有 RPC。

### 從決策點列能力

**規則。** 先列 agent 必須判斷的事和需要的證據，再選工具。例如 recipe 先推導預設值，需要判斷是否接受寫回時才提問。其餘能力留在 RPC，不為每一步 GUI 操作加工具。

**依據。** 使用者 2026-10-12 裁定 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 在決策點回證據圖

**規則。** 需要判讀就附證據圖，機械命令回狀態或數字；工具決定何時附圖、何時按要求取圖。GUI 與 MCP 用同一資料與 renderer，避免為只需確認狀態的命令多做一次渲染與傳送。

**依據。** 使用者 2026-10-12 裁定 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### Recipe 等到下一個交接

**規則。** 啟動與 `answer_and_wait` 在命令確認後等到下一個交接：問題或終態。一次呼叫等多久由 caller 設定；期滿用同一 execution ID 續等，不取消工作也不消耗題目。公開回答走 `answer_and_wait`，不用分別答完再呼叫 wait。預算與回覆見 [Measure MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。

**依據。** 使用者 2026-12-03 確認[等待與已送出答覆在同一工具表達](../discussions/2026-12-03-recipe-handoff-wait.md)。

### 命令直接表達動作

**規則。** 模式用參數，能由既有命令表達的動作不另設命令。例如 `tab_analyze` 帶 stage，而不是先切一個隱藏模式再分析；避免同一呼叫隨前序命令改變意思。

**依據。** 使用者 2026-10-12 裁定 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 不遷就 GUI 的操作方式

**規則。** 能直接交 owner 的操作不經 dialog，也不讓 dialog 焦點或分頁自動跟隨。主視窗 tab 的跟隨保留，例如 [Measure 的 `tab_analyze`](../../lib/zcu_tools/mcp/measure/operations.md#分析與寫回)會跟隨，讀取不會。遠端工具明確開指定視窗與擷取，見 [ADR-0068〈Measure 具名視窗〉](0068-remote-transport.md#measure-具名視窗)，不是寫入的前置步驟。Agent 對 Inspect 的持久資料改檔再 reload，見[〈Agent 編輯規則〉](#agent-編輯規則)。

**依據。** 使用者 2026-10-14 裁定不為能直接做的設定打開 dialog，並保留主窗 tab 跟隨。[Fluxdep 的歷史案例](../discussions/2026-11-20-fluxdep-gui-follows-agent.md)說明跟隨的理由，不定義現行 Measure 視窗契約。當日不經 dialog 的原始討論未入庫。

### 只回判斷所需的摘要

**規則。** MCP 預設回判斷所需的狀態、計數、範圍或變更；精確值留在 RPC 與匯出檔，schema 留工具描述。Recipe 終態摘要已有作者的 report；需要完整 execution 狀態和收據才用 full。見 [Measure MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)的兩種投影。

**依據。** 使用者 2026-10-12 裁定 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)，不為只需摘要的判斷傳送逐點資料。

### 長操作看 agent 中途能否影響結果

**規則。** Agent 能根據進度改變結果時，主動提供 handle 與停止入口，例如 Measure Run。不能介入時，預設等到工作結束，不因耗時就多設一個操作 token。續等與逾時回覆見 [Measure MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。例如 [Measure 的 device_setup](../../lib/zcu_tools/mcp/measure/operations.md#device-setup-的等待)。

**依據。** 使用者 2026-10-12 修正[長操作一律給 token 的提議](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。工具等待預算與是否值得主動給 handle 分開決定。

### 人與 agent 共駕

**規則。** 人可以在 GUI 核對 agent 的結果並接手；MCP 狀態、圖及失效標示來自同一 Measure owner。寫入、換手與運行中工作的保留見 [ADR-0070](0070-control-identity.md#連線與轉移)。拒絕後先讀現況再決定，不自動重送。這項 holder 規則只適用於 Measure。

**依據。** 使用者 2026-10-12 裁定 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 先做簡單設計，再按需加法

**規則。** 有具體需求才增加覆寫、選項或更細的欄位。便利功能等同一問題多次出現才加；第一次先用現有入口或補文件。錯誤結果、資料遺失或流程被擋，第一次就修。否則單項便利會累積成維護成本。

**依據。** 首版範圍見使用者 2026-10-12 的 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。便利功能的門檻由使用者 2026-11-19 裁定，見 [Point／library 摩擦的取捨](../discussions/2026-11-19-point-library-frictions.md)。

### 判讀依據放知識庫

**規則。** 完整判讀、圖例與反例由 `measure_knowledge` 供 GUI、MCP、Notebook 共用。實驗 guide 寫給懂物理、沒看過實作的讀者，說明量什麼、如何操作、初值如何得到及如何讀結果；板子限制及 QICK／build／upload 報錯留知識庫疑難排解。症狀表收錯誤訊息，judge 條目收判讀、單位換算與改法。Guide 不連本 repo 未追蹤的知識庫檔案。表單或結果中直接可見的行為仍寫進 guide，即使來自固定上限。若固定上限會直接改變表單初值，寫清算式，不用沒有數字的中性說法。

**依據。** Skill 與知識庫分工見 2026-10-12 的 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。使用者 2026-11-21 裁定[guide 讀者與板子限制的歸屬](../discussions/2026-11-21-form-board-limits.md)，同日覆核 designer 寫的條文，作為慣例。

## 現況與後續

L0 隔離靠 MEASUREMENT 角色政策，不是執行期封鎖；有 shell 技術上仍能繞過。使用者選先靠角色規則，有具體失敗再評估權限或強制，見[分層時的判斷與修正](../discussions/2026-10-12-agent-interface-layers.md#討論中使用者的判斷與修正)。無人值守流程由作者減少提問，仍須遵守 [ADR-0095 的無答覆等待契約](0095-workflow-recipe-cooperation.md#async-協作與控制命令)。讀已存工作見 [Workflow 的 saved_run reader](../../lib/zcu_tools/experiment/workflows/README.md#facts-與讀取)；為什麼開新 run 而不續跑見[當時的重做與回退取捨](../discussions/2026-10-22-workflow-single-generator.md#重做與回退)。
