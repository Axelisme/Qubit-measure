---
status: accepted
---

# 0068 — Measure 的遠端傳輸與 RPC 契約

## 問題與選擇

Qt、RPC client 與 MCP 都操作同一個 Measure application。遠端是 driving adapter：`RemoteControlAdapter` 把查詢與命令交給原 owner，不另存草稿、重做驗證或提交 Qt 的指標預覽。Agent 寫入後切不切 tab 或 pane 由 Measure 的 view 命令決定，socket 與通用 MCP bridge 不決定跟隨。截圖也由前端提供。GUI 如何組裝 app 命令及呈現，見 [ADR-0067〈結論〉](0067-gui-application.md#結論)，前端跟隨的理由見 [ADR-0075〈不遷就 GUI 的操作方式〉](0075-agent-interface-layers.md#不遷就-gui-的操作方式)，具名視窗取圖見[〈Measure 具名視窗〉](#measure-具名視窗)。

## 分層與連線

**規則。** `gui.remote` 負責 socket、NDJSON、握手、各連線的投遞與背壓。Measure 注入 method、owner scheduler 與控制身份。`mcp.core.bridge` 持有 client 連線及選擇啟動的 GUI subprocess，`mcp.core.stdio_server` 提供 MCP 機制。MCP 可匯入哪些 GUI 模組，見 [ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)。RPC 提供基礎、通用的控制並保留完整回覆，MCP 組裝 RPC、分派階段及摘要，減少 agent 的操作負擔，不另設業務狀態與驗證。工具選擇與回覆策略見 [ADR-0075〈MCP 設計原則〉](0075-agent-interface-layers.md#mcp-設計原則)。

**依據。** 使用者 2026-10-12 裁定 [當時將摘要移回 MCP 的取捨](../discussions/2026-10-12-fluxdep-mcp-design.md#回覆等待與過期)，不是採納該記錄中的 Fluxdep server 方案。

**規則。** Measure MCP 在 repo 根目錄組裝 framework 與 lab 的元件註冊，由組合根注入 GUI 入口與 lab 套件名，避免 lib 反向載入組合根。Recipe 不在組裝時注入，見 [ADR-0075〈用路徑執行 recipe〉](0075-agent-interface-layers.md#用路徑執行-recipe)。放進 lib 會反向依賴 lab；放進 lab 則把框架啟動責任混進使用者套件。組合根、lib 與 lab 之間哪些匯入被禁止，見 [ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)；實際接線見 [MCP servers〈注入 lab 和 GUI 入口〉](../../mcp_servers/README.md#注入-lab-和-gui-入口)。

**依據。** 使用者 2026-10-13 裁定 MCP 入口不放 `scripts/`，2026-10-25 裁定 GUI 組合根放 `apps/`。GUI 如何選腳本與交接資源，見 [ADR-0064〈Measure 啟動腳本〉](0064-process-startup.md#measure-啟動腳本)；三個根各注入哪些啟動輸入，見 [GUI 組合根](../../apps/README.md#從-cli-組裝-app)；Windows 薄殼的工作目錄與參數交接見 [Scripts〈GUI 與板端 server〉](../../scripts/README.md#gui-與板端-server)。

**規則。** Measure 可不開控制 socket。MCP 在同機透過 socket attach，或依明確選項 launch；attach 不重跑啟動腳本，MCP 關閉只斷線，不等於關閉 GUI。背景腳本的就緒條件見 [Measure RPC〈Startup scripts〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#startup-scripts)。Agent 的啟動與 session 由外部 CLI／MCP workflow 管，GUI 不開 agent terminal、不注入 prompt，也不向 agent 提供主動通知腳本的介面。連現有程序見 [Measure MCP〈連線與觀察〉](../../lib/zcu_tools/mcp/measure/operations.md#連線與觀察)，啟動選項見 [〈Startup scripts〉](../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)，本機 discovery 與 cache root 見 [共用傳輸 README](../../lib/zcu_tools/gui/remote/README.md)。

有 token 時先認證再 dispatch；沒有 token 的 loopback 信任能連線的本機程序。Method 不公開不等於 access control。本文只承諾同機的 MCP 連線；控制 label 的信任假設不等於其他部署受支援。連線初始化與 holder 轉移是另一道檢查，見 [ADR-0070〈連線與轉移〉](0070-control-identity.md#連線與轉移)。

**依據。** [共用傳輸的責任與回覆交付](../../lib/zcu_tools/gui/remote/README.md)及[退役的內嵌 agent 啟動設計](retired/0024-embedded-agent-session-architecture.md#決策)。哪些 GUI 應開遠端控制，見 [ADR-0075〈L3 跨實驗整合分析〉](0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## Method 與一致性

**規則。** Measure 的 `RemoteMethodEntry` 定義方法與公開方式。MCP 每次連線讀 live catalog；固定工具不從 catalog 產生。兩個入口比單一動態工具表多維護一層，換來常用操作的明確入口，又能即時發現較少用的 RPC。`rpc_call` 可用 catalog 的 `rpc` 和 `tool` method，tool 路由是指引；RPC 不提供任意程式碼執行，每個命令仍經原 owner 放行。MCP 的 `recipe_run` 在 MCP process 內執行 recipe 檔，它對 GUI 的操作仍逐一走這些 RPC。方法的公開分類見 [RPC method registry](../../lib/zcu_tools/gui/app/measure/remote/method_entries/_registry.py)，握手版本見 [Measure RPC wire 契約](../../lib/zcu_tools/gui/app/measure/remote/README.md#wire-contract)，frame 與佇列上限見 [GUI Remote〈回覆與連線〉](../../lib/zcu_tools/gui/remote/README.md#回覆與連線)，固定工具見 [Measure MCP 工具表](../../lib/zcu_tools/mcp/measure/README.md#固定工具與-rpc)；agent 的草稿入口見 [ADR-0075〈Agent 草稿工具〉](0075-agent-interface-layers.md#agent-草稿工具)，通用 Form 編輯見 [ADR-0079〈Remote 與 recipe〉](0079-form-field-transitions.md#remote-與-recipe)。`tab.get_cfg` 的 canonical 讀取例外已取消；agent 的 tab 讀取與 diagnostics 都用 logical 路徑。使用者 2026-12-05 裁定只留一套對外路徑，見[草稿工具討論](../discussions/2026-12-15-agent-draft-tools.md)。

讀取只取得目前投影，不為下次寫入建立 per-connection baseline。版本與 capture 的意義見 [ADR-0088〈資源版本表〉](0088-gui-state-owner-and-versions.md#資源版本表)，控制權見 [ADR-0070](0070-control-identity.md#owner-與身份)。MCP 不藏預讀來滿足舊版本門檻。斷線、逾時或回覆編碼失敗不能證明沒有副作用；MCP 不自動重送未確認的 mutation，也不回滾。同步 Save 直接交付 owner 的當次報告，不另發 handle 或補讀 snapshot，見 [Measure RPC 的完成與 provenance](../../lib/zcu_tools/gui/app/measure/remote/README.md#completion-and-provenance)。

**規則。** 一般 RPC marshal 到 owner。一次 MCP 呼叫可以活很久，但它每次交給接手端的工作只佔用處理那一下。接手端包括 MCP 的 stdio 迴圈、RPC lock、GUI 的 IO worker 與 owner。等待由呼叫端在兩次詢問之間進行，不佔住任何一段，所以同一個 agent 的其他呼叫與別的連線都能先處理。`operation.await` 因此只讀 thread-safe channel，立刻回終局或 `pending`，由呼叫端再問。它在 IO worker 執行，owner 忙碌時也能回答；這個例外只給 thread-safe 唯讀的短讀取，不能等待，也不能讀寫 owner State 或版本表。同時送出的呼叫不保證依序完成；後一步需要前一步的結果時，agent 等前一個回覆後再送。排程時限與 `MethodSpec.off_main_thread` 的限制見 [Measure RPC〈Authority and dispatch〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。

**依據。** 使用者 2026-12-22 裁定，把 MCP 呼叫的生命週期與接手端處理一次的佔用分開；平行送出的順序由 agent 負責。先前 `operation.await` 在 IO worker 上限時等待，GUI 只有一條 IO worker，一個 agent 等待時其他連線的短讀取會超過回覆期限。

`operation.await` 與 MCP `wait(op)` 交付同一 owner 結果。等待逾時與結果發布後仍可能回 `failed` 的條件由 [ADR-0066〈取消與互動〉](0066-operation-lifecycle.md#取消與互動)定義；[Measure RPC〈Run scope control〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#run-scope-control)說明如何查資料與 Stop 回報。`operation.active` 投影 GUI 全部活躍操作，[MCP `status().running`](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)沿用資料，只映射 handle。Recipe 進度另列在啟動它的 MCP session。欄位見 [Measure RPC〈Operation lifecycle〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#operation-lifecycle)，關閉檢查與收據見 [Measure RPC〈Shutdown receipt〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#shutdown-receipt)。

### Measure 具名視窗

**規則。** Measure 允許 holder 明確開啟或擷取具名視窗，`DialogName` 同時定義 catalog 參數與 Qt 視窗名稱。開窗是 `view.open_dialog` 命令；取圖不開窗或改焦點。GUI 確認目標可見並產生 PNG，MCP 投影為圖片，不擷取任意桌面或 modal prompt。名稱見 [`DialogName`](../../lib/zcu_tools/gui/app/measure/remote/dialogs.py)，參數與拒絕條件見 [Measure RPC〈Named dialogs〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#named-dialogs)。Remote 時本機能做什麼，由 [ADR-0070 的宿主唯讀規則](0070-control-identity.md#rpc-與-gui-寫入)決定。

**依據。** 使用者 2026-12-03 裁定全部具名視窗一起支援，並納入 Predictor 的 Remote 開窗與本機唯讀，不為兩個視窗設特例。見[具名視窗的選項比較](../discussions/2026-12-03-measure-named-dialogs.md)。

### Device setup

**規則。** RPC `device.setup` 要求完整 Info cfg，以既有 model 驗證，`DeviceService` 決定是否放行。MCP `device_setup` 才合併 partial patch，只送一次，不另實作裝置驗證。Before Info 有單位欄位時，改量值要一併明示單位，不從舊設定或裝置名稱猜。當次前後觀察、階段結果與不做的事見 [Setup 工具契約中的 device_setup](../../lib/zcu_tools/mcp/measure/operations.md#setup-工具)。等待上限及續等見 [Device setup 的等待](../../lib/zcu_tools/mcp/measure/operations.md#device-setup-的等待)，政策見 [ADR-0075〈長操作看 agent 中途能否影響結果〉](0075-agent-interface-layers.md#長操作看-agent-中途能否影響結果)。

**依據。** Agent 選擇；使用者於 2026-11-18 看過，定性為建議，供參考，不作拘束後續設計的裁定。

## Workflow 使用同一 measure owner

**規則。** `WorkflowControlFacet` 直接提供 headless commands；RPC 不經 pane 派送，MCP 不維護另一份 Engine、權限、草稿或 defaults。Tab 與 workflow 是兩種操作，不是兩種模式；GUI 的 toggle 或 selection 不改 RPC 的目標。獨立 GUI 或 MCP 殼會另建 session，與共用 Measure owner 衝突。目標身分、Start 收據與 facts／figure 投影見 [Measure RPC〈Workflow namespace〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#workflow-namespace)。Workflow lease 與 Engine 入口見 [ADR-0062〈一個 run 的 operation〉](0062-experiment-workflow.md#一個-run-的-operation)，保存見[〈Iteration 目錄與保存責任〉](0062-experiment-workflow.md#iteration-目錄與保存責任)。Ask 與取消分見 [ADR-0095〈Async 協作與控制命令〉](0095-workflow-recipe-cooperation.md#async-協作與控制命令)及[〈顯式 Scope 與取消出口〉](0095-workflow-recipe-cooperation.md#顯式-scope-與取消出口)。

**依據。** 使用者 2026-10-21 裁定 [Workflow 的定位與 Measure 承載](../discussions/2026-10-21-workflow-positioning-and-hosting.md)；舊入口可移植或刪除，現行設計不保留獨立 workflow 入口。

## 事件與錯誤

**規則。** Application state 是資料來源。`EventBus` 提供程序內 facts、順序與歸因，不承諾 socket 交付。Measure 不把一般業務事件或高頻進度推到每條連線；用 snapshot、wait 及明確讀取觀察，重連重讀，不 replay。Controller 直接投遞診斷，不靠 EventBus 訂閱；origin 不授權命令。同程序序號遇過濾或重啟可能跳號，不能單憑跳號推定交付遺失。啟動腳本的通知策略由 [ADR-0064](0064-process-startup.md#measure-啟動腳本)與 Measure UI 管，wire 不因省略 dialog 而省略終局。

**規則。** Producer 用不依賴 wire 的 `ExpectedError` 明示可由 caller 修正的錯誤。Handler 直接提出的 `RemoteError` 保留原結構。Dispatch 不從訊息字串或 reason 前綴猜類別；未預期的失敗保留診斷。`wait` 呼叫失敗與 operation 回 failed 不同。分析 summary 取作者回傳值，Measure 產生 JSON 投影，MCP 保留結果與 wire 診斷，不另造摘要或推斷物理原因。持久化與 wire 共用 summary，wire 的 `invalid` 診斷不寫進 artifact。見 [GUI〈Expected errors〉](../../lib/zcu_tools/gui/README.md#expected-errors-expected_errorpy)的分類方式與 [Measure RPC〈Analysis presentation〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)。

**依據。** 現行的明確讀取與診斷投遞見 [Measure RPC〈Completion and provenance〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#completion-and-provenance)；訂閱成本的歷史取捨見[退役的 lazy push 決策](retired/0049-subscriber-aware-lazy-push.md#decision)；分類只認明示的錯誤，見[退役的 expected error 決策](retired/0047-typed-expected-error-taxonomy.md#決策)。使用者 2026-10-24 裁定直接用分析結果做 summary，避免另外維護一份摘要。
