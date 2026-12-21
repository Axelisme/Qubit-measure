**讀者：** agent、framework-dev。連接量測 GUI，查工具參數、回覆和失敗後的接續步驟。

# Measure MCP

- 開始工作：先讀[連線與觀察](#連線與觀察)和[啟動選項](#startup-scripts)。需要設定裝置或讀 adapter guide，見 [Setup 工具](#setup-工具)。
- 選擇工作入口：[Recipe 與 execution](#recipe-與-execution)、[Workflow tools](#workflow-tools)、[既有資料的分析與寫回](#分析互動與寫回)。
- 查進度或接手：[Runtime 與回覆](#runtime-與回覆)、[取消與缺參](#取消與缺參)。改表單讀 [Tab cfg 協定](#tab-cfg-協定)，改持久文件讀 [Point 檔案讀寫](#point-檔案讀寫)。

本文用 holder 指目前持有 GUI 控制權的身份，用 capture 指 tab 或操作固定使用的來源，用 pane 區分 Primary 與 Post 分析。Admission 是 GUI 接受操作前的檢查。原生回覆指 GUI RPC 本身的回覆，尚未由 MCP 封裝。

MCP 的 stdio、GUI 的本機 socket 及 live catalog（GUI 目前可用的方法表）的分工見 [ADR-0068〈分層與連線〉](../../../../docs/adr/0068-remote-transport.md#分層與連線)和[〈Method 與一致性〉](../../../../docs/adr/0068-remote-transport.md#method-與一致性)。啟動組合根與 profile 見 [mcp_servers](../../../../mcp_servers/README.md)。

## 連線與觀察

[`connect`](tools_lifecycle.py) 預設 `launch="never"`，只 attach。`"if_missing"` 找不到既有 GUI 時才啟動，`"new"` 要求啟動。啟動判斷與資料根見 [Startup scripts](#startup-scripts)。可明填 `port` 與 `token`。回覆含 `control` 和全域 `status`，GUI 鎖定或有其他在線 holder 仍可連線。首次 label 預設 `agent`，mode 預設 `owner`；`readonly` 永不取得控制權。省略 label/mode 的重連保留原身份，顯式換身份會重開 socket。

重複 connect 同一身份只查詢現在的控制狀態，不自動再 acquire。使用 `rpc_call` 的 `control.status`、`control.acquire` 或 `control.release`。自動取得、拒絕條件、原生原因及 `control` 欄位見 [Measure RPC〈Authority and dispatch〉](../../gui/app/measure/remote/README.md#authority-and-dispatch)。MCP 在 `isError` 的文字 content 保留 JSON `error`，其中是原生 code、message、reason、data。

Control token 留在 session 供重新握手；顯式切換 port 不沿用前一 GUI token，tool log 遮蔽 token。認證失敗與 wire 不相容分別回報。Bridge 不會把仍活著的自有 GUI 當成可在另一空 port 再啟動的程序。

Session 將 GUI operation ID 映射為 opaque integer handle。明確重連或 EOF 後清除 catalog 與舊 handle 對應。GUI 可重用 wire ID，MCP session 不重用已外露 handle。`status().running` 中的 `op` 沿用同一映射，不論 operation 由誰啟動。每次 wire 操作前先確認連線，再解析 handle；不向新 GUI 重送舊 ID。

GUI 決定控制權、readiness、busy 和來源是否允許該次操作；MCP 不儲存第二份 authority 或版本表。見 [ADR-0070〈RPC 與 GUI 寫入〉](../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)。Observer 可等既有操作，新 holder 可取消；`tab.interact` 的純讀與 command 都要求 holder。

接手既有或重啟後的 GUI 時，按操作需要讀 tab、SoC、context 與 device snapshots，核對實際狀態，不是建立寫入許可。Context 可能包含大型敏感資料，不可序列化時完整讀取失敗。摘要與 resource counters 不代替內容。

接手後要改草稿，走 [Tab cfg 協定](#tab-cfg-協定)。後續編輯不改已接受 Run，轉移或斷線也不取消它。

Admission 拒絕、斷線或 timeout 都不自動重送。傳輸失敗不證明 mutation 沒有副作用；先讀現況，再由 caller 決定下一步。

## Startup scripts

啟動腳本可連硬體，執行前須審閱腳本並取得授權。新程序的腳本選擇見 [ADR-0064〈Measure 啟動腳本〉](../../../../docs/adr/0064-process-startup.md#measure-啟動腳本)；連上 RPC 不代表背景腳本已完成，見 [Measure RPC〈Startup scripts〉](../../gui/app/measure/remote/README.md#startup-scripts)。

- `connect(launch="new", script="/absolute/path/startup.py")` 選擇可信的 `startup(ctx)` 腳本，取代組合根預設。省略 `script` 用預設。`clean=True` 在啟動時跳過所有腳本；attach 時單獨給 clean 不改舊程序。明填 script 和 clean=True 在連線前拒絕。選項的檢查順序由 [MCP session](session.py) 負責。
- 明填 `script` 的 attach 回 `script_requires_new_gui`，包括已連線的 early return 和 `if_missing` 找到既有程序。舊 GUI 不變且不重跑腳本。先關閉舊 GUI，再用 `launch="new"` 選腳本。
- `connect(launch="new", project_root="/absolute/existing/directory")` 選擇獨立資料根；省略採 repo root。MCP 原樣傳遞路徑；資料根與程式來源的分界及驗證見 [Measure launcher](../../../../scripts/README.md#量測-gui-啟動腳本)。Attach 明填資料根回 `project_root_requires_new_gui`。
- [FTF 啟動範例](../../../../zcu_lab/simulation_envs/FTF/README.md#建立-entry-與啟動)會建立或重開示範 entry 並選 initial point；實驗 tab 另開。

## 固定工具與 RPC

工具名與 schema 由 [`assembly.py`](assembly.py) 組裝。工具清單固定，不隨 recipe 或 GUI catalog 增減；重名時組裝失敗。

| 需求 | 入口 |
| --- | --- |
| 連線、查進度或接手 | `connect`、`status`、`wait`、`cancel` |
| 原生方法、視窗與裝置 | `rpc_list`、`rpc_describe`、`rpc_call`、`dialog_screenshot`、`device_setup`、`recipe_guide` |
| 執行 recipe 檔 | `recipe_run`，見[執行 recipe 檔](#執行-recipe-檔) |
| 操作 tab 與草稿 | `tab_close`、`draft_read`、`draft_describe`、`draft_edit` |
| 分析、交接與寫回 | `tab_analyze`、`tab_interact`、`answer_and_wait`、`apply_writeback` |

原生 RPC 用 `rpc_list` 找方法、`rpc_describe` 查參數與放行條件，再 `rpc_call`。GUI [wire 方法與欄位](../../gui/app/measure/remote/README.md) 由 GUI owner 定義。Workflow 入口見 [Workflow tools](#workflow-tools)。

Server instructions 保留入口索引與共用 execution 生命週期。Recipe 的用途寫在它自己的檔案第一行。
Tool description 與 schema 說明參數、回覆與錯誤，第一句寫用途與搜尋關鍵字。
一般 tool description 的中位數約 150 字元是寫作目標，不是 gate 的硬上限。
硬預算與檢查命令見 [Measure MCP text budget](../../../../tools/README.md#measure-mcp-text-budget)。
Agent 要準備連線、執行及核對保存，先看 [run-measure-gui](../../../../.agents/skills/run-measure-gui/SKILL.md)。要規劃量測、分輪驗收或判斷結果，先看 [measure-task](../../../../.agents/skills/measure-task/SKILL.md)。工具參數、檔案與協定契約查本 README。Launch 授權硬規則仍在 instructions 或 `connect` description 留一句。

## 具名視窗

先用 `rpc_describe(method="view.open_dialog")` 查詢 GUI 支援的名稱。
例如 `rpc_call(method="view.open_dialog", params={"name":"predictor"})` 開啟或聚焦 Predictor，看到 `{name}` 表示 GUI 已顯示該視窗。
`dialog_screenshot(name="predictor")` 將 GUI 的圖轉成一張 MCP PNG；文字只有 `name` 與 PNG 的 `bytes`，不存檔也不附 base64 文字。
兩個操作都要求 holder。視窗須已開、可見且未最小化；取圖不開窗、不還原或改焦點。名稱錯誤、未掛載 Qt 或不可擷取時，依 [Measure RPC〈Named dialogs〉](../../gui/app/measure/remote/README.md#named-dialogs) 回報，不重送。

## Point 檔案讀寫

作用中的是整組 `parameters.yaml`、`library.yaml` 與 `aliases.yaml`。以磁碟為權威，選 point 時整組切換，不逐檔 fallback；Global、Point 與 watcher 的分工見 [ADR-0081〈同一種資料不因 global 或 point 分兩套〉](../../../../docs/adr/0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)與 [ADR-0075〈Agent 編輯規則〉](../../../../docs/adr/0075-agent-interface-layers.md#agent-編輯規則)。
新建或開啟 entry 先安裝 Global，不自選 point。Global 與 point 都可 Run、Analyze、Save、寫回和 Inspect 編輯，各自通過該動作的放行檢查。選 point 時可在 Inspect 編輯 Global 文件，但作用中 `files` 不列它們。用 `rpc_call` 呼叫 `point.use`，傳 `{"label": null}` 切回 Global，再取得 files 與 revision；啟動腳本的 [`StartupSetup.use_point(None)`](../../gui/app/measure/startup_context.py) 選擇相同文件組。`point.new` 預設 inherit，繼承 Global 三檔；empty 只建最小 parameters，不建 library 或 aliases。Clone 的參數與已建未安裝的恢復方式見 [Measure RPC〈Point selection〉](../../gui/app/measure/remote/README.md#point-selection)。既有資料先按[升級指南](../../../../docs/parameter-upgrades.md#先改檔名再升級內容)離線改名，runtime 不讀舊名。

Agent 一律直接讀寫這三份檔案，改完呼叫 `context.reload`。
`entry.info` 與 `context.reload` 是 RPC methods，經 `rpc_call` 呼叫，不另設固定工具。

1. 先用 `status()` 或 `rpc_call(method="entry.info")` 取得頂層 `files`。
   每筆為 `{document, path, revision}`，順序是 parameters、library、aliases。
   Path 是絕對路徑，revision 是已安裝 bytes 的 SHA-256。
   Aliases 的 revision 是選取時觀察到的 bytes hash，不保證內容有效。
   壞 aliases 不擋參數與 library，使用 alias 時才報當次原錯。
   Library 或 aliases 尚無檔案時 revision 為 null，path 仍是預期的絕對位置。
   缺 library 或 aliases 時內容為空，讀取不建檔，首次明確編輯才建檔。缺 parameters 仍是錯誤，兩層規則相同。
   開 entry 後 files 固定三筆，只列作用中那組，不加 scope。未開 entry 時 files 才是 []。
2. 依 path 直接讀檔。外部候選尚未通過驗證時，磁碟內容可能與已安裝版本不同。
   Status 不讀檔，也不把未驗證候選當成現值。
3. 修改前確認自己是 holder，保留該筆已安裝 revision，然後編輯對應檔案。
   檔案系統不執行 GUI 的 holder 檢查，取得控制權不能省略。
4. 呼叫 `rpc_call(method="context.reload", params={"path": path, "expected_revision": revision})`。
   expected_revision 必須明填，預期 library 或 aliases 缺檔時填 null。
   Owner 比對已安裝版本，再讀取、驗證、安裝磁碟候選並發布事件。
   成功回 `{document, path, revision}`，revision 是新安裝版本。

首次建立 global 或 point library 時，先取得 revision=null，再於該 path 寫入完整合法的
`zcu.module-library` 2.1 文件，接著以 `expected_revision: null` 呼叫 `context.reload`。
Owner 驗證後才安裝，既有 Tab／Run capture 不變。
GUI library 編輯或 writeback 首次觸及 library 時，owner 會在單檔交易內建立文件。
如果已知安裝的 Global 文件絕對路徑，選 point 時也可重載該檔；通知與版本的差異見 [GUI Session〈檔案重讀與 revision〉](../../gui/session/README.md#檔案重讀與-revision)。

驗證失敗會回路徑與原因，owner 保留舊記憶體，不改磁碟候選。
Revision 不符時重讀 files 與檔案，再決定是否修改，不自動覆寫或重試。
非 holder 的 reload 會拒絕，修正控制權後再由 caller 決定下一步。
Watcher 在 agent 持有時也可能先安裝合法候選；此時舊 revision 的 reload 會拒絕，
先核對已安裝版本即可，不重做寫入。
人持有時 watcher 只報待處理變更，Inspect 有草稿時提供「重載／保留」。
這些操作不改既有 Tab／Run 的固定 capture；Tab Refresh 保留 input 並捕捉新來源，
Reset 重新捕捉來源並重算 defaults。

經 `rpc_call` 可用 `context.snapshot` 讀已安裝的資料，或用
`tab.parameter_read` 查分頁擷取的來源。這些讀取都不改檔。
Recipe 內部仍走 owner API，無須改成直接編輯檔案。
各檔獨立提交，不提供跨檔交易或自動合併。

## Library template RPC

1. 經 `rpc_call` 呼叫 `context.ml_list_roles`，選一個 `role_id`。
2. 呼叫 `context.ml_render_role`，例如傳 `{"role_id": "readout/mux:blank"}`。回覆、佔位符來源及無效 alias／role／Slot 的錯誤見 [Measure RPC〈Library creation〉](../../gui/app/measure/remote/README.md#library-creation)。Render 不需要 holder，不改檔、不切換焦點，也不更新既有 capture。
3. 補齊 `errors` 列出的每個欄位，再依[檔案讀寫流程](#point-檔案讀寫)取得控制權並編輯
   `library.yaml`。將 `content` 放入 `components.<component>.<partition>.<name>`，
   例如 `components.R1.readout.mux`。可以用 `default_name`，或自己選未使用的名稱。
   最後呼叫 `context.reload`。

`errors` 為空表示 `content` 已是合法 Spec。範本可能要求本來有 Spec 預設值的欄位。例如 blank mux 的 `trig_offset` 必須補齊，否則 reload 會使用 Spec 預設值而不報錯。
`content` 中的 expression 已求成數字。要編輯既有條目或 module 的 `metadata`，直接修改檔案後 reload。

## Setup 工具

`recipe_guide(adapter)` 以明填的 adapter 名查詢 GUI `adapter.guide`，回傳 adapter 與 `guide: {markdown, resource_dir}`。Recipe 可以操作多個 adapter，工具不推測 recipe 到 adapter 的 mapping。Markdown 保留全文；resource_dir 是 GUI host 的絕對目錄字串，未宣告 guide 時是 null。Guide 中的圖片使用相對路徑，agent 需要時自行從該目錄讀取。工具不讀圖、不附圖；跨機 agent 可能無法存取這個路徑。

`device_setup(name, cfg)` 接受 partial Info patch。工具先讀 before snapshot，合併 before.info 與 caller patch，再送一次完整 `device.setup(name, cfg)` RPC。Before Info 有 value_unit 欄位且 patch 含 value 時，caller 必須明填 value_unit，不能借 before 的 unit。這項規則同樣適用於 FakeDevice。只改 output／rampstep 不需要 unit。欄位必填、extra、mode/unit 與 limits 由 RPC 的同一 Info model validator 拒絕，connected admission 由 GUI DeviceService 擁有。儀器名稱、flux 規則與單位由 caller 和裝置 owner 決定。校準量的定義與多儀器座標模型見 [analysis〈多 device flux 座標〉](../../analysis/README.md#多-device-flux-座標)。

換工作點時，從目標 point 的 `parameters.yaml` 取各元件的 `components.<name>.flux`，使用 `offset` 與帶號的 `period`。
離線腳本用 `from zcu_tools.analysis.flux import DevicePeriod, FluxFrame, solve_device_values`。
為各元件建立 `FluxFrame(offset, {device: DevicePeriod(period, unit), ...})`，其中 `unit` 是該 period 的校準單位。
以元件名為鍵組成 `frames` 與目標 Φ0 的 `targets`，再呼叫 `solve_device_values(frames, targets, device_names=..., fixed_values=...)`。
`device_names` 列出要解的儀器名，台數須等於目標數；其餘有 period 的儀器須在 `fixed_values` 明填不變的原生值。
若取值於 `device.snapshot` 的 `snapshot.info.value`，先確認該值使用校準單位。
解算不寫硬體。核對回傳的儀器值與單位後，逐台呼叫 `device_setup(name, cfg)`，在 `cfg` 傳入解出的 `value`；若 Info 有 `value_unit`，一併明填校準單位。

Raw RPC 以完整 cfg 非同步執行 setup。Caller 先讀 `device.snapshot`，修改完整 Info cfg，呼叫 `device.setup`，用 `wait(op)` 等待，再讀 snapshot。全部 model-required 欄位必須提供，default 欄位沿 Info constructor。YOKO mode 必填；raw RPC 可省略 value_unit，由 Info 依 mode 產生。這不取代固定工具對 value patch 的明填要求。

Device setup 保留 pre_read、start、wait、post_read、requested、before/after 與 native operation。Device requested 是 `{name, cfg}`，cfg 在 before-read 與合併完成前為 null，之後是完整候選，不保證 model 接受。Before.info 為 null 時不能合併，pre_read failed。Before 有 Info 則送一次 RPC，由 service 拒絕未連線裝置，回 start failed、完整 candidate、before facts 與 null after。Device 不做 verification；snapshot 有目標值不代表 operation finished。Native finished／failed／cancelled、driver error 與 unknown 原樣保留。Step completed 只表示該步成功。工具不重連、重送或回滾。Caller 用已知 op 的 wait 和完整 snapshot 接手。

### Device setup 的等待

`device_setup` 沒有 timeout 參數，最多等待 300 秒。逾時回 running 與已知 handle，不取消；caller 用 `wait(op)` 續等。需要短等時使用 raw RPC 與 caller 的 wait。等待期間可送其他呼叫，見 [Runtime 與回覆](#runtime-與回覆)。Client deadline 必須大於 300 秒並預留 transport/reply overhead。

## Context snapshot

使用 `rpc_call(method="context.snapshot", params={})` 讀已安裝的 capture；完整讀取不 materialize library assets。只需一個值時給 `params={"path":["point","components","Q1","freq"]}`；只需結構時給 `params={"summaries":true}`。兩個選項同傳時 path 優先。

路徑讀取只驗所選子樹，但仍須編碼完整 `target` 與 `aliases`，這兩根不在未選 sibling 的隔離範圍。壞值不轉成 null。四個根、路徑語法、摘要與完整回覆格式見 [Measure RPC〈Context snapshot〉](../../gui/app/measure/remote/README.md#context-snapshot)。

## 日常與細部操作

日常量測優先 recipe，既有資料分析使用共用分析工具。細部 setup、cfg、保存、writeback 及排查由 RPC 承接。日常／排查是使用指引，不是權限模式。`rpc_call` 接受 catalog 中全部 `rpc` 與 `tool` methods；tool 名稱只提示高層入口。GUI 仍驗證每次操作。公開 method 的參數、回覆及前置條件由 `rpc_describe` 提供。編輯 parameters、library 或 aliases 一律走[檔案讀寫流程](#point-檔案讀寫)，不從 cfg 編輯 RPC 寫入。

先用 `rpc_call(method="predictor.list_files")` 查當前 entry 的可用檔名，再交給 `predictor.info`、`predictor.predict` 或 `predictor.calibrate`。檔案列表、唯讀權限及檔案來源錯誤見 [Measure RPC〈Predictor sources〉](../../gui/app/measure/remote/README.md#predictor-sources)。列表不驗證檔案內容，不建立目錄或寫檔；其他 I/O 失敗保留診斷。

Predictor 透過 `rpc_call(method="predictor.predict"|"predictor.calibrate"|"predictor.info", params=...)` 查詢。每次恰填一個來源：`filename="fitted.json"` 讀 opened entry 的 v2 `predictors/fitted.json`，或以 inline `params={"model":"transmon","EJmax":20,"EC":0.25,"d":0.1}`（d 為 junction asymmetry）、`params={"model":"fluxonium","EJ":5,"EC":1,"EL":0.5}` 做獨立試算。能量用 GHz。filename 必須包含 `.json`，不接受 path、component 或 alias，也不需要選定工作點。Inline 不需要 entry。兩種來源都不讀 dialog/cache/component，也不讀硬體。

Inline predict／calibrate 必須另填頂層 `flux={"offset":0.25,"period":{"coil":-2,"bias":4},"unit":{"coil":"A","bias":"V"}}`。offset 用 Φ0；period 是帶號、非零的 native units／Φ0；unit 與 period 必須有相同儀器名稱。Filename 使用檔內 flux，另傳 flux 會拒絕，不提供 override。

`predictor.info` 固定回 `{model, params, missing, flux}`。省略或 null 的能量欄位保持未知，missing 只列能量／asymmetry 缺項。Filename 回檔內 flux。Inline 可不填 flux，此時回 null；有填則驗證後回傳，不建立數值模型。

Predict 另填 `device_values={"coil":-0.4,"bias":0.6}`，每台值使用 flux 中的 unit。此例的 reduced flux 為 `0.25 + (-0.4)/(-2) + 0.6/4 = 0.6 Φ0`。缺任何必要儀器都會報錯指名，不以 0 或 cache 值補上。Calibrate 收相同 device_values，另填量到的 frequency_mhz。兩者需要完整有效能量與 flux，可填 from_level/to_level，預設 0/1，頻率用 MHz。

Calibrate 回 `{offset_correction, frequency_mhz, clamped}`，不寫元件、dialog、來源檔案或硬體。offset_correction 用 Φ0，caller 將它加到目前 offset。兩種模型都選最小絕對 correction 的根。frequency_mhz 是實際達到的 MHz。不可達目標回全域最近頻率並標 clamped=true，同距時選最小絕對 correction。可達目標標 clamped=false。無效輸入仍拒絕，數值求解失敗不以 fallback 掩蓋。

filename 與 inline params 必須恰一個非 null。省略與 null 都視為未給。皆未給或皆給非 null 回 `invalid_params/invalid_predictor_source`。檔名／內容、讀取失敗與缺 entry 的回覆見上方〈Predictor sources〉。直接能量參數格式、物理值或儀器值無效回 `invalid_predictor_params`。Inline 缺 flux 回 `missing_predictor_flux`，flux 格式無效回 `invalid_predictor_flux`。Filename 另傳 flux 回 `invalid_predictor_source`。計算缺能量欄位回 `missing_predictor_params`，message 與 data.missing 列出缺項。工具沿 GUI 的 live catalog 描述與錯誤傳遞，不另建參數或寫回邏輯。沒有 target、load/set/clear 或 installed model；全域 status 不查 Predictor。

Raw RPC 不做 MCP 的結果聚合或 PNG 解碼。裝置 setup 的接續流程見 [Setup 工具](#setup-工具)。原生 Save 方法及 run ID、status、error 的解讀見 [Measure RPC〈Completion and provenance〉](../../gui/app/measure/remote/README.md#completion-and-provenance)。

## Tab cfg 協定

固定工具 `draft_read`、`draft_describe`、`draft_edit` 接受 `target={"kind":"tab","tab_id":"t3"}`。每次原樣轉送一個 GUI RPC，不補參數、不重試。其他目標見 [Workflow tools](#workflow-tools) 與[分析、互動與寫回](#分析互動與寫回)。完整輸入形狀、回覆欄位、錯誤路徑與 draft admission 見 [Measure RPC〈草稿讀寫〉](../../gui/app/measure/remote/README.md#草稿讀寫)。

- `draft_read(target, path=[])` 讀指定部位的輸入、普通葉值和驗證錯誤。省略路徑讀根；Run 前用根回覆核對整表 readiness，diagnostics 始終涵蓋整表。
- 先用 `draft_describe(target, [])` 讀根，再用回覆的子欄位路徑逐層查詢。描述 model-list 欄位時，`target.elements` 列原始索引與名稱，不受參與清單影響。
- `draft_edit(target, ops)` 按序執行 `{path,value}`、`{path,select}` 或 `{path,command}`。例如先對 `["pulse"]` 執行 `to_inline`，再寫 `["pulse","gain"]`。結構或來源錯誤不安裝任何前綴；一般無效值可留在草稿。只有 holder 可編輯；observer 與 busy tab 仍可讀取。

`select` 接受精確選項標籤或捕捉的 library key；可清空的 selector 可傳 null。
`command` 執行欄位列出的命令；`to_inline` 複製固定 library 來源，之後才能編輯原本唯讀的後代。
普通字串是 literal，表達式用 `{"expr": "text"}`，complex 用可逆 `__complex__` tag。部分更新 range 時只寫要改的葉欄位。

整表 diagnostics 取自 GUI 已接受的草稿，不含 Qt 還沒接受的文字。Seed 診斷的欄位與 `uncalibrated` 的 true／null 投影見 [Measure RPC〈Form commands〉](../../gui/app/measure/remote/README.md#form-commands)。補值不改寫初值來源，缺值也不代表未校準。
Refresh 和 Reset 依 GUI 規則先同步讀取已連線儀器。先結束正在占用硬體的操作；讀取失敗時，先處理訊息指名的儀器再重試。錯誤的 `reason`、覆寫、無包裝 input 及 logical values／errors 見 [Measure RPC〈Source refresh〉](../../gui/app/measure/remote/README.md#source-refresh)。

Open 與明確 Reset 各捕捉來源一次；Open 不做同步讀取。Recipe 建立或重用 tab 後都先 Reset 再編輯，Reset 失敗就不進到編輯。
Reset 的 aliases 是單次來源覆寫，不改全域 aliases 或保存 input。
Parameter read、cfg、edit 與 Run 沿用 capture，直到下一次明確 Refresh／Reset。
`tab.parameter_read` 與草稿工具不收 aliases。
`tab.run_start` 在焦點或 operation 效果前拒絕非空 aliases；
None 或 {} 使用目前顯示值。Run 只接受目前合法 Form values。
Load 只恢復 results 與分析來源，不回填 Form input；歷史 native cfg 另讀結果。

Recipe 欄位操作和 overrides 見下節與[共用輸入與自訂步驟](#共用輸入與自訂步驟)。

## Recipe 與 execution

### 執行 recipe 檔

`recipe_run(path, inputs={}, timeout=300)` 執行一個 recipe 檔。`path` 是絕對路徑，或相對於 MCP server 所在的 repo 根目錄。`inputs` 是該檔 Inputs class 的欄位。等待秒數放在頂層 `timeout`。共用的 recipe 在 [zcu_lab/recipes](../../../../zcu_lab/recipes/README.md)。選用前先讀檔：第一行是用途，Inputs 列欄位、單位和預設，async 函式是操作順序。

每次執行都從磁碟上的原始碼載入，不用 bytecode cache：

| 改了什麼 | 何時生效 |
| --- | --- |
| Recipe 檔，或它在檔案頂層 import 的任何 lab 模組 | 下一次 `recipe_run`；執行中的 recipe 不變 |
| 只在函式內 import、還沒載入過的 lab 模組 | 執行到那一行時，包含執行中的 recipe；所以 lab import 寫在檔案頂層 |
| GUI 裡的實驗定義 | 在 GUI 按 Reload；GUI 是另一個 process |
| `lib/` | 重啟 MCP server |

同時只執行一個 recipe。失敗時都還沒有送出 GUI 請求：

| 情況 | 回覆 |
| --- | --- |
| 已有 recipe 在執行 | 工具錯誤 `recipe_busy`，帶它的 execution ID；不讀檔 |
| 不是既有的 `.py` 檔 | 工具錯誤 `recipe_not_found`，帶解析後的路徑 |
| 語法錯誤、import 失敗，或 `DEFINITION` 不是 `@recipe` 宣告 | 工具錯誤 `recipe_load_failed`，帶原因與檔案；由某一行引發時帶行號 |
| `inputs` 不合 Inputs | Execution 以 `failed` 結束，附 `input_schema` |

前三種不建立 execution。檔案以可信的 Python 在 MCP process 執行，不是 sandbox。Recipe 的 `print` 寫到 server 的 stderr，不會出現在回覆；要給 agent 看的內容放進 Report。為何用路徑而不註冊工具，見 [ADR-0075〈用路徑執行 recipe〉](../../../../docs/adr/0075-agent-interface-layers.md#用路徑執行-recipe)。載入由 [`recipe_loader.load_recipe`](recipe_loader.py) 負責。

### 作者 API

`recipe_api.py` 是作者的公開入口。`@recipe(name, description)` 宣告
`async def (session: RecipeSession, inputs: Inputs) -> Report`，
Inputs 與 Report 是作者選擇的 `BaseModel`，可分別繼承 `RecipeInputs` 與 `RecipeReport`。
檔案把裝飾後的宣告指定給 `DEFINITION`。
框架推導 inputs schema，不另維護手寫 schema、SummaryParameter 或 SummaryEstimate 宣告。
Recipe inputs 只由 pydantic 驗證，不渲染 GUI Form。
Adapter tab 的 Form 仍由 GUI owner 產生與驗證。

`session.open_tab(adapter, target=..., reuse=...)` 開 tab 或驗證 reuse，再 Reset 捕捉來源。
target 是 alias 到 concrete target 的 mapping，例如 `{"qubit": inputs.target}`。
省略、KEEP 或 null 的 mapping 項目保留全域 alias，只對這次 Reset 生效。
reuse 是 idle matching tab ID；省略、KEEP 或 null 開新 tab。
Recipe 不自動選重用 tab，也不自動關閉 tab；關閉用 `tab_close`。

`tab.read_parameter(path, missing_ok=False)` 讀 tab 固定 Open／Reset 的參數，例如 `$qubit.freq`。
缺葉拋 `GuiRpcError(reason="parameter_missing")`；missing_ok 只放行這種缺值。
明確 null 回 None，來源故障與格式錯誤仍拋出。
`session.device_unit(name)` 讀裝置快取的 flux 單位，不讀硬體或更新快取。
它保留 owner 的 A、V、native 或 none 字串。

`tab.read(path)` 使用 dotted string，例如 `"tones.2.drive"`，回 detached `FormField`。
Structured value 保留 owner 的 `YamlValue` mapping，需要 model 時由作者 TypeAdapter 解碼。
Value_status 區分 available、missing、unavailable；available null 是有效觀察，不證明整份 cfg 有效。

寫入路徑是非空 dotted string，例如 `"tones.2.sweep.start"`。
十進位段是完整 list 的原始位置，不按名稱或 participants 順序重編。
空段、負索引與 tuple 寫入路徑會被拒絕。
`tab.set(path, value)` 原樣替換欄位，不選來源或執行 converter。
`tab.select(path, option)` 選 owner 的精確 option label 或 captured module key。
`"Inline"` 或 `"Inline: const"` 等選項沿 owner 的同名同型繼承政策切換。
`tab.command(path, "to_inline")` 複製固定來源並保留 child keys。Owner 在入口判斷 selector，已 inline 時成功、不改草稿，也不發通知。這不依賴 Inline 選項宣告 command；GUI 只在 ref 選項列出 Convert to inline。
未知、歧義、readonly、來源與 ref 祖先錯誤立即拋出，MCP 不重建 Form 內部資料。

set／select 收到 KEEP 就跳過 mutation。None 原樣交 Form，表示清空／關閉 nullable 欄位。
非 nullable selector 收 None 會被 owner 拒絕。
每次操作可保留結構合法但尚未完整的草稿。
`tab.check_ready()` 唯讀驗證完整 Form 與 lowered cfg，不 Run、不捕捉新來源。
無效時拋 `RecipeNeedsParameters`，保留全部 owner path 與 reason。
先前編輯不回滾，Run admission 仍會再次驗證。

可用 [Lab recipes 入口](../../../../zcu_lab/recipes/README.md)查 recipe 用途和作者契約。操作哪個 adapter 就以該 adapter 名呼叫 `recipe_guide`。

作者用 `await tab.run()`、`await tab.analyze("primary"|"post", result=T)`、
`await tab.ask_writeback()` 串接流程。
Run 回 `RunResult`，不自動保存。
Analyze 用 TypeAdapter 將 owner summary 驗證為 T，不補欄位或修資料，也不自動保存或 preview。
`interactive=True` 明確開啟互動交接，公開 `PendingAnalysis(tab, stage, op)`。
Status／wait 提前回 `status="interactive"`，GUI 完成同一 operation 後原 await 繼續，不建第二個 runner。

`ask_writeback(stage="primary")` 或 `ask_writeback(stage="post")` 只詢問指定階段目前的候選。
省略 stage 或傳 `None` 會詢問所有已分析階段的候選。
指定階段尚未完成分析時，helper 在讀取候選前向 recipe 作者拋出 `WritebackStageNotAnalyzedError`。
Recipe 可按任意順序多次呼叫 `ask_writeback`。空候選直接返回略過決定。
單 qubit 與 mux GE recipes 都在 Primary 分析後先詢問並處理該階段的寫回，再分析 Post 並詢問 Post 的寫回。

回答不寫入。同名的 Primary 與 Post 候選使用不同 ID。
題目給每個候選一個 ID。`answer_and_wait` 的 `answer.selections` 只列要採用的候選。
每筆填 `{id}` 沿用草稿、`{id,value}` 覆寫參數，或 `{id,edits}` 編輯 module。操作入口的挑選見 [run-measure-gui〈選擇 MCP 入口與 Tab〉](../../../../.agents/skills/run-measure-gui/SKILL.md#2-選擇-mcp-入口與-tab)。
`edits` 使用 `draft_edit` 的有序 ops 格式，路徑是 Spec 欄位，例如 `{"path":["waveform","length"],"value":0.25}`。
省略整筆候選可略過，整題略過用 `{accepted:false,selections:[]}`。明填 `value:null` 交 owner 驗證。
拒絕卻選了候選、重複 ID 或未知 ID 時，helper 拋出 `InvalidWritebackSelectionError`。
MCP `answer_and_wait` 回 `reason="invalid_input"`、`message` 與原 `pending_request_id`，caller 可用同一 request ID 重答。
這兩個錯誤由 [MCP 的 recipe writeback helper](recipe_writeback.py) 宣告。MCP 只使用 GUI remote 契約，不可匯入 `gui.expected_error`；producer 分工見 [ADR-0068〈事件與錯誤〉](../../../../docs/adr/0068-remote-transport.md#事件與錯誤)。

`question.evidence` 附 tab、Run ID、指定階段的 adapter 分析 `summary`、`invalid`、`presentation` 與 PNG 路徑。
Helper 提問前以分析 operation 及圖名向 GUI [取圖](../../gui/app/measure/remote/README.md#completion-and-provenance)，將 PNG 寫入該 execution 的暫存目錄。
首次交付同一題時附上 PNG，包含由 `status` 或 `connect` 帶出的題目。
後續查詢在等待期間仍回題目與路徑。Recipe 完成後仍可讀圖，MCP 關閉時清除。無圖時 `figures` 為空；取圖或寫暫存圖失敗走 [execution 的錯誤回覆](#runtime-與回覆)。
審查圖與正式保存的分界見 [ADR-0075〈Recipe 寫回審查圖〉](../../../../docs/adr/0075-agent-interface-layers.md#recipe-寫回審查圖)。

`tab.accept_writeback(decision.selections)` 把選取與覆寫交給 GUI owner，使用當下 draft 的值與目的地。
每次詢問都替換該 tab 的 proposal。作者只可接受最新 proposal 的候選。
不在最新 proposal 或重複的 ID 會在第一筆寫入前拋出 `InvalidWritebackSelectionError`。
要接受已不在最新 proposal 的候選，先重新詢問其 stage。
`tab.writeback_accept` 的 ID 與覆寫欄位、當前草稿預檢及各 pane 寫入順序見 [Measure RPC〈Captured writeback〉](../../gui/app/measure/remote/README.md#captured-writeback)與 [ADR-0075〈Captured writeback acceptance〉](../../../../docs/adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。MCP 如何回報部分成功、逾時與重查方法，見[分析、互動與寫回](#分析互動與寫回)。
`WritebackReceipt.items` 是 owner 確認成功 ID 對應的原捕捉候選，不是寫入值快照。
實際寫入值與目的地取 owner 當下 draft。Receipt 以 pane 與 owner item ID 關聯 confirmed items，不拿 alias 名稱比 concrete target。
Proposal、receipt 與 full details 的 structured mappings 各自分離，不共用 retained acceptance evidence。
以 selection 的 `value` 或 `edits` 指定覆寫。Proposal 的巢狀值與 owner 草稿各自獨立。
作者可檢查收據或呼叫 `receipt.raise_for_error()`，不可將 decision.accepted 當作寫入成功。
Full details 的 writeback_receipts 保留每次接受的確認項目與錯誤。寫回失敗離開 `save_on_exit()` 區塊時仍會保存。
`WritebackDestination.path` 是 owner 原樣的 opaque actual_path，
entry_name 與 point 是 preview 當下作用中的位置，不是固定來源或寫入授權。
Global 的 point 為 null，未開 entry 時兩欄皆為 null。Apply 重新取得作用中的文件組。

`tab.save()` 只同步呼叫一次 `tab.save_artifacts(artifacts="all")`，
保存 raw data、Labber 與已完成階段的 JSON／圖中還沒存的產物，每種輸出各一次。
全部已存時不寫檔，收據的 `outputs` 是空的。範圍見 [Measure artifacts〈保存狀態〉](../../gui/app/measure/artifacts/README.md#保存狀態)。
RPC 在 GUI owner 同步完成，沒有 Save operation 或 handle 要 await。
個別輸出失敗沿 owner report 回報，不阻止其他輸出。
Transport 失敗會傳遞錯誤，不宣稱任何未收到的 raw 收據。
寫回題的暫存圖由 `question.evidence.figures` 回報絕對路徑。

**規則。** 每次 Save 在對應 Run 的 `runs[].saves` 留一筆收據。收據的 `outputs` 依 owner report 的順序列出每個檔案，不另附依產物分組的 owner report。重複 Save 各留一筆。

**依據。** 使用者 2026-12-20 裁定，同一次 Save 的逐檔結果只用一種表示。Owner report 列的是同一批檔案，只多出分組標籤。收據歸屬見 [2026-12-04 的裁定](../../../../docs/discussions/2026-12-04-recipe-run-save-scope.md)。

`save_on_exit()` 收尾 Save 拋出的例外記入同一 Run 的 `save_errors`，即使作者接住區塊例外後照常回傳，仍可查到保存診斷。
Save 收據各自保留當次逐檔結果。
每個 output 的 status／error 才是保存結果，不能只看 run_id。重存與收據見[分析、互動與寫回](#分析互動與寫回)。
取得 Run 結果後，用 `with tab.save_on_exit():` 包住分析、寫回與回傳報告的程式碼。
區塊在進入時固定這次 Run，離開時同步嘗試保存一次。GUI 以 `result_superseded` 拒絕已被新結果取代的來源。
若 tab 尚無已受理的 Run，進入區塊會拋出 `RuntimeError`。
需要立即保存及檢查收據時，可另外呼叫 `tab.save()`。

### 共用輸入與自訂步驟

`RecipeInputs` 不宣告欄位。它在開 tab 前拒絕未知欄位、NaN 與 infinity。
實驗輸入使用 `T | None | Keep = KEEP` 宣告可省略欄位。JSON schema 不列 Keep 或 KEEP default。
省略保留 Form 值，null 清空或關閉可為空的欄位。

接受 Open／Reset 控制的 recipe 自己宣告 `target` 與 `reuse_tab_id`。這兩個欄位不編輯 Form。
單目標可用 `target: SingleTarget`。多角色 recipe 可定義自己的 target model，再把角色對照表交給 `open_tab`。
省略或 null 的角色沿用全域 alias。`reuse_tab_id: ReuseTabId` 指定同 adapter 的 idle tab；省略或 null 開新 tab。

需要最終編輯的 recipe 可宣告 `overrides: Overrides`。省略時是空列表，不接受 null。
每筆 `FieldEdit` 填非空的 logical `path` 陣列，例如 `["tones",2,"drive","waveform"]`。字串段寫欄位名，含點的名稱不拆開。整數段是完整清單的原始索引，從 0 起算。輸入驗證拒絕點字串路徑、空陣列、空白名稱、bool 與負索引。
另填下列其中一項操作。零項或多項在輸入驗證時拒絕。

- `value` 原樣交給 `tab.set`。可填原生 Form JSON，expression 用 `{"expr": "2 + 3"}`。Value 不選來源或轉換選項。
- `select` 交給 `tab.select`。可填精確選項標籤或 captured library key，null 清空可為空的 selector。
- `command` 交給 `tab.command`。填該欄位宣告的名稱，例如 `to_inline` 或 sweep 的轉換指令。

`apply_overrides` 從頭依序送出每筆操作，不去重。Owner 拒絕時，錯誤指出從 0 起算的序號與路徑陣列，例如 `overrides[1] (["drive", "gain"])`。
已完成的操作留在 tab，後續操作不執行。主體先設實驗值，套完 overrides 再檢查整份 Form：

```python
from zcu_tools.mcp.measure.recipe_api import (
    KEEP, Keep, Overrides, RecipeInputs, RecipeReport, RecipeSession,
    ReuseTabId, SingleTarget, recipe,
)


class PulseInputs(RecipeInputs):
    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    gain: float | None | Keep = KEEP


@recipe("synthetic_pulse", "Set a pulse gain and acquire the current form")
async def synthetic_pulse(session: RecipeSession, inputs: PulseInputs) -> RecipeReport:
    tab = session.open_tab(
        "synthetic", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id,
    )
    if not isinstance(inputs.gain, Keep):
        tab.command("pulse", "to_inline")
    tab.set("pulse.gain", inputs.gain)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()
    await tab.run()
    with tab.save_on_exit():
        return RecipeReport()
```

來源選擇、編輯、驗證與 Run 都由主體明寫。分析、問答、寫回與保存仍是各自獨立的操作。
明填 scalar 前直接 command to_inline，再 set。已 inline 時 command 不改值。
單 kind module 與巢狀 waveform 同規則，不以選 Inline 或固定 const 改掉原 family。
全部 scalar 省略時不切來源，來源故障不 fallback。
Center／span 必須成對提供或省略，缺一個就回 needs_parameters 指名另一欄。
不從現有 endpoints 或校準推算，null 原樣交 owner、不參與算術。

`RecipeReport` 提供 writeback_applied、analysis_failure、fit_quality 與 diagnostics。
作者填入 owner 的事實，基底不決定 fit 是否可接受，也不自動寫回。
`recipe_api.FitQuality` 與 `QualityIssue` 直接匯出 analysis owner 的同一型別。
取捨見 [2026-11-20〈Recipe 報告與執行進度〉](../../../../docs/discussions/2026-11-20-recipe-report-polish.md)，也可從[討論紀錄索引的 agent 介面](../../../../docs/discussions/INDEX.md#agent-介面)查到。
`await tab.analyze("primary", result=OwnerSummary)` 回傳的 result 使用 owner 型別，recipe 不另宣告鏡像。
`report_number(value)` 保留有限數的原始精度，None、NaN 與 infinity 轉為 None，不換單位或四捨五入。

### 取消與缺參

`cancel(op=...|execution=...|run_id=..., scope=..., expected=None)` 恰填一個 target。
Execution 指本地 recipe 或 standalone analysis，run_id 指 native workflow，op 指 GUI operation handle。
省略 scope 停整個目標，recipe／workflow 根分別可明填 recipe／workflow。細層選擇器用於 recipe、workflow 或仍在執行的 GUI Run handle。

| Scope | 效果 |
| --- | --- |
| acquire | 只停一次取得，交付 partial，同 Schedule 的下一次 acquire 正常。 |
| schedule | 停該 Schedule 及其後續 acquire，下一個 operation 正常。 |
| iteration | 跳過目前這一點。作者釋放本趟後，下一趟 iteration 正常。 |
| run | 停 operation。Recipe 限進行中的 tab.run，workflow 可停任何 operation。 |
| operation | 選本地 operation，包括 recipe analysis，不取消父 scope。 |

Recipe 的 run／schedule／acquire 在沒有進行中 tab.run 時回
`accepted=False, reason="no run in progress"`。Ask 不會被細層取消回答或關閉。
Iteration.cancelled 只退出目前 point，主 for 用 continue，point helper 用 return。
Point 在 try/finally 以同步 commit 保存一次 record，不在 finally await；根 ScriptCancelled 繼續向上傳播。

Status 的 live_paths 是所有存活葉的完整路徑 list[str]，說明目前跑到哪一步。
平常只有一項；同時有多個分支時，每個分支各一條，例如：

```json
{
  "live_paths": [
    "recipe:calibrate/operation#1/schedule#1/acquire#1",
    "recipe:calibrate/operation#1/schedule#2/acquire#1"
  ]
}
```

Selector 搜整棵存活子樹，支援 kind、kind#N、operation:<name> 與 live_paths 的完整路徑精確比對。
多筆命中回 accepted=False、reason="ambiguous"，candidates 列完整候選路徑。
同 parent 的同名 operation 用 operation:<name>#N 解歧。不同 parent 各有 acquire#1 時，
acquire#1 仍 ambiguous，改用完整路徑。不以最新 child 或 callable 反射選對象。
Name 由 caller 提供，非 None 時必須非空且不含 #、/、:。

`scope="acquire#3"` 與 `scope="acquire", expected=3` 等價，兩者同填須一致。
序號必須為正整數，bool 不算整數。Root 沒有序號。合法但未存活回 scope not active，
序號不符回 sequence mismatch，均不設 token；壞語法回 invalid_params。

GUI root 的序號可在下一 Run 重用。跨 Run 精確取消要用
`cancel(op=17, scope="acquire", expected=3)`，op 必須來自觀察到的 Run。
細層 op target 必須仍是目前 tab.run handle，舊 op 回 scope not active，不改打新 Run。
Generic cancel(op=17) 維持整個 script Stop 語意。

Ack 另帶 accepted、reason 與 candidates，不另報位置；要看位置就查 status。Workflow 的 ack 附整份 native status，所以仍有其中的 live_paths。
Accepted=True 表示 owner 已接受命令，不證明 operation 或 cleanup 已 drain，終局仍讀 wait/status。
GUI 單次 Run 的 `wait(op)` 回 [ADR-0066 定義的 Run 終局](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)，不因 Stop scope 改變。若收尾畫圖、輸出規劃或寫 acquired ledger 失敗但資料已發布，`wait(op)` 回 `failed`，附與 GUI 相同的首因和 Save 提示。用 `tab.snapshot.result_state.available` 查資料，不用 `failed` 或 `stop_requested` 推斷；core 拋錯或真正的發布失敗不產生新結果。停止旗標與存檔的 `completion` 見 [Run 證據](../../gui/app/measure/services/README.md#run-證據)。
Workflow 與 recipe 根停止仍交付 cancelled，不套用 GUI 單次 Run 的 terminal 規則。
Workflow 根取消且 expected=None 時，Stop owner lock 先寫 StopRequested／manifest 並 latch，再由 host.cancel 原子設 root，持久化不進 control callback。
這個分支的 accepted ack 表示 owner 已接受並記錄 Stop；host 若仍活則同時設 token。
Host 已退出但 owner 尚未 finalization 時，接受 Stop 仍可使終態為 cancelled。
其他 selector 直接由 host 核對。Terminal workflow 對合法 scope 回 scope not active，錯誤語法仍回 invalid_params。

根 recipe／workflow 取消在下一個 await 丟共用 ScriptCancelled，普通 Exception 子類，
不是 asyncio.CancelledError。進行中的 Run 先合作 drain、保留 run_id／stop_requested，再讓 await raise。
Recipe 在 `await tab.run()` 返回後進入 `save_on_exit()`，離開區塊時由同一 worker 同步保存固定的 Run。
若根取消發生在 Run await，已取得的資料留在 tab，由 agent 決定是否另存。
Recipe 終態為 `RecipeOutcome(status="cancelled", report=None, runs=[...])`。
ScriptCancelled 不記入 error，真實 owner、作者或 cleanup 例外仍保留診斷。
Standalone analysis 取消會停止後續接續；未登記的 cancel(op) 仍走直接 GUI operation hook。
取消不重寫已發布的終態 execution 結果。
Completed 不代表所有輸出已保存。

Analyze 回傳就發布結果。Analyze、record 或 writeback 拋錯時，recipe 向作者 raise，
保留 operation 的原始錯誤訊息，不辨識例外型別。
作者可自行接住錯誤，選擇保存、跳過、重試或停止。
成功 result 按作者提供的 T 驗證，缺欄位與型別不合仍 raise。

`RecipeNeedsParameters` 使 execution 終態為 `needs_parameters` 並釋放 admission。
摘要與完整 `status` 都回 `execution`、具名 `missing` 路徑和當時的 `runs`；完整 `status` 的 `outcome` 為 null。
如果下一次 Run 缺參，先前 Run 的保存收據和收尾錯誤仍在各自的 Run 下。
Cfg preflight 額外回 `parameter_errors: [{path, message}]`，保留 owner 的全部 typed paths 與理由，包含未參與的 tone。
有作者說明的必填空白 errors message 包含欄位與父欄位的 label、unit 及 description。
回覆時分開報告 readout slot found 與 form valid：slot lookup 只證明來源存在，`status.ready.can_run` 只檢查環境就緒；目標表單是否有效要另讀 `draft_read` 根回覆的 `errors`，recipe preflight 則讀 `parameter_errors`，不新增重複的 readiness 欄位。
Missing 的可讀路徑如 `tones[5].sweep.stop`，parameter_errors 的同一路徑為 `["tones", 5, "sweep", "stop"]`。
`await tab.run()` 也先讀完整 Form errors，有錯就回 needs_parameters，不送 run_start。
RecipeOutcome 仍只有 completed／failed／cancelled，不把缺參包成失敗。

### Runtime 與回覆

`script_recipe_execution.py` 使用 production `experiment.script_host.ScriptHost`。
Recipe 的本地樹與 GUI Run 樹分屬兩個 process。Schedule／acquire 經
`operation.cancel_scope` 以目前 tab.run 的 operation handle 代理，GUI 原子核對自己的樹。
Status 每次用 `operation.status_scope` 取得尾段，接在本地 path 後，不重列 GUI run root。
拒絕回覆的 accepted/reason 保留 GUI 事實。Status 的 live_paths 與拒絕回覆的 candidates 使用相同合成規則。
這不是跨 process 原子快照，晚到請求靠 handle 與序號拒絕，不取消下一個 Run。
GUI `result_state.stop_requested` 表示前端在這次 Run 發出過 Stop 或成功的 selector cancel。
只取消 acquire 子層也記 true，core 自己設 stop 不記。這一欄不判定資料是否完整。
Recipe RunResult 與 RecipeRun 交付同名欄位，即使沒有 native metadata 也保留。
GUI 依 [ADR-0066 的 Run 終局](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)發布結果並回報；Stop 後 core 拋錯仍為 `failed`，保留原錯。
握手的版本規則見 [Measure RPC〈Wire contract〉](../../gui/app/measure/remote/README.md#wire-contract)。
`recipe_runtime.py` 擁有 GUI binding、wire 解碼、合作取消與 operation source；
Run 失敗時，runtime 補查與當次原生 operation ID 相符的 tab snapshot；補查失敗仍以原取數錯誤為準。
`recipe_host.py` 組合 scheduler、runtime 與 author session。
`recipe_execution.py` 管理 recipe 檔的載入時機、單一 recipe admission 與 execution 查詢。
Recipe 不建隱式 iteration，路徑直接由 recipe:<name> 掛 operation#N。

Host 控制序列、合作 drain、顯式 Scope 和 `control(fn)` callback 契約見 [experiment〈Shared async script host〉](../../experiment/README.md#shared-async-script-host)和 [ADR-0095〈Async 協作與控制命令〉](../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。Acknowledgement 不是 operation drain 的證明。
GUI Run／Analyze 的終局失敗在 recipe 中是帶原診斷的 `GuiRpcError(reason="operation_failed")`，不重建 GUI 的例外型別，也不把 stop token 當成錯誤通道。

`recipe_run`、`answer_and_wait` 與 recipe 的 `tab_interact` 的 `done` 都接受頂層
`timeout`，單位為秒，範圍為 0 至 300，預設 300。
工具先確認啟動、答覆送達或 GUI 接受 `done`，再等下個問題、互動分析或終態。
`timeout=0` 在確認後立即回當前狀態。等待期滿時保留同一 execution，背景流程繼續。
用 `wait(execution=...)` 接續觀察，下次呼叫的等待時間可另外設定。
Client deadline 需涵蓋命令確認、等待及傳輸回覆。等待期間可送其他呼叫，見 [Runtime 與回覆](#runtime-與回覆)。

`answer_and_wait(execution, request_id, answer, timeout=300)` 必須帶目前問題的 request id，
answer 符合 pending question 的 Answer schema 與 evidence 規則。
錯誤、遲到、重複答案回 accepted／reason／pending_request_id，
不消耗問題、不記 answered。
問題沒有自動預設回答或 timeout。等答覆時 status 是 waiting。
Answer 後同一作者 coroutine 繼續一次，根 Stop 可中斷等待。

Recipe 的進度與終態回覆都有 `recipe`（`@recipe` 的 name）與 `path`（執行檔的絕對路徑）；取消回條不帶這兩欄，只用 execution ID 指出對象。Terminal recipe summary 另回 execution／status／report／runs。Status 另帶 live_paths。
Failed 摘要另帶 `failure: {phase, reason}`。Full detail 改看 `error`，它有 `phase`、`message` 與例外 `type`。Full detail 的 `outcome` 在完成、取消或失敗後是 `{report, runs}`，其他狀態為 null；狀態只看頂層 `status`。
Phase 在失敗動作處記錄：作者／Run／開 tab 為 operation，分析結果讀取與解碼為 result_read，
Save 為 image_save，preview 為 figure_read，writeback 候選讀取為 writeback_read。
Post 的 `result_read` 失敗另附 `recovery`，保留 owner 的唯讀 RPC、原生參數、stage 與當時 MCP `op`。
先用 `tab.snapshot` 核對 `post_analysis_state.source_operation_id` 與 `recovery.params.operation_id`。
相符後以 `rpc_call(method=recovery.rpc, params=recovery.params)` 讀回，不重跑分析。
不相符表示結果已被替換，回報 superseded，不取用新結果代替舊結果。
即使 snapshot 後發生替換，source-bound RPC 仍以 `result_superseded` 拒絕。
Reason 取自例外訊息。Recipe 的 Run 等待收到 `failed` 時，以 `operation_failed` 傳出 GUI 的訊息，不因資料保留就自動 Save。作者顯式呼叫 Save 或使用 `save_on_exit()` 是另一件事。若一般例外離開 `save_on_exit()` 區塊且收尾 Save 也拋錯，
原例外繼續傳出，failed 回覆保留原 phase 並列出兩項診斷。
根取消時若收尾 Save 拋錯，從摘要的 `runs[].save_errors` 或完整 `status` 的 `outcome.runs[].save_errors` 查詢。
完整 `status` 的 `error` 保留主錯誤。當收尾 Save 例外成為主錯誤時，`error.phase` 為 `image_save`。
Report 由作者定義，runs 記每次 Run 的 tab、adapter、run_id、operation status、
stop_requested、Save 收據與收尾錯誤。`stop_requested` 記錄停止請求，資料完整性以實際結果為準。
非終態另帶 execution 與明確的 pending question／analysis。
`status(execution, detail="full")` 保留 Run 前的 `conditions`（`draft_describe(target, [])` 的回覆，`input` 無生成包裝層）、
各 stage 的 owner-native summary／invalid、最後明確捕捉的 writeback proposal、各次 writeback_receipts 與 error。
Scalar、uncertainty、unit 與元素 identity 都沿 owner summary，不重算或套 reporting 宣告。
Status 的 live_paths 會讀 GUI 當前 scope，其餘 captured detail 不重讀 GUI，也不自動存檔。

全域 status 的 entry 是 null 或 GUI entry.info 的 name、result_path、database_path，
只讀 metadata，不建立 context observation。
`status()` 的 `soc` 只回 `{connected: bool}`，不呼叫 `soc.info`。
需要板子描述或 QICK cfg 時，用 `rpc_call` 呼叫 [`soc.info`](../../gui/app/measure/remote/README.md#soc-replies)。
`ready.can_run` 只表示環境 readiness。它檢查 entry、active context、SoC 與至少一張 tab 是否存在，缺項列在 `ready.missing`。未 open entry 時 missing 包含 `entry`。它不驗證任何 tab 的表單，也不保證 holder、busy 或硬體 guard 會允許 Run。

即使 `ready.can_run=true` 且 `ready.missing=[]`，表單仍可能缺必填值。Run 前用 `draft_read(target)` 讀完整錯誤，再用 `draft_describe` 查欄位能力。環境 readiness 不能代替表單驗證。
整表與逐 tone 診斷見 [Tab cfg 協定](#tab-cfg-協定)。

全域 [`status()`](tools_operation.py) 的 `running` 列 GUI registry 的全部 live operations，沿用 [`operation.active` 的欄位](../../gui/app/measure/remote/README.md#operation-lifecycle)，只將 `op` 映射成 MCP handle。`tabs` 列 tab、adapter 名及是否正在 Run；`executions` 只列本 MCP session 的非終態 execution，包含 recipe 和 standalone analysis，不列其他 MCP session 的 recipe。
`terminal_count` 計算所有本地終態 execution，包含 standalone analysis。
`recent_terminal_executions` 只列最近 10 筆終態 recipe，依 finished_at 新至舊排列。
每筆含 execution、recipe、status、finished_at；finished_at 是發布終態的 UTC ISO-8601 時間，
包含 completed、failed、cancelled 與 needs_parameters。索引不含 standalone analysis。
超出最近 10 筆的 recipe 仍可用 `status(execution, detail="full")` 按 ID 查詢。
[Standalone analysis 摘要](execution_reply.py)的 `steps`、`analysis` 與 `writeback.stages` 只列當次執行的 stage。`run_id` 取當次捕捉的 Save report；沒有 report 時為 null，不能用它判斷是否發布分析或保存成功。
以 `wait(op=...)` 等待已知的 GUI operation handle。可從 `running` 取得 handle；終局已交付時，只要 GUI 還保留該 handle 就可查結果。`wait(execution=...)` 等本地後續處理與當次 image 交付。活著的 GUI operation 沒有取消 hook 時，`cancel(op=...)` 回 `not_cancellable`。
Recipe 正在 Run 取數時，`status(execution)` 讀取 GUI 的 `progress` bars，`wait(execution)` 使用同一 Run 最近一次由 status 取得的進度。
若有 ETA，`eta_s` 取各 bar 的最大秒數。當前 Run 尚無進度快照或取數已結束時，省略兩欄。
`wait.timeout` 單位為秒，範圍 0–300，預設 60。逾時回目前狀態，不取消工作。

會等待的工具是 `wait`、`recipe_run`、`answer_and_wait`、`tab_analyze`、`tab_interact` 的 `done` 和 `device_setup`。
Server 依收到的順序做完每個呼叫的動作，等待的部分不擋住後面的呼叫，所以回覆可能不照送出順序。
平行送出的呼叫不等前一個結束，例如和 `wait` 一起送的 `tab_analyze` 會在 Run 結束前送達而被拒絕。後一步需要前一步的結果時，收到回覆後再送。
Client 關閉 stdin 時，server 先關閉 session，還在等的呼叫隨即回 `session_closed` 或取消結果，不等到期限。
等待不佔 GUI 連線的理由見 [ADR-0068〈Method 與一致性〉](../../../../docs/adr/0068-remote-transport.md#method-與一致性)。

Execution ID 是 session-local，不是持久恢復機制；query 不建立新的寫回授權。

### 作者 await 邊界

Lab 作者的 await 邊界與檢查入口見 [recipe 作者契約](../../../../zcu_lab/recipes/README.md#作者可呼叫的操作)。

## Workflow tools

[Workflow 工具](tools_workflow.py)在同一 measure MCP session，透過 `workflow_answer` 回答 workflow 的問題。
所有命令都不以 GUI toggle 或目前選中的 tab 作為 target，沒有 workflow 模式切換 RPC。
名稱必須明填，不預選實驗室 workflow。GUI 掛載新開的 owner 時會選中新 tab，並切到 Workflow 模式。

| 工具 | 輸入與結果 |
| --- | --- |
| `workflow_open` | `name`，回新 tab，內容和 `workflow_status` 列的 tab 相同，可同名多開。 |
| `workflow_close` | `tab_id`，回 `tab_id/closed`。Busy 回 false，不替 caller Stop。 |
| `workflow_status` | 可選 `run_id`。明填回 native status 與 tab 識別，省略/null 回 names 與全部 opened tabs。 |
| `workflow_start` | `tab_id/run_id`，可選 `plan/tunables` batches。`run_id` 為 32 個小寫十六進位字元。回 pending `handle`，不是 native run 已放行的證明；用 `wait(op=handle)` 觀察終局。 |
| `workflow_stop` | 明填 native `run_id`。Stop 取消整條 workflow，等 terminal delivery。 |
| `cancel` | 明填 `run_id`，可選 scope 與 expected，經 `workflow.cancel` 核對 native scope，不另建 workflow execution。 |
| `draft_read` | Workflow target 加可選 logical `path`；省略讀根，回 authored input、普通葉值與 Form 錯誤。 |
| `draft_describe` | Workflow target 加 logical `path`；`[]` 是根。回該欄位與直接子欄位的描述，以及同次讀取的局部值。 |
| `draft_edit` | Workflow target 加有序 `ops`。回 `changed/errors`；不提交 native tunables。 |
| `workflow_tunables` | `run_id/batch`，經 owner Apply，回 native revision/values。空 batch 提交當前 draft。 |
| `workflow_records` | `run_id` 與可選 `since=0`，回 commit_seq 嚴格大於 since 的 native records。 |
| `workflow_figures` | `run_id`，只回 names，不 render。 |
| `workflow_figure` | `run_id/name`，回識別與 validated PNG image content，text 不保留 base64。 |
| `workflow_answer` | `run_id/request_id/answer`，request_id 必須是原題 `pending_question.request_id`，answer 符合其 answer_schema。回 Start 的同一 pending handle，不宣稱已完成。 |

Workflow target 是 `{"kind":"workflow","tab_id":"workflow-1","form":"plan"}`，
`form` 也可選 `"tunables"`。Start、Apply 與 `draft_edit` 使用同一套 ops。
每筆是 `{path, value}`、`{path, select}` 或 `{path, command}`。
路徑是欄位名與原始清單索引，不含生成的包裝層。
例如先用 `{"path":["readout"],"command":"to_inline"}` 複製固定來源的引用，
再用 `{"path":["readout","freq"],"value":6000}` 修改 inline 欄位。
MCP 不計算 defaults，也不另建 Engine、run registry 或 holder 規則。
生成表單的顯示單位與群組提示見 [form adapter 的 `Display` 投影](../../gui/form_adapter/README.md#依賴方向)。

Start 的 `plan` 與 `tunables` 各自判定。省略或傳 null 使用當前 GUI 草稿。
明填 batch（含 `[]`）則套用到 owner 當次捕捉來源後產生的預設值。
Tunables Apply 的 ops 套用到當前草稿，`[]` 直接提交當前草稿。
執行中不能改 plan，但仍可編輯 tunables；要更新 native revision，另呼叫 `workflow_tunables`。

工具表是固定手寫，沿 live catalog 的 timeout、權限及 session operation mapping。
錯誤保留 code/message/reason/data，不重試、不回滾。Observer 可讀取草稿與 native 狀態，
mutation 仍受 holder、busy 與[硬體 gate 的 Run／workflow 互斥](../../../../docs/adr/0062-experiment-workflow.md#一個-run-的-operation)限制。Terminal records/figures 可繼續讀取。
答題先用 `workflow_status` 取 `pending_question.request_id` 和 `answer_schema`。錯 ID 或無 pending 問題、錯欄位都不消耗問題。錯誤和重答所需的 pending ID 見 [Measure RPC〈Workflow namespace〉](../../gui/app/measure/remote/README.md#workflow-namespace)。

`last_exchange` 何時有值與各欄意義見 [Measure RPC〈Workflow namespace〉](../../gui/app/measure/remote/README.md#workflow-namespace)。Ask／Answer 不另開 worker，工作在終局前保留 workflow lease；根 Stop 不用 None 代替答案，見 [ADR-0095〈Async 協作與控制命令〉](../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。

Figures 與 GUI pane 使用相同投影。Workflow 圖名維持 `<name>`，目前 operation 圖名為 `operation/<name>`。新 attempt 整組替換 operation 圖，terminal 保留最新一組。Workflow 層登記圖名時拒絕 `operation/` 前綴。

Records 按 `commit_seq` 查。配置目錄順序不等於 commit 順序；持久內容不代表已存齊作者的原始資料。原生欄位及裝置證據所在見 [Measure RPC〈Workflow namespace〉](../../gui/app/measure/remote/README.md#workflow-namespace)與[〈Workflow operation facts〉](../../gui/app/measure/remote/README.md#workflow-operation-facts)。作者的 `Completed.facts`、iteration 和 attempt 的意義見 [Workflow〈Facts 與讀取〉](../../experiment/workflows/README.md#facts-與讀取)。
Running 或 waiting 都可 Apply；revision 在下一次 tun.current 讀取生效，不追改當前
operation 的 cfg。每個 operation 只呼叫一次，合作停止的回傳值直接交給作者。
Status 仍用公開讀取／polling，不新增 lifecycle subscribe。

## 分析、互動與寫回

[`tab_analyze(tab, stage="primary", params={}, timeout=60)`](tools_run_analyze.py) 在既有 Run／Load 上起一次分析，無 recipe 身分。`stage` 可選 `"post"`；`params` 是具名分析參數，省略則保留當前值。它不補存 raw。當次捕捉的 `raw_data` 不隨後續 status 重查；ID 與 saved 的意義見 [Measure RPC〈Completion and provenance〉](../../gui/app/measure/remote/README.md#completion-and-provenance)。

`presentation` 的來源、圖名、pane 替換與 Primary 摘要文字見 [Measure RPC〈Analysis presentation〉](../../gui/app/measure/remote/README.md#analysis-presentation)。Standalone summary 放在 `analysis.<stage>.presentation`，full 放在 `result.presentation`；recipe full 放在 `details[].analyses[].presentation`。
需要比較模型時，先另存舊圖或保留當次 MCP image，再提交新分析。Mux qubit summary 保留完整原始位置與 Q 名，例如 Q3／Q5 專掃仍為 `position=2,name=Q3` 與 `position=4,name=Q5`，不把參與順序重編成 0／1。圖名由實驗定義，framework 不從名字推測元素。

Standalone analysis execution 等原 GUI operation 完成，讀結果、保存 analysis artifacts，
再以原 opaque operation 讀一次 writeback preview。
`tab_analyze` 等這些步驟都完成才回，結果、圖與寫回清單在同一個回覆。`timeout` 範圍 0–300 秒，預設 60；逾時回目前狀態，工作繼續，用 `wait(execution=...)` 接續。Interactive 分析一可操作就回，不等 `done`。
沒有圖也讀候選，Read 失敗保留已有 result、當次 Save report 與 image，回 writeback_read error。
來源 superseded 不改讀新 pane，不 retry。
Standalone 與 recipe 都採 Post start receipt 的 `result_read_timeout_seconds`，缺欄才用 5 秒。GUI receipt 和 handler 的 60 秒上限見 [Measure RPC〈Completion and provenance〉](../../gui/app/measure/remote/README.md#completion-and-provenance)。
Post 結果讀取失敗時，execution 回覆保留同一份 `recovery`；依上方 Runtime 的 snapshot 與 source-bound RPC 步驟讀回。
這個自動保存是 standalone 工具契約。Recipe 作者用 `save_on_exit()` 收尾，或直接呼叫 `tab.save()`。

`RecipeTab.analyze(stage, result=T, updates=...)` 接受 `Mapping[str, YamlValue | Keep]`。
Recipe 直接傳 dict，例如 `updates={"dual_exp": inputs.dual_exp, "skip": inputs.skip}`。
Key 是 adapter 的具名分析參數，value 使用該欄位的原生單位，不求值 Form Expr 或換算單位。
RecipeTab 送 owner 前略過 KEEP 項，明填 null 原樣傳給 owner。
省略、空 mapping 或全 KEEP 都保留 owner 參數。
Owner 在同一個 tracked Primary／Post operation 驗證並套用更新，不先開另一個分析 operation。
`interactive=True` 仍交付 PendingAnalysis，由 `tab_interact` 的 done 完成原 operation，恢復原 recipe await。
`answer_and_wait` 將回答交給明確提出問題的 recipe，由 recipe 決定後續動作。
未知參數、型別不符與 owner admission 錯誤直接回報，不重試。

`tab_interact(tab, payload?, timeout?)` 不帶 payload 時讀 committed state、commands、info、preview_active 與圖，
不改焦點。帶 `{"command": ..., "args": ...}` 時，從 committed state 的 commands 選動作，GUI 驗證後跟隨 Analysis pane。
`done` 由原 operation 的 owner 接著處理。它接受頂層 `timeout`，recipe 預設 300 秒，
standalone analysis 預設 60 秒。GUI 確認後，當前互動從待辦移除，並在等待期限內回傳下一個交接或終態。
純讀與 command 都要求 holder，owner-loop commit 依序生效，沒有自動 retry。
純讀回傳 PNG 不會發布原生 frame。互動畫布的座標契約見
[Measure：Figure presentation](../../gui/app/measure/README.md#figure-presentation)。
提交與事件邊界見 [ADR-0067〈Adapter capability 與事件〉](../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)。

GUI 將 analysis summary 的非有限數字投影為 null，以 invalid 記路徑與原因。
MCP 保留同一份 owner-native summary，不重算 fit_quality、不套 recipe 的 summary 宣告，
也不設定寫回門檻。
有限 fit、不可估的 uncertainty 與 warning 可以同時保留。
缺值與明確 null 不互相替代，artifact 保存失敗也不抹掉已知分析結果。
Recipe 的 typed T 驗證不會補資料或更改這份 owner summary。

`apply_writeback(tab, items=None, stage=None)` 按當前 preview 的穩定 target_name 選項目。
`stage="primary"` 或 `"post"` 只讀寫該 stage，另一 stage 列為 skipped。
省略或 null 讀寫兩個 stage。同 target 跨 stage 時仍回 ambiguous，訊息列出可選 stage。
Arb 資產提案的 kind 是 `arb_asset`；以資產 key 選取，不能改 key 或樣本。
Preview 只送 `sample_count`、`duration_us`、`peak_abs` 摘要，收據的 `after` 回提交狀態、樣本數與微秒長度。

**Arb 引用。** Apply 不檢查 module 引用的 arb key，也不要求同批選資產。使用前要先有該資產；key 在解析波形時才檢查。理由見 [ADR-0008〈Arb 引用只在解析波形時檢查〉](../../../../docs/adr/0008-cfg-editor-session.md#arb-引用只在解析波形時檢查)。

Record proposal 的 kind 是 `record`，ID 是 `record-<n>`，逐目的地清單使用 `written.records`。
Record JSON 由 adapter 組裝，框架只補 provenance 信封。
items 省略或 null 寫所選 stage 的全部項目，[] 寫零項，不看 GUI 勾選，也不回答 recipe。
工具先讀所選 stage 的結果與 preview，再拒絕未知、重複或所選範圍內的同名，
全部通過後才以當前 session ID 寫入。
Primary 先於 Post，首錯停止，不 retry 或 rollback。
收據只列 GUI-confirmed completed，保留 skipped、failed stage、
not_started 與失敗 stage 的不確定性。
每個實際提交的 pane 都先向 owner 取得一次性 ID。`submissions` 以 primary／post 對應 ID，
`submission_id` 是最後嘗試的 pane，`recovery` 帶 `tab.writeback_receipt` 與精確 query params。
寫入逾時時 status 是 unknown，保留 `failed_stage_may_have_partial_writes`，
並要求先查狀態，再決定是否重送。不能把 handler 逾時當成寫入失敗。
查詢回完成列的 item ID、實際值、concrete target 與固定 entry_name／point。
Receipt 只保留在 GUI 生命週期內，查詢不重新讀取當前 draft 或目的地。
Recipe `accept_writeback` 的 receipt 也保留 submission_id／recovery，逾時回 unknown。
它的 items 仍是 confirmed IDs 對應的原捕捉候選，不取代 owner 的實際值 receipt。

Recipe 的 captured 問答與這個當前 draft 工具不同。
Recipe 呼叫 `accept_writeback(selections)` 時，才將已捕捉候選的 IDs 及覆寫一次交給 owner。
回答本身不授權寫入。
Destination.path 保留 owner actual_path，entry_name 與 point 只報 preview 當下位置。
原生 preview 和 receipt 的位置欄位見 [Measure RPC〈Captured writeback〉](../../gui/app/measure/remote/README.md#captured-writeback)。未開 entry 仍可預覽合法 draft，此時 current 為 null。Apply 重新選當下作用中文件組，未開 entry 的非空寫入以 no_context 拒絕。缺歷史來源不擋不依賴該來源的提案，見 [ADR-0008〈Writeback proposal 與提交〉](../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。
Recipe 型別與 execution 投影沿用這些欄位，固定來源與 opaque path 不變。
元素 index／name 由 lab owner 明確提供，framework 不從 row offset 或 participants 猜 identity。
Full 查詢保留原生候選與目的地，不把 preview 當成授權。

Standalone 分析的 `artifacts` 保留全部 members、路徑、format、status 與 error。Recipe 的逐檔結果見 [Recipe 與 execution](#recipe-與-execution)。
Reserved 不代表已保存，run_id 存在也不代表任一輸出成功。
指名產物重存同一 run 會覆寫 native 成員，Labber 另產新檔。`artifacts="all"` 略過已存的產物。
查詢不 stat 檔案、不補存，也不累積跨次成功路徑。
Standalone 分析的當次回覆可附記憶體中的 MCP image content。Standalone `status` 回傳已捕捉的摘要與收據。
之後用 `tab.get_figure` 讀 GUI 當下圖。Recipe 寫回題的首次交付（包含由 `status` 首次收到）則附審查圖與暫存路徑，見 [Recipe 與 Execution](#recipe-與-execution)。

用 `draft_read`、`draft_describe` 或 `draft_edit` 讀寫尚未提交的候選。指定
`target={"kind":"writeback","tab_id":"t3","pane":"analysis","id":"ml-1"}`。
Pane 可為 `analysis` 或 `post_analysis`，ID 取自該 pane 的 preview。
Module 用不含表單包裝層的 Spec 路徑，例如 `["waveform","length"]`。
參數的唯一路徑是 `[]`，只接收 `value`。Record 與 arb 資產只能讀。
同次提交候選和覆寫時，`tab.writeback_write` 與 `tab.writeback_accept` 的 module `edits` 也接收 `draft_edit` 的 `{path,value}`、`{path,select}` 或 `{path,command}` 操作。目的地參照不變。
參數、Library 與 aliases 的日常操作依上方「Point 檔案讀寫」直接讀檔、編輯並 reload。
`value.list`／`value.read` 仍可經 `rpc_call` 查詢已註冊的值來源，不開 Inspect、不切頁，也不改既有 Form／Run 的 capture。
GUI 在每次 dispatch 檢查 holder、source 與 readiness，preview 不取代這些檢查。

## 傳輸與關閉

Measure MCP server 啟動 stdio loop 時，透過[共用 logging helper](../../utils/README.md#session-logging)
設定 `logs/mcp/measure/` 下的 session log。此檔收錄 `zcu_tools.gui` 與 `zcu_tools.mcp`
及其子 logger 的 DEBUG 以上訊息，也收錄傳到 root 的其他 WARNING 以上訊息與 Python warnings。
Logger 不寫 stdout，tool call log 維持獨立。

Frame 上限及 oversized request／response 的不同後果見 [GUI 共用 transport](../../gui/README.md#remote-response-delivery-remote)。超大 response 的 `message_too_large` 不證明 mutation 未執行；不要用舊 handle 跨連線等。

`tab_close` 只檢查該 tab 的 live operations 與未保存的量測資料；RPC `app.shutdown` 檢查整個 GUI。`discard_unsaved` 不能略過 `busy`。Shutdown 回覆的 `shutting_down` 與 PID 表示已接受正常關閉要求，不保證程序已退出；RPC 不等 process exit、不強制終止。見 [GUI 的關閉放行與收據](../../gui/app/measure/remote/README.md#shutdown-receipt)。

MCP server 結束時斷線並加入其 workers。它不關閉 GUI，也不保證停止硬體。MCP 不訂閱或佇列 GUI events；完成情況透過 snapshots、operation wait 與 execution 讀取。

## 驗證

`tests/mcp/measure/` 經 public tools/session 與 recording transport 驗證 recipe、分析、catalog、連線、holder admission 與 operation。GUI remote/service 測試驗證 socket 與 GUI-origin 路徑。離線選集只用 fake/mock，不啟動真儀器；fixture 與測試歸屬見 [測試 README](../../../../tests/README.md)。

## 跨模組契約

- [ADR-0065〈固定來源與 Form library key〉](../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)：表單來源何時重新捕捉。
- [ADR-0066〈取消與互動〉](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)與 [ADR-0095〈路徑、選擇器與跨 process 投影〉](../../../../docs/adr/0095-workflow-recipe-cooperation.md#路徑選擇器與跨-process-投影)：GUI 終局與腳本取消的分界。
- [ADR-0067〈Adapter capability 與事件〉](../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)：分析互動由 GUI owner 提交。
- [ADR-0075〈四層〉](../../../../docs/adr/0075-agent-interface-layers.md#四層)：agent、recipe、GUI 草稿與持久文件的接口。
