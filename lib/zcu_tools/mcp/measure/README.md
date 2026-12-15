# `zcu_tools/mcp/measure/`

**讀者：** agent、framework-dev。查閱量測 MCP 的啟動、表單、operation 與寫回契約。

Measure MCP 透過 GUI 的 loopback remote socket 操作同一份 GUI 狀態。GUI core 不 import MCP。GUI `RemoteMethodEntry` 擁有 wire schema、exposure、readonly 與 operation policy。MCP 每次連線讀取 live `rpc.catalog`，不複製 policy 表，也不依 catalog 動態建立 tools。

MCP 組合根 `mcp_servers/measure.py` 注入 `gui_module="apps.measure"`。Bridge 在 repo root 以目前 interpreter 執行 `python -m apps.measure`，不依賴 `scripts/`。

## Startup scripts

`connect(..., script="/absolute/path/startup.py")` forwards trusted
`startup(ctx)` code only when this call launches a new GUI. An explicit script
replaces the composition-supplied default. Omitting it uses the default;
`clean=True` skips all scripts and conflicts with an explicit script. Scripts
may connect hardware; launch only reviewed code with the required authorization.

Explicit paths on attach, including an already-connected early return or
`if_missing` finding an existing GUI, fail with `script_requires_new_gui`.
The existing GUI is unchanged and startup never reruns on attach. Close it and
use `launch="new"` to select another script.

`connect(launch="new", project_root="/absolute/existing/directory", script="...")`
selects a separate data root. Omit `project_root` to use the repo root. MCP
forwards path strings unchanged; the launcher validates the data directory
before assembly. Entry owners create `result/` and `Database/` when needed.
Code, catalogs, logs and script-path resolution keep their existing roots.
Entry names remain single path segments.
An explicit data root on attach fails with `project_root_requires_new_gui`.
The [FTF startup example](../../../../zcu_lab/simulation_envs/FTF/README.md)
creates its entry, first point and tab without a separate entry CLI or setup RPC.

## 固定工具與 RPC

`mcp_servers/measure.py` 把使用者的 `RecipeDeclaration` 清單注入 session 與 `assembly.py`。`@recipe(name, description)` 從 async 函式的 inputs model 產生 MCP JSON schema，工具表拒絕不一致的注入及重名。Framework 不反向 import 使用者 recipes，也不從 GUI catalog 產生 tools。共用工具為 `connect`、`status`、`wait`、`cancel`、`rpc_list`、`rpc_describe`、`rpc_call`、`tab_analyze`、`tab_interact`、`tab_close`、`answer_and_wait`、`apply_writeback`、`device_setup`、`recipe_guide`、`dialog_screenshot`、`draft_read`、`draft_describe` 與 `draft_edit`。

Server instructions 保留入口索引與共用 execution 生命週期，recipe description 只寫該 recipe 的用途。
Tool description 與 schema 說明參數、回覆與錯誤，第一句寫用途與搜尋關鍵字。
一般 tool description 的中位數約 150 字元是寫作目標，不是 gate 的硬上限。
硬預算與檢查命令見 [Measure MCP text budget](../../../../tools/README.md#measure-mcp-text-budget)。
操作程序與判斷放在 `run-measure-gui` skill，量測策略放在 `measure-task` skill，
檔案與協定契約放在本 README。Launch 授權硬規則仍在 instructions 或 `connect` description 留一句。

## 具名視窗

先用 `rpc_describe(method="view.open_dialog")` 查詢 GUI 支援的名稱。
例如 `rpc_call(method="view.open_dialog", params={"name":"predictor"})` 開啟或聚焦 Predictor，看到 `{name}` 表示 GUI 已顯示該視窗。
`dialog_screenshot(name="predictor")` 回同一視窗當下的 PNG。前提是視窗已開、可見且未最小化。取圖不開窗、不還原視窗或改焦點。
回覆附一張 PNG，文字只含 `name` 和 PNG 的 `bytes`，不存檔或重複放入 base64。
兩個操作都要求 holder。名稱錯誤、未掛載 Qt 或不可擷取時，依 [GUI RPC 契約](../../gui/app/measure/remote/README.md#named-dialogs) 回報，不重送。

## Point 檔案讀寫

作用中的 `parameters.yaml`、`library.yaml` 與 `aliases.yaml` 以磁碟檔案為權威。
開 entry 後，未選 point 時使用 entry 層的 global 文件組，選 point 後整組換成該 point 的文件。
選 point 時，Inspect 仍可編輯 global 文件，watcher 也繼續監看，但它們不列在 files。
Agent 經 `rpc_call` 呼叫 `point.use`，params 傳 `{"label": null}` 切回 global，再取得 files 與 revision。
label 必填，可為 point 字串或 null；省略為 invalid_params。回覆只含 `{entry_name, point}`，global 的 point 為 null，不含 kind。
`point.new` 的 mode 預設 inherit，繼承 global 三檔；empty 只建最小有效 parameters，不建 library 或 aliases。
clone 必須帶 clone_from，inherit 與 empty 禁止帶來源。GUI 與 `StartupSetup.use_point(None)` 使用相同選組規則。
既有資料先依[升級指南](../../../../docs/parameter-upgrades.md#先改檔名再升級內容)離線改名，runtime 不讀舊名。
GUI、writeback、recipe 與啟動腳本經 owner 寫入時，成功即落盤。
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
`context.reload` 接受任一已安裝文件的絕對路徑，包括選 point 時的 global 文件。
非作用中 entry 文件重載只發布 file status，不推進作用中 content version 或改既有 capture。
Inspect 對 entry 的明確寫入先更新 owner cache 與 revision，再發布非作用中通知，不冒充外部 reload。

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
2. 呼叫 `context.ml_render_role`，例如傳 `{"role_id": "readout/mux:blank"}`。
   回覆包含 `kind`、`partition`、`default_name`、`content` 與 `errors`。
   Render 不需要 holder，不改檔、不切換焦點，也不更新既有 capture。
   範本的佔位符取自同名的已解析 alias。缺少綁定、role 不存在，或 Slot 指向不相容的 module family 時回
   `invalid_params`，並指出缺少的 alias、不存在的 role 或不相容的 Slot 路徑。
3. 補齊 `errors` 列出的每個欄位，再依[檔案讀寫流程](#point-檔案讀寫)取得控制權並編輯
   `library.yaml`。將 `content` 放入 `components.<component>.<partition>.<name>`，
   例如 `components.R1.readout.mux`。可以用 `default_name`，或自己選未使用的名稱。
   最後呼叫 `context.reload`。

`errors` 為空表示 `content` 已是合法 Spec。不完整的範本只回已有值。
每筆 error 有 `path` 與 `message`。Path 是存檔欄位的陣列，例如 `["tones"]` 或
`["waveform", "length"]`，不含 Form wrapper。範本可能要求本來有 Spec 預設值的欄位。
例如 blank mux 的 `trig_offset` 必須補齊，否則 reload 會使用 Spec 預設值而不報錯。

`content` 中的 expression 已求成數字，Slot 保留 library key，inline 子項保留自己的
`type` 或 `style`。要編輯既有條目或 module 的 `metadata`，直接修改檔案後 reload。

## Setup 工具

`recipe_guide(adapter)` 以明填的 adapter 名查詢 GUI `adapter.guide`，回傳 adapter 與 `guide: {markdown, resource_dir}`。Recipe 可以操作多個 adapter，工具不推測 recipe 到 adapter 的 mapping。Markdown 保留全文；resource_dir 是 GUI host 的絕對目錄字串，未宣告 guide 時是 null。Guide 中的圖片使用相對路徑，agent 需要時自行從該目錄讀取。工具不讀圖、不附圖；跨機 agent 可能無法存取這個路徑。全域 status 不讀或投影 installed predictor。

`device_setup(name, cfg)` 接受 partial Info patch。工具先讀 before snapshot，合併 before.info 與 caller patch，再送一次完整 `device.setup(name, cfg)` RPC。Before Info 有 value_unit 欄位且 patch 含 value 時，caller 必須明填 value_unit，不能借 before 的 unit。這項規則同樣適用於 FakeDevice。只改 output／rampstep 不需要 unit。欄位必填、extra、mode/unit 與 limits 由 RPC 的同一 Info model validator 拒絕，connected admission 由 GUI DeviceService 擁有。儀器名稱、flux 規則與單位由 caller 和裝置 owner 決定。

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

`device_setup` 沒有 timeout 參數，最多等待 300 秒。逾時回 running 與已知 handle，不取消；caller 用 `wait(op)` 續等。需要短等時使用 raw RPC 與 caller 的 wait。Client deadline 必須大於 300 秒並預留 transport/reply overhead。

使用者 2026-11-18 過目此條：「我大概看了一遍，基本上是没问题」，並說明這類規則「并不算是裁决，而算是建议」；它是 agent 的選擇，引用時視為僅供參考的先例。 原始討論未入庫，覆核見 Git `1f4b16aa0`。

## Context snapshot

`rpc_call(method="context.snapshot", params={})` 讀取固定 capture 的完整 target、point、library 與 aliases。完整回覆驗證全部 schema 與 wire 值，不 materialize library assets。

`params={"path":["point","components","Q1","freq"]}` 只讀驗指定部分。回覆含 target、aliases、value，以及可貼回請求的同一個 path 陣列。
第一段只能是 `target`、`point`、`library` 或 `aliases`。字串段是原樣使用的欄位名或 key，例如 `"fit.r2"` 不拆成兩段。清單索引用非負整數，不能寫成數字字串。
選整個 component 或 subtree 時仍驗證該層的完整內容。未選 sibling 的壞 schema 或 nonfinite 不擋回覆。無效路徑的錯誤指名第一個不可讀的段落。

`params={"summaries":true}` 保留 scalar 與 mapping，將 list/array 改為項數或形狀。只驗產生摘要實際需要或輸出的欄位，不先驗隱藏的 list elements。Path 優先於 summaries。真正輸出的 nonfinite、壞 scalar 與必要結構錯誤仍拒絕，不以 null 或空結果掩蓋。

## 日常與細部操作

日常量測優先 recipe，既有資料分析使用共用分析工具。細部 setup、cfg、保存、writeback 及排查由 RPC 承接。日常／排查是使用指引，不是權限模式。`rpc_call` 接受 catalog 中全部 `rpc` 與 `tool` methods；tool 名稱只提示高層入口。GUI 仍驗證每次操作。公開 method 的參數、回覆及前置條件由 `rpc_describe` 提供。編輯 parameters、library 或 aliases 一律走[檔案讀寫流程](#point-檔案讀寫)，不從 cfg 編輯 RPC 寫入。

`rpc_call(method="predictor.list_files")` 回傳 `{files: [filename, ...]}`，列出目前 entry 的 `predictors/` 內按名稱排序的 `.json` 檔名。不需要選 point。未開 entry 或目錄不存在時回 `{files: []}`，其他 I/O 錯誤保留診斷。列表不讀取或驗證內容，也不建立目錄或寫入檔案。把回傳的 filename 交給 `predictor.info`、`predictor.predict` 或 `predictor.calibrate`。

Predictor 透過 `rpc_call(method="predictor.predict"|"predictor.calibrate"|"predictor.info", params=...)` 查詢。每次恰填一個來源：`filename="fitted.json"` 讀 opened entry 的 v2 `predictors/fitted.json`，或以 inline `params={"model":"transmon","EJmax":20,"EC":0.25,"d":0.1}`（d 為 junction asymmetry）、`params={"model":"fluxonium","EJ":5,"EC":1,"EL":0.5}` 做獨立試算。能量用 GHz。filename 必須包含 `.json`，不接受 path、component 或 alias，也不需要選定工作點。Inline 不需要 entry。兩種來源都不讀 dialog/cache/component，也不讀硬體。

Inline predict／calibrate 必須另填頂層 `flux={"offset":0.25,"period":{"coil":-2,"bias":4},"unit":{"coil":"A","bias":"V"}}`。offset 用 Φ0；period 是帶號、非零的 native units／Φ0；unit 與 period 必須有相同儀器名稱。Filename 使用檔內 flux，另傳 flux 會拒絕，不提供 override。

`predictor.info` 固定回 `{model, params, missing, flux}`。省略或 null 的能量欄位保持未知，missing 只列能量／asymmetry 缺項。Filename 回檔內 flux。Inline 可不填 flux，此時回 null；有填則驗證後回傳，不建立數值模型。

Predict 另填 `device_values={"coil":-0.4,"bias":0.6}`，每台值使用 flux 中的 unit。此例的 reduced flux 為 `0.25 + (-0.4)/(-2) + 0.6/4 = 0.6 Φ0`。缺任何必要儀器都會報錯指名，不以 0 或 cache 值補上。Calibrate 收相同 device_values，另填量到的 frequency_mhz。兩者需要完整有效能量與 flux，可填 from_level/to_level，預設 0/1，頻率用 MHz。

Calibrate 回 `{offset_correction, frequency_mhz, clamped}`，不寫元件、dialog、來源檔案或硬體。offset_correction 用 Φ0，caller 將它加到目前 offset。兩種模型都選最小絕對 correction 的根。frequency_mhz 是實際達到的 MHz。不可達目標回全域最近頻率並標 clamped=true，同距時選最小絕對 correction。可達目標標 clamped=false。無效輸入仍拒絕，數值求解失敗不以 fallback 掩蓋。

filename 與 inline params 必須恰一個非 null。省略與 null 都視為未給。皆未給或皆給非 null 回 `invalid_params/invalid_predictor_source`。檔名或內容無效回 `invalid_params/invalid_predictor_file`。檔案無法讀取回 `precondition_failed/predictor_file_unavailable`；未開 entry 回 `precondition_failed/no_entry`。直接能量參數格式、物理值或儀器值無效回 `invalid_predictor_params`。Inline 缺 flux 回 `missing_predictor_flux`，flux 格式無效回 `invalid_predictor_flux`。Filename 另傳 flux 回 `invalid_predictor_source`。計算缺能量欄位回 `missing_predictor_params`，message 與 data.missing 列出缺項。工具沿 GUI 的 live catalog 描述與錯誤傳遞，不另建參數或寫回邏輯。沒有 target、load/set/clear 或 installed model。

Raw RPC 不提供高層工具的結果聚合或 PNG 解碼。例如 `device.setup` 回傳 handle，caller 用 `wait(op)` 等待後再讀 `device.snapshot`。`tab.save_data` 與 `tab.save_artifacts` 同步返回當次完整 Save report，不回 Save handle。Report 的 run_id 沿用 Run 時產生的同一個 ID，即使全部輸出失敗也不為 null。Caller 用各路徑的 status 與 error 判斷保存成功，不以 run_id 是否存在判斷。Report 保留全部 members，不用 await 或再次讀 snapshot。Readonly snapshot 的 confirmed run_id 仍只表示已有持久輸出成功。

## Tab cfg 協定

固定工具 `draft_read`、`draft_describe`、`draft_edit` 接受 `target={"kind":"tab","tab_id":"t3"}`。
每次呼叫原樣轉送一個 GUI RPC，不補參數、不重試。其他目標見 [Workflow tools](#workflow-tools) 與[分析、互動與寫回](#分析互動與寫回)。

- `draft_read(target, path=[])` 回傳指定子樹的 `input`、普通葉值與 Run readiness 錯誤。省略 `path` 讀根。每次都附整表的逐 tone 診斷。
- `draft_describe(target, path)` 回傳指定欄位與直接子欄位的選項、指令與唯讀標記。同次讀取也回傳原始輸入是否存在、值的狀態、局部錯誤與來源。
- `draft_edit(target, ops)` 依序處理 `{path,value}`、`{path,select}` 或 `{path,command}`。生成的 module selector 必須用 `select` 或 `command`；不含 selector 的一般 union（例如 sweep）可整筆寫入。例：先對 `["pulse"]` 執行 `to_inline`，再寫 `["pulse","gain"]`。路徑或結構錯誤會標明失敗的操作，不安裝任何前綴。一般無效值仍可保留，並與整表 readiness 錯誤一起回傳。只有 holder 可編輯；observer 與 busy tab 仍可讀取。

`input` 不含生成的包裝層。引用是 library key 字串；inline 是包含 `type` 或 `style` 的 Spec 內容。
葉值、錯誤與診斷的路徑皆從根開始。欄位路徑可直接用於下一個請求；普通 mapping 或純量清單內的錯誤路徑只指示驗證位置，請求或取代時用整個欄位的路徑。
用路徑索引子樹輸入時，先去掉回覆 `path` 的前綴；診斷則索引根輸入。

先用 `draft_describe(target, [])` 讀根，再用回覆的子欄位路徑逐層查詢。
欄位名字串照字面使用，整數是原始清單索引，例如 `["tones", 2, "drive", "gain"]`。
描述 model-list 欄位時，`target.elements` 列出名稱和原始索引，不受參與清單影響。

`select` 接受精確選項標籤或捕捉的 library key；可清空的 selector 可傳 null。
`command` 執行欄位列出的命令；`to_inline` 複製固定 library 來源，之後才能編輯原本唯讀的後代。
普通字串是 literal，表達式用 `{"expr": "text"}`，complex 用可逆 `__complex__` tag。部分更新 range 時只寫要改的葉欄位。

根讀取包含整表的 Form 與 lowered cfg 錯誤。診斷含每個原始 tone 的 name／index、seed_source、seed_status 與 uncalibrated。
補值不改寫初值來源，缺值也不代表未校準。
`tab.reset_cfg` 與 `tab.refresh_sources` 回傳同形狀的無包裝 `input`，以及 logical 路徑的 `values`／`errors`。

Open 與明確 Reset 各捕捉來源一次。Recipe 建立或重用 tab 後都先 Reset 再編輯。
Reset 的 aliases 是單次來源覆寫，不改全域 aliases 或保存 input。
Parameter read、cfg、edit 與 Run 沿用 capture，直到下一次明確 Refresh／Reset。
`tab.parameter_read` 與草稿工具不收 aliases。
`tab.run_start` 在焦點或 operation 效果前拒絕非空 aliases；
None 或 {} 使用目前顯示值。Run 只接受目前合法 Form values。
Load 只恢復 results 與分析來源，不回填 Form input；歷史 native cfg 另讀結果。

Recipe `tab.read` 沿固定來源呼叫一次 `draft.describe`。作者收到的 `FormField.lock` 只反映 selection_fixed、fixed 與宣告唯讀。
`set`、`select`、`command` 與每筆 override 各送一次 `draft.edit`。
Recipe Form 省略保留值，null 清空／關閉 nullable 欄位。
Overrides 依序在實驗值之後、check_ready 之前套用，重複 path 與 null 都保留。
Check_ready 只讀全部 Form 與 lowered cfg errors，不改值、recapture 或啟動 Run。
驗證失敗不回滾較早的 selection／edit；Run admission 也檢查完整 Form errors。

## Recipe 與 execution

`recipe_api.py` 是作者的公開入口。`@recipe(name, description)` 宣告
`async def (session: RecipeSession, inputs: Inputs) -> Report`，
Inputs 與 Report 是作者選擇的 `BaseModel`，可分別繼承 `RecipeInputs` 與 `RecipeReport`。
框架推導 inputs schema，不另維護手寫 schema、SummaryParameter 或 SummaryEstimate 宣告。
Recipe inputs 只驗 JSON schema 與 pydantic，不渲染 GUI Form。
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

Lab 新增 `mux_onetone`、`onetone_range_find`、`twotone_flux_dep` 三個工具，
由注入的 `RECIPES` 產生 schema 與註冊，不在 framework 硬編工具表。
它們分別操作 `mux/onetone`、`onetone/range_find`、`twotone/flux_dep`。
用這些 adapter 名呼叫 `recipe_guide` 可讀各自的參數、分析與 writeback 說明。
三者都先 Run，再 Analyze，經問答接受選定候選後才寫入，最後保存。
Range find 使用同步 Primary，無互動交接。透過 `updates` 傳入逗號分隔的 `resonators`，
以及 `min_snr`、`max_fwhm`（MHz）和 `min_separation`（MHz）；它們不改掃描格點。
空白名單只報候選，不提議寫回。操作與結果欄位見 [range find guide](../../../../zcu_lab/v2/onetone/range_find/guide.md)。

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
每筆填 `{id}` 沿用草稿、`{id,value}` 覆寫參數，或 `{id,edits}` 編輯 module。
`edits` 使用 `draft_edit` 的有序 ops 格式，路徑是 Spec 欄位，例如 `{"path":["waveform","length"],"value":0.25}`。
省略整筆候選可略過，整題略過用 `{accepted:false,selections:[]}`。明填 `value:null` 交 owner 驗證。
拒絕卻選了候選、重複 ID 或未知 ID 時，helper 拋出 `InvalidWritebackSelectionError`。
MCP `answer_and_wait` 回 `reason="invalid_input"`、`message` 與原 `pending_request_id`，caller 可用同一 request ID 重答。
這兩種錯誤由 helper 依 ADR-0068 的 producer 分類規則宣告在 MCP，因 C13 禁止 MCP import `gui.expected_error`。

`question.evidence` 附 tab、Run ID、指定階段的 adapter 分析 `summary`、`invalid`、`presentation` 與 PNG 路徑。
Helper 提問前以分析 operation 及圖名向 GUI [取圖](../../gui/app/measure/remote/README.md#completion-and-provenance)，將 PNG 寫入該 execution 的暫存目錄。
首次交付同一題時附上 PNG，包含由 `status` 或 `connect` 帶出的題目。
後續查詢在題目等待期間仍回題目與路徑。路徑在 recipe 完成後仍可讀，MCP 服務關閉時清除。
沒有產圖時 `figures` 為空。取圖或寫暫存圖失敗沿 execution 回報錯誤。
若收尾 Save 同時拋錯，`failure.phase` 保留先前失敗的階段，`failure.reason` 回報兩項錯誤。
是否需要問由 recipe 決定。分析欄位、單位與摘要文字由 adapter 定義。

`tab.accept_writeback(decision.selections)` 把選取與覆寫交給 GUI owner，使用當下 draft 的值與目的地。
每次詢問都替換該 tab 的 proposal。作者只可接受最新 proposal 的候選。
不在最新 proposal 或重複的 ID 會在第一筆寫入前拋出 `InvalidWritebackSelectionError`。
要接受已不在最新 proposal 的候選，先重新詢問其 stage。
Recipe 將選定 IDs 及覆寫一次交給 `tab.writeback_accept`。Module 覆寫使用 Spec 路徑的 ops，參數覆寫仍用 `value`。
Owner 在同一提交核對 Primary／Post 全部選定 IDs 與草稿編輯。問答期間的 draft 編輯或替換仍有效。
這沿用 GUI／MCP 的所有權模型，見 ADR-0075 的 2026-10-23 使用者裁定。
單 pane L1 `tab.writeback_write` 仍編輯並寫入當前 draft，不供 recipe captured acceptance 使用。
Primary 先於 Post，首錯停止，成功前綴保留，不 retry 或 rollback。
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
保存 raw data、Labber 與全部已完成階段的 JSON／圖，每種輸出各一次。
RPC 在 GUI owner 同步完成，沒有 Save operation 或 handle 要 await。
個別輸出失敗沿 owner report 回報，不阻止其他輸出。
Transport 失敗會傳遞錯誤，不宣稱任何未收到的 raw 收據。
每次 Save 的完整 owner report 記在對應 Run 的 `runs[].saves`。寫回題的暫存圖由 `question.evidence.figures` 回報絕對路徑。
`save_on_exit()` 收尾 Save 拋出的例外記入同一 Run 的 `save_errors`，即使作者接住區塊例外後照常回傳，仍可查到保存診斷。
Save 收據各自保留當次逐檔結果。
同 run 的 native 成員可覆寫，Labber 每次另產新檔。
每個 output 的 status／error 才是保存結果，不能只看 run_id。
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
`cancelled=False, reason="no run in progress"`。Ask 不會被細層取消回答或關閉。
Iteration.cancelled 只退出目前 point，主 for 用 continue，point helper 用 return。
Point 在 try/finally 以同步 commit 保存一次 record，不在 finally await；根 ScriptCancelled 繼續向上傳播。

Status 的 active_path 是根到第一個 fork 的單一鏈。
Live_paths 是所有存活葉的完整路徑 list[str]，例如：

```json
{
  "active_path": "recipe:calibrate/operation#1",
  "live_paths": [
    "recipe:calibrate/operation#1/schedule#1/acquire#1",
    "recipe:calibrate/operation#1/schedule#2/acquire#1"
  ]
}
```

Selector 搜整棵存活子樹，支援 kind、kind#N、operation:<name> 與 live_paths 的完整路徑精確比對。
多筆命中回 cancelled=False、reason="ambiguous"，candidates 列完整候選路徑。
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

Ack 保留 execution／workflow snapshot，另帶 cancelled、reason、active_path 與 candidates。
Cancelled=True 表示 owner 已接受命令，不證明 operation 或 cleanup 已 drain，終局仍讀 wait/status。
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
摘要與完整 `status` 都回 `execution`、具名 `missing` 路徑、`outcome=null` 和當時的 `runs`。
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
拒絕回覆的 cancelled/reason 保留 GUI 事實，active_path、live_paths 與候選 candidates 使用相同合成規則。
這不是跨 process 原子快照，晚到請求靠 handle 與序號拒絕，不取消下一個 Run。
GUI `result_state.stop_requested` 表示前端在這次 Run 發出過 Stop 或成功的 selector cancel。
只取消 acquire 子層也記 true，core 自己設 stop 不記。這一欄不判定資料是否完整。
Recipe RunResult 與 RecipeRun 交付同名欄位，即使沒有 native metadata 也保留。
GUI 依 [ADR-0066 的 Run 終局](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)發布結果並回報；Stop 後 core 拋錯仍為 `failed`，保留原錯。
Wire version 134 首次加入 `stop_requested`。MCP 仍按[現行 wire 版號](../../gui/app/measure/remote/wire_version.py)握手，不接受不同版本。
`recipe_runtime.py` 擁有 GUI binding、wire 解碼、合作取消與 operation source；
Run 失敗時，runtime 補查與當次原生 operation ID 相符的 tab snapshot；補查失敗仍以原取數錯誤為準。
`recipe_host.py` 組合 scheduler、runtime 與 author session。
`recipe_execution.py` 管理注入 declarations、單一 recipe admission 與 execution 查詢。
Recipe 不建隱式 iteration，路徑直接由 recipe:<name> 掛 operation#N。

Host loop 只在 execution worker。作者 task 不被 cancel，阻塞操作由 executor 合作 drain。
每個 operation 都有顯式 Scope child，底層讀 scope.stop。根已停止時不再開始新的 await operation。
Core 錯誤沿 operation 傳出。GUI Run／Analyze 的終局失敗在 recipe 中是帶原診斷的 `GuiRpcError(reason="operation_failed")`，不重建 GUI 的例外型別，也不把 stop token 當成錯誤通道。
跨 thread 的 cancel／answer／control 經同一 loop 控制序列與 acknowledgement。
Acknowledgement 不是 operation drain 的證明。
`control(fn)` 的公開 memory-only callback ABI 見
[experiment README](../../experiment/README.md#shared-async-script-host)。

啟動 recipe、`answer_and_wait` 與 recipe 的 `tab_interact` 的 `done` 都接受頂層
`timeout`，單位為秒，範圍為 0 至 300，預設 300。Recipe 作者宣告的輸入保留 `timeout` 給 MCP。
工具先確認啟動、答覆送達或 GUI 接受 `done`，再等下個問題、互動分析或終態。
`timeout=0` 在確認後立即回當前狀態。等待期滿時保留同一 execution，背景流程繼續。
用 `wait(execution=...)` 接續觀察，下次呼叫的等待時間可另外設定。
Client deadline 需涵蓋命令確認、等待及傳輸回覆。Stdio server 同步處理請求。

`answer_and_wait(execution, request_id, answer, timeout=300)` 必須帶目前問題的 request id，
answer 符合 pending question 的 Answer schema 與 evidence 規則。
錯誤、遲到、重複答案回 accepted／reason／pending_request_id，
不消耗問題、不記 answered。
問題沒有自動預設回答或 timeout。等答覆時 status 與 phase 都是 waiting。
Answer 後同一作者 coroutine 繼續一次，根 Stop 可中斷等待。

Terminal recipe summary 回 execution／status／report／runs。Status 另帶 active_path 與結構化 live_paths。
Failed 另帶 `failure: {phase, reason}`，full detail 也保留同一 failure 與原 error。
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
Status 的 active_path 會讀 GUI 當前 scope，其餘 captured detail 不重讀 GUI，也不自動存檔。

全域 status 的 entry 是 null 或 GUI entry.info 的 name、result_path、database_path，
只讀 metadata，不建立 context observation。
`status()` 的 `soc` 只回 `{connected: bool}`，不呼叫 `soc.info`。
需要板子描述或 QICK cfg 時，用 `rpc_call` 呼叫 [`soc.info`](../../gui/app/measure/remote/README.md#soc-replies)。
`ready.can_run` 只表示環境 readiness。它檢查 entry、active context、SoC 與至少一張 tab 是否存在，缺項列在 `ready.missing`。未 open entry 時 missing 包含 `entry`。它不驗證任何 tab 的表單，也不保證 holder、busy 或硬體 guard 會允許 Run。

即使 `ready.can_run=true` 且 `ready.missing=[]`，表單仍可能缺必填值。Run 前用 `draft_read(target)` 讀完整錯誤，再用 `draft_describe` 查欄位能力。環境 readiness 不能代替表單驗證。
Tab `draft_read` 的 `diagnostics` 取整份已接受草稿的驗證結果，不受 tone picker 限制，也不含 Qt 尚未接受的文字。每列有 logical `path`、目前的 `message`、原始 `name`／`index`、`seed_source`、`seed_status` 與 `uncalibrated`。
`message=null` 表示該列沒有目前錯誤。`seed_status` 的 missing／available／literal 描述 Open／Reset 的初值來源，補值不改寫它。`uncalibrated` 只讀作者標註，true 表示未校準候選，false 表示 measured，未知為 null。Run admission 仍會檢查目前表單與動態條件。

全域 [`status()`](tools_operation.py) 的 `running` 列 GUI registry 的全部 live operations，沿用 [`operation.active` 的欄位](../../gui/app/measure/remote/README.md#operation-lifecycle)，只將 `op` 映射成 MCP handle。`tabs` 列 tab、adapter 名及是否正在 Run；`executions` 只列本 MCP session 的非終態 execution，包含 recipe 和 standalone analysis，不列其他 MCP session 的 recipe。
`terminal_count` 計算所有本地終態 execution，包含 standalone analysis。
`recent_terminal_executions` 只列最近 10 筆終態 recipe，依 finished_at 新至舊排列。
每筆含 execution、recipe、status、finished_at；finished_at 是發布終態的 UTC ISO-8601 時間，
包含 completed、failed、cancelled 與 needs_parameters。索引不含 standalone analysis。
超出最近 10 筆的 recipe 仍可按 ID 查詢；全域回覆保留 query_hint。
[Standalone analysis 摘要](execution_reply.py)的 `run_id` 取當次捕捉的 Save report；沒有 report 時為 null，不能用它判斷是否發布分析或保存成功。
以 `wait(op=...)` 等待已知的 GUI operation handle。可從 `running` 取得 handle；終局已交付時，只要 GUI 還保留該 handle 就可查結果。`wait(execution=...)` 等本地後續處理與當次 image 交付。活著的 GUI operation 沒有取消 hook 時，`cancel(op=...)` 回 `not_cancellable`。
Recipe 正在 Run 取數時，`status(execution)` 讀取 GUI 的 `progress` bars，`wait(execution)` 使用同一 Run 最近一次由 status 取得的進度。
若有 ETA，`eta_s` 取各 bar 的最大秒數。當前 Run 尚無進度快照或取數已結束時，省略兩欄。
`wait.timeout` 單位為秒，預設 60，上限 300。逾時回目前狀態，不取消工作。
Execution ID 是 session-local，不是持久恢復機制；query 不建立新的寫回授權。

### 作者 await 邊界

Lab 作者的 await 邊界與檢查入口見 [recipe 作者契約](../../../../zcu_lab/recipes/README.md#作者可呼叫的操作)。

## Workflow tools

Workflow 工具在同一 measure MCP session，透過 `workflow_answer` 回答 workflow 的問題。
所有命令都不以 GUI toggle 或目前選中的 tab 作為 target，沒有 workflow 模式切換 RPC。
名稱必須明填，不預選實驗室 workflow。GUI 掛載新開的 owner 時會選中新 tab，並切到 Workflow 模式。

| 工具 | 輸入與結果 |
| --- | --- |
| `workflow_open` | `name`，回 `tab_id/name/tab` snapshot，可同名多開。 |
| `workflow_close` | `tab_id`，回 `tab_id/closed`。Busy 回 false，不替 caller Stop。 |
| `workflow_status` | 可選 `run_id`。明填回 native status 與 tab 識別，省略/null 回 names 與全部 opened tabs。 |
| `workflow_start` | `tab_id/run_id`，可選 `plan/tunables` batches。回 pending `handle`，用既有 `wait(op=handle)` 觀察終局。 |
| `workflow_stop` | 明填 native `run_id`。Stop 維持 script scope，等 terminal delivery。 |
| `cancel` | 明填 `run_id`，可選 scope 與 expected，經 `workflow.cancel` 核對 native active_path，不另建 workflow execution。 |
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
Status 的 `pending_question` 是固定
`{request_id, question_type, question, answer_schema}` envelope。只有 question 含
作者欄位，沒有問題時為 null。原題 request_id 必須隨 answer 回傳。Engine 先比對
ID，再驗 schema。錯 ID 或無 pending 問題回 `precondition_failed/question_mismatch`，
data 帶目前 pending_request_id 或 null，不改 lifecycle、不記 accepted answer。
錯欄位回 `invalid_params/answer_validation`，問題保留供重試。

`last_exchange` 保留最近問題、已接受的 answer 或 null，以及
waiting/submitted/answered/cancelled 狀態。它與 GUI 共用 headless owner。
Submitted 不表示已接受，錯型答案不記入 answer。整個 coroutine 留在同一 worker，
Ask 與 Answer 都不新增 worker segment。根 Stop 令同一 worker 的 `ask` 拋 `ScriptCancelled`，
不回 `None`。Ask 保留該次 `workflow` lease（不是實驗的 `run` lease），直到 owner 交付終局才釋放。

Figures 與 GUI pane 使用相同投影。Workflow 圖名維持 `<name>`，目前 operation 圖名為 `operation/<name>`。新 attempt 整組替換 operation 圖，terminal 保留最新一組。Workflow 層登記圖名時拒絕 `operation/` 前綴。

Records 依 commit_seq 查詢，包含配置 directory、committed_at、實際讀過的 revisions、
record_type 與 operations。配置目錄順序不等於 commit 順序。Operation facts 包含
kind、iteration 內 attempt、started_at/finished_at、
outcome、reason 與 stopped，另有一基 iteration。這與作者 Completed.facts 使用同一
OperationFacts 結構。裝置快照由 run_core 寫入 RunRecord metadata，不在 operation wire facts。這些是 framework 事實，不代表作者已保存所有原始量測檔案。
Running 或 waiting 都可 Apply；revision 在下一次 tun.current 讀取生效，不追改當前
operation 的 cfg。每個 operation 只呼叫一次，合作停止的回傳值直接交給作者。
Status 仍用公開讀取／polling，不新增 lifecycle subscribe。

## 分析、互動與寫回

`tab_analyze` 在既有 Run／Load 上啟動 Primary 或 Post，沒有 recipe 身分。
它不補存 raw，raw_data 的 run_id／saved 沿 GUI owner 的當次觀察。
run_id 在保存前已存在，saved 只在 measurement_data 全部保存時為 true；
尚未捕捉到觀察時 raw_data 為 null。
這與 analysis artifact 保存分開，status 不重查目前 tab。

Operation-bound analysis 回覆附 `presentation`，記錄來源 `run_id`、
`stage`（primary／post）、目前 pane 的 `figure_names` 與 `figures_replaced`。
Primary 的 `presentation.summary_lines` 是 GUI Analysis 同次顯示的 adapter 文字。
沒有可顯示的行時省略此欄位。文字不在原生 `summary` 或 execution `actual`。
Standalone summary 放在 `analysis.<stage>.presentation`，full 放在
`result.presentation`；recipe full 放在 `details[].analyses[].presentation`。
`figures_replaced=true` 表示同 Run、同 pane 原有非空圖集合已被這次分析替換，
舊圖不能再從該 pane 取得。它不表示任何 Save 檔案已覆寫。
需要比較模型時，先另存舊圖或保留當次 MCP image，再提交新分析。
新 Run／Load 清除這個 pane 歷史；Primary 更新也使舊 Post 失效。
缺來源 metadata 時 run_id 為 null，不拿目前工作點補歷史。
Mux qubit summary 保留完整原始位置與 Q 名，例如 Q3／Q5 專掃仍為
`position=2,name=Q3` 與 `position=4,name=Q5`，不把參與順序重編成 0／1。
圖名仍由實驗定義，例如 `fit_2`；framework 不從圖名推測 Q 身分。

Standalone analysis execution 等原 GUI operation 完成，讀結果、保存 analysis artifacts，
再以原 opaque operation 讀一次 writeback preview。
沒有圖也讀候選，Read 失敗保留已有 result、當次 Save report 與 image，回 writeback_read error。
來源 superseded 不改讀新 pane，不 retry。
Post start receipt 的 `result_read_timeout_seconds` 來自 owner，以 5 秒加每個 measured tone 5 秒計算，上限 60 秒。
Standalone 與 recipe 使用同一欄位，缺欄時用 5 秒。GUI Post read handler 的 ceiling 是 60 秒。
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

`tab_interact` 不帶 payload 時讀 committed state、commands、info、preview_active 與圖，
不改焦點。帶 payload 時 GUI 驗證命令並跟隨 Analysis pane。
`done` 由原 operation 的 owner 接著處理。它接受頂層 `timeout`，recipe 預設 300 秒，
standalone analysis 預設 2 秒。GUI 確認後，當前互動從待辦移除，並在等待期限內回傳下一個交接或終態。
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
Preview 只送 `sample_count`、`duration_us`、`peak_abs` 摘要。若已選 module 引用不存在的 arb key，
必須同時選同一 stage 的資產提案。收據的 `after` 回提交狀態、樣本數與微秒長度。
Record proposal 的 kind 是 `record`，ID 是 `record-<n>`，逐目的地清單使用 `written.records`。
Record JSON 由 adapter 組裝，框架只補 provenance 信封。Wire 123 不接受舊 sample 名稱。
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
RPC preview 的 destination_context 與 receipt destination 只含 entry_name、point，不含 kind。
Global 的 point 為 null；未開 entry 仍可預覽合法 draft，兩個位置欄位與 current 都為 null。
已提交 receipt 的 entry_name 必為字串。Apply 重新選當下作用中文件組，未開 entry 的非空寫入以 no_context 拒絕。
Recipe 型別與 execution 投影沿用這些欄位，固定來源與 opaque path 不變。
元素 index／name 由 lab owner 明確提供，framework 不從 row offset 或 participants 猜 identity。
Full 查詢保留原生候選與目的地，不把 preview 當成授權。

保存收據保留全部 members、路徑、format、status 與 error。
Reserved 不代表已保存，run_id 存在也不代表任一輸出成功。
同 run 重存可覆寫 native 成員，Labber 另產新檔。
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
Aliases 在 Inspect 第三頁。
GUI 在每次 dispatch 檢查 holder、source 與 readiness，preview 不取代這些檢查。

## 連線與觀察

`connect` 可連既有 GUI 或依 launch 參數啟動。啟動腳本可連硬體，執行前須審閱腳本並取得授權。首次 label 預設 `agent`，mode 預設 `owner`；`readonly` 永不取得控制權。Owner 在未鎖定 Local 自動取得。GUI 鎖定或別的在線 holder 不阻止連線，回覆的 `control` 顯示 `{holder, locked, online, me}`。身份初始化在認證與 wire 檢查之後、catalog 之前。省略 label/mode 的重連保留原身份，顯式換身份會重開 socket。

`rpc_call` 提供 `control.status`、`control.acquire`、`control.release`。重複 connect 同一身份只查詢現在的控制狀態，不自動再 acquire。四種控制拒絕 `not_holder`、`control_locked`、`control_held`、`readonly_connection` 在 MCP `isError` 的文字 content 中保留 JSON `error`，包含原生 code、message、reason、data。GUI 負責每次 dispatch 的權限判定，MCP 不複製 holder 規則。

Control token 留在 session 供重新握手；顯式切換 port 不沿用前一 GUI token，tool log 遮蔽 token。認證失敗與 wire 不相容分別回報。Bridge 不會把仍活著的自有 GUI 當成可在另一空 port 再啟動的程序。

Session 將 GUI operation ID 映射為 opaque integer handle。明確重連或 EOF 後清除 catalog 與舊 handle 對應。GUI 可重用 wire ID，MCP session 不重用已外露 handle。`status().running` 中的 `op` 沿用同一映射，不論 operation 由誰啟動。每次 wire 操作前先確認連線，再解析 handle；不向新 GUI 重送舊 ID。

GUI 在 owner dispatch 檢查目前 holder，不維護每連線 seen baseline。MCP 不保存第二份 authority 或版本表，也不以隱藏讀取解鎖 mutation。只讀 method 可由 observer 使用，`tab.interact` 的純讀與 command 都要求 holder。控制身份與 domain readiness、busy、source-bound operation 及 authentication 分別檢查，見 [ADR-0070](../../../../docs/adr/0070-control-identity.md)。

接手既有或重啟後的 GUI 時，按操作需要讀 tab、SoC、context 與 device snapshots，核對實際狀態，不是建立寫入許可。Context 可能包含大型敏感資料，不可序列化時完整讀取失敗。摘要與 resource counters 不代替內容。

用 `draft_read` 查 cfg 草稿、`draft_describe` 逐層查看欄位、`draft_edit` 修改。三者沿用 tab 固定來源。Reset 重新捕捉來源及 defaults。Run 只接受目前有效值，並隔離執行值與 source provenance。後續編輯不改已接受 Run，轉移或斷線也不取消它。新 holder 可取消，observer 可 wait。

Admission 拒絕、斷線或 timeout 都不自動重送。傳輸失敗不證明 mutation 沒有副作用；先讀現況，再由 caller 決定下一步。

## 傳輸與關閉

Measure MCP server 啟動 stdio loop 時，透過[共用 logging helper](../../utils/README.md#session-logging)
設定 `logs/mcp/measure/` 下的 session log。此檔收錄 `zcu_tools.gui` 與 `zcu_tools.mcp`
及其子 logger 的 DEBUG 以上訊息，也收錄傳到 root 的其他 WARNING 以上訊息與 Python warnings。
Logger 不寫 stdout，tool call log 維持獨立。

Shared SocketTransport 以 shared framing 限制每個 frame 為 8 MiB UTF-8 bytes，不含換行，不分批。超大 request 在送出前拒絕，連線仍可用。超大 response 關閉連線並回 `message_too_large`，不能假定 mutation 未執行。重新連線會初始化身份並重載 catalog，舊 handle 不跨連線使用。

`tab_close` 只檢查該 tab 的 live operations 與未保存的量測資料；RPC `app.shutdown` 檢查整個 GUI。`discard_unsaved` 不能略過 `busy`。Shutdown 回覆的 `shutting_down` 與 PID 表示已接受正常關閉要求，不保證程序已退出；RPC 不等 process exit、不強制終止。見 [GUI 的關閉放行與收據](../../gui/app/measure/remote/README.md#shutdown-receipt)。

MCP server 結束時斷線並加入其 workers。它不關閉 GUI，也不保證停止硬體。MCP 不訂閱或佇列 GUI events；完成情況透過 snapshots、operation wait 與 execution 讀取。

## 驗證

`tests/mcp/measure/` 經 public tools/session 與 recording transport 驗證 recipe、分析、catalog、連線、holder admission 與 operation。GUI remote/service 測試驗證 socket 與 GUI-origin 路徑。離線選集只用 fake/mock，不啟動真儀器；fixture 與測試歸屬見 `tests/README.md`。

Entry new/open 安裝 GLOBAL 參數環境，不自選 point。GLOBAL 與 POINT 都可 Run、Analyze、Save、WB 與 Inspect 編輯，各項仍須通過自己的 holder、busy 與輸入檢查。WB 的 Preview 顯示當下作用中位置，Apply 重新取得作用中文件組；歷史 capture 只供提案求值，不決定目的地。空歷史環境本身不阻擋寫回。
