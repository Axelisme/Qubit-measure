# gui/session/ — 量測 session core

**讀者：** framework-dev。Session 層的資源綁定、operation 與共用對話框分工。

`value_lookup.name_from_type()`是`int`/`float`/`str`/`bool` scalar type name的公開唯一owner；
app保留帶領域context的錯誤文字與unsupported-target轉譯。

measure-gui 的「量測 session core」（context 系統 + SoC 連線 + 多 device + entry/soc/device/inspect/predictor dialog）由此共用層提供。對標 `gui/remote`、`gui/plotting`。每個 measurement-session app 注入自己的 app-local infra（gate + background）複用這層；session 模組**永不**反向 import `gui.app.*`。

`ContextService` 私下持有 `ResultEntry`、`global_set` 與 `active_set`。每個 `DocumentSet` 保存一個 scope 已安裝的 parameters、library、aliases handles，以及 session 准入後的 alias 觀察。GLOBAL 的兩個 set 是同一物件。POINT 保留 global set 供 Inspect 與 watcher，active set 則指向選定 point。`content()`、`library_content()` 與 `revisions()` 只讀已安裝狀態，不開檔或 refresh。Global 與 point 的參數 handle 都是 resources 的 `ParameterView`，分別由 `entry.parameters()` 與 `entry.parameters(point=label)` 開啟。未開 entry 時 readiness=EMPTY、parameters=None，沒有 metadata 或 source binding，point list 為空。開啟或建立 entry 後發布 GLOBAL，作用中的是 entry 層參數、library、aliases 與 storage，point label 為 None。`use_point(label)` 或 `new_point` 發布 POINT，整組換成 point 文件，不逐名稱回退。`use_point()` 或 `use_point(None)` 重讀 global 文件並切回 GLOBAL。每次切換先準備全部資源與 asset capability，再一次替換 binding、版本與 fact。準備失敗保留原 binding。point 已建立但安裝失敗時回報 `PointBindingError`，保留合法 point。SoC、device 與獨立 predictor 保留各自能力。

列 point 時只投影 description，availability 另判參數文件可讀且能解析成 owner 文件結構，保留 header 與目前 schema version 檢查，不讀 library 或 aliases。
局部 leaf／component 格式問題在使用或寫入時報錯，不讓整個 point 不可用。
讀不到或解析不了的 point 只將該列標為 unavailable 並保存路徑與錯誤。
Entry 保留 disabled row、不可當 clone 來源與 tooltip，remote point.list 投影 available/error。
Availability 不作為 use_point、Load、Save 或其他讀取的額外前置條件。

三個 target setter 都經 resources owner 驗證。`set_parameter` 驗 value schema 與 metadata 的 YAML 保存表示；metadata 是 caller 的 opaque mapping，setter 不解讀 key，也不查來源。`set_module`／`set_waveform` 驗 library spec，不建立模組來源，也不查 ledger。`DocumentSetRef(entry_name, point=None)` 指向 global 文件，point 有 label 時指向該 point。這個位置值不含 kind、handle 或 session generation，兩種 scope 使用同一套單檔交易。目前 target 成功寫入後先安裝固定投影與版本，再發一個 MD／ML fact，保留焦點與 binding ID。同 entry 的非作用中目標可獨立寫入，不改目前投影；舊 capture 保持隔離。

`ContextService.apply_writeback` 驗證 caller 明示的 entry／point target，再綁定資源交 [共用 executor](../../resources/entry/README.md#records-ledger)。
Executor 追加 accepted 後依序提交資產、參數、library 與逐筆 records。成功前綴與 accepted event 保留，首錯停止，不自動建點、回滾或重試。
每個已提交文件只發布一次。資產組共用 entry 的 `arb_waveforms` 版本，完成整組或 I/O 失敗但留下已確認前綴時加一。

Global 寫入不要求選 point；detached target 不改目前 selection。
Receipt 的 committed index 保留供應位置，不用成功項目數切供應序前綴。
Application 的 proposal、目的地與 receipt 契約見 [writeback owner](../app/measure/writeback/README.md)。

`ArbWaveformPort.set_formula` 將 recipe 與渲染後的 I/Q 樣本寫入目前 entry。成功寫入才將 `arb_waveforms` 版本加一。FAST-DRAG 用 `overwrite=False`。若 key 已被占用，回報 `data_key_exists`，版本不變。

模板綁定由呼叫端在 `Template.bindings` 明填。
Inspect 的 New 使用所選 Destination 的固定 capture，以其中的同名 alias 解析目標填入 bindings。缺少、無法解析或綁定清單的 placeholder 顯示單一名稱綁定錯誤並停用 Create，切換範本重新載入。
其他 library 新建 caller 仍須明填，缺 binding 在展開時報 `ValueError`。Measure RPC 的建立 caller 也使用固定 capture 的同名 resolved aliases，缺列或未綁定時先指名所需 alias，不由 entry 名稱推測角色。

## Context、session environment 與 Run snapshot

- **Entry 與 point** 的持久資源由 [`resources.entry`](../../resources/entry/README.md) 管理，module library 由 [`resources.context`](../../resources/context/README.md) 管理。Session 不重建文件版面，也不在清除選取時刪除資源。
- **DocumentSetCapture** 是隔離的參數／library／storage 投影。Live factory `from_set(active_set, target=..., roles=..., storage=...)` 捕捉已安裝組的參數與 library。Caller 以 `capture_storage(view)` 從參數來源取得 storage，再明確交給 factory；`bind_aliases` 固定該組已准入的 alias 觀察。`DocumentSetRef` 以目前 Result root 內的資料夾名稱標識來源，不以 UUID 判斷歸屬。`bind_aliases` 固定當次有序 rows。GUI callers 使用空 declarations，Notebook 保留自己的 role kind 契約。`lookup`／`lookup_point`／`value` 讀裸 `$alias` 時回傳名稱字串或有序名稱清單。`resolve_path` 與 `$alias.path` 只接受單一名稱，遇清單明確拒絕。Bare concrete paths 使用獨立 namespace。名稱不參與數值算術或插值。未綁 alias 可留在 capture；實際讀取才指名失敗，不代用同名元件。讀取不 refresh、不讀 YAML，也不跟隨後續全域修改。Run／storage 的 names 投影包含表中所有已綁 rows，也包含自訂 alias。空列略過。Device 名稱不必在 `point.components` 或裝置表中。歷史 fixed names 不重新展開 alias；元件欄位的有效性仍由其讀取 owner 檢查。
- `DocumentSetCapture.empty()` 提供沒有 target、storage 或 general 的空分析內容。獨立 `parameter_capture.capture_parameters()` adapter 將內容交給 experiment 的具名 `ParameterSnapshot` 保存 point、library 與 alias，底層 Form 使用的 DocumentSetCapture 不依賴 experiment。`restore_parameters()` 不讀 live 檔案，也不授予持久寫入能力。Snapshot 中未使用的欄位保持 opaque，資源與 alias owner 在讀取時才驗證請求的部分。
- `DocumentSetCapture.component(name_or_alias)` 完整投影單一 component，執行 model validators 與跨欄位檢查。普通 leaf read 不執行 model validators，欄位 default 與 field validators 仍適用。Mux 與 FTF 的 group consumer 使用完整投影檢查接線與成員長度，不驗其他未用元件。
- **Module slot 錯誤** 由 `parameters.ModuleSlotError(AttributeError)` 區分 unset／dangling slot 與 source 故障。`DocumentSetCapture.library_key` 與沿 slot 的 leaf lookup 保留 slot 路徑和原因。`has_library_key(path)` 對固定來源查詢 root 或 slot 是否存在，不 materialize；缺 root、unset／dangling slot 或缺／未綁 alias 回 False，語法、其他 alias 錯誤與來源故障仍 raise。Form factory 的 `ctx.has(ref)` 共用這個 owner 查詢。Expression 只轉譯這個明確型別為 `ExpressionError`。Tab 保留 Invalid cfg 並停用 Run，ordinary `AttributeError` 與其他 source 故障仍向外傳遞。
- `snapshot_value(path)` 將 document 路徑交給資源 owner，只讀驗所選部分。`summarized_document(describe)` 保留 point 的欄位檢查，但不消費只描述形狀的 sequence elements。完整 `whole_document()` 仍驗證整份 point。`bind_aliases` 保留來源故障，實際投影才回報所需來源的錯誤。Point、general 與 alias 讀取不因未用的 library source fault 失敗，library lookup 實際使用時才回報該來源故障。空 declarations 的 `bind_roles` 不讀 components 或來源，回傳的 capture 保留診斷。非空 declarations 保留完整 components 投影，供既有 kind／via 推論使用。
- **Alias 瀏覽投影** 使用 `DocumentSetCapture.resolved_aliases()`，回傳有序 `ResolvedAliasRow(alias, value, resolved, error)`。它保留 authored softlinks，對固定 point 使用既有 resolver，不沿用 consumer kind 限制。只有單列 `RoleResolutionError` 變成 resolved=None 與 error；source/readability 失敗仍拒絕整個讀取，不從 live 表或檔案補值。
- Alias 保存目前工作焦點，parameters 保存元件事實。慣例列 `participants` 可寫 `[Q3, Q1]` 或 `[$qubit.resonator, Q1]`。`AliasValue = str | list[str]` 由 resources 擁有，session rows、事件、YAML、remote 與 Run metadata 共用它。`resources.entry.alias_table.AliasTable` 逐元素驗證語法與 earlier-row links，讀取保持順序，不展開巢狀清單。空字串與空清單皆未綁；缺列與未綁在讀取時報錯。非空清單中的錯誤元素拒絕整次讀取，不忽略、不取首項。空列維持 `Alias is not bound`；非空清單的未綁元素以 `Alias list element is not bound` 區分，診斷保留零起算位置、原值與錯誤原因。領域預設只可對缺列或空值回退，不能對壞元素回退。Inspect Value 欄接受 YAML flow list，Apply 後重開仍顯示清單。名稱轉 tone index 不屬於通用 alias owner，見 ADR-0063、ADR-0065。
- 作用中文件組的 alias 表由 `ContextService` 持有。`AliasTable` 原子驗證整批語法與重名，拒絕引用自身或後列。`gui.session` 將 `AliasSyntaxError` 轉譯為 `InvalidInputError(alias_invalid)`。元件與 device 使用同一張表，GUI 不做 kind 或裝置可用性檢查。Notebook 的顯式元件 consumer 仍可要求 kind。
  解析失敗的 `RoleResolutionError` 訊息以 `$alias` 指名：未定義時請使用者在 Aliases 新增，未綁定時請使用者綁定，link 鏈停在空列時指名該列。Link 欄位缺失、目標不是名稱與 kind 不符也各自說明原因。`reason` 維持 `Unknown alias`、`Alias is not bound` 等短分類，供 caller 比對；只有訊息文字給使用者看。Expression 的裸 `$alias` 讀取直接沿用這段訊息，原樣呈現。
  `apply_alias_rows(rows, point=None)` 先驗整表，再原子保存 global aliases.yaml。明確傳 focus point label 才寫該 point。其他 label 在讀寫前拒絕。成功後安裝 rows 與確切 revision，再發布 fact。未開 entry 時以 `FailedPreconditionError(no_context)` 拒絕，不暫存 rows，也不自動開 entry。Startup 先開 entry，再呼叫 `ctx.context.apply_alias_rows(rows)`。建構參數不提供 alias 初值或 presets。
  Install、point 切換與 strict reload 以 `entry.aliases(point)` 開候選，不 refresh 已安裝 handle。Strict reload 先驗檔案格式與 AliasTable 語法，通過才一起安裝 handle、表與 revision，再發布 fact。失敗丟棄候選，不改已安裝組。Save 重用已安裝 handle，保留缺檔衝突與 Inspect dirty draft 檢查。非作用中 global reload 不改 point 或既有 capture，只發 file status。
  開 entry 載入 global alias，clear 清空 alias；每次選取或建立 point 都載入該 point 的表。缺檔、空表與空列不自填，也不回退 global 表。格式、版本、結構與 alias 語法錯誤不擋 point 選取或裸參數／library 讀寫。Session 保存當次原錯與 observed bytes hash，固定 capture 的 alias 讀取與投影才報原錯。修正後 reload 或 Apply 可安裝有效表，既有 capture 仍保留舊錯。Inspect 完成有效儲存格編輯後自動保存。失敗保留輸入與舊表，切換條目或關閉直接丟棄未提交輸入。
  公開 `read_context(point=None, aliases=None)` 預設選 global，明確傳目前 focus label 才選 point。每次固定 point/library/storage 與全表，GUI 不要求 consumer declarations 或 kind 檢查。`aliases={"qubit": "Q2"}` 只覆寫該次 capture 的具名列，保留 dependent authored links，不改全域 rows、版本或 selection。EMPTY 沿 `no_context` 失敗，缺或未綁定的 `$alias` 在讀取時指名報錯。
  固定 target 的即時查詢 `read_target(target, roles=...)` 只開該 target 的 parameters／library，不讀 aliases。它以公開 `DocumentSetCapture` constructor 建 capture，不捕捉已安裝文件組。查詢讀當下磁碟值，使用已固定的 names，不展開目前全表，也不改 selection、版本或事件。Aliases 路徑壞掉不擋這項查詢。GUI adapter 不宣告角色，Tab、Run 與 Load 直接使用 alias-aware capture。App 的 EMPTY 無 override 讀取回 None，保留 context-free 與 deferred 路徑。非空 overrides 仍拒絕 no_context。省略 overrides、None 與 {} 等價。Notebook 的 role resolver 與 via 保留原契約。
- **SessionEnv** 是已發布的 session environment。Readiness 分為 EMPTY、GLOBAL、POINT。開 entry 即是 GLOBAL，use_point(label) 切到 POINT，use_point(None) 回 GLOBAL，clear_context 關閉 entry 才回 EMPTY。EMPTY 的 `parameters` 是 None。GLOBAL 與 POINT 都持有無 consumer roles 的固定 `DocumentSetCapture`，且 `has_context()`／`is_active()` 都回 True。Global 的 `active_label` 為 None。它不提供 md/ml 欄位；SoC 與 cached value sources 保持各自 owner。
- **作用中檔案版本**：`ContextService.get_file_revisions()` 依參數、library、aliases 順序回作用中文件的絕對路徑與原始 bytes SHA-256。未開 entry 回空 tuple；GLOBAL 與 POINT 都有三筆。缺少 library 或 aliases 檔時回 revision=None，讀取不建檔。Global 與 point library 都在首次非空 edit 才建立。Aliases 的 hash 對應當次觀察到的 bytes，不保證內容有效。查詢不讀磁碟。`entry.info` 與 MCP `status` 將這份快取投影為 `files`。失敗不更新已安裝版本。
- **已安裝文件與 Inspect**：`get_installed_file_revisions()` 先列作用中三筆，POINT 時再列 entry 三筆。Watcher 以這份快取監看全部已安裝目錄，100 ms 去抖後批次比對 hash。`read_context()` 與 `get_alias_rows()` 只讀已安裝的 entry 內容，不讀磁碟候選，也不繞過 holder pending。非作用中的 entry reload 只發布 file status。明確 entry 寫入先更新同一組 cache 與 revision，再發布 `EntryDocumentsChangedPayload`。兩者都不推進 active content version，也不改作用中 point 或舊 capture。Inspect 的乾淨頁面讀新 cache；dirty draft 保留原值與原 revision，提交仍須通過衝突檢查。
- **Run snapshot** 是依該次 Run 契約捕捉的輸入，接受後不因後續編輯或 refresh 改用新的 cfg。持有 live `SessionEnv` 不等於持有這份不可變證據；SoC、driver 等 live handles 也不作為普通資料整包凍結。

DeviceState.info 與 ValueSourceBinder 的 device sources 是已發布 cache，供 dialog、defaults 與 resolve-once 輸入使用，不是 Run 的控制命令或硬體 snapshot。GUI Run 框架在 hardware lease 後、adapter.run 前讀一次全部已連線 device 的 get_info。任一讀取失敗拒絕 Run，不以 cache 補值；無 device 記 `{}`。這份實驗前 snapshot 由 RunMetadata 組裝後，以 JSON 保存到 record.metadata，後續 sweep 或 Save 不重讀、不改寫。實驗層 helpers 操作選定 driver，RunContext 不提供 setters。DeviceService 的獨立手動 setup 與 best-effort poll 保留各自責任，不代替 Run snapshot。Run 終局後，host 另請 DeviceService 在背景讀一次已連線儀器。成功讀取由 State owner 更新 cache，失敗台保留原 cache，不改寫固定 snapshot、run 終局或 lease。

## 結構

`ModuleEntryForm` 保留開啟時的 metadata，包括仍是原 family 的 inline 子 module。編輯一般欄位時，產出的 Spec 同時帶 metadata。
`metadata()` 回傳根 module 的 metadata 副本，`replace_metadata(mapping)` 替換整份草稿，`set_metadata_key(key, value)` 只設定該 key。
不合法的值不改草稿。新條目從空 metadata 開始。Caller 把 `replace(source, name)` 回傳的 `LibraryChange` 交給 `apply_library_change`，一次提交完整 Spec。

Inspect 的 Modules 頁在 module 表單下方顯示 Metadata，waveform 不顯示。唯讀時仍可複製摘要，但不能開啟 `Edit…`。
Key／Value 彈窗用 YAML flow 輸入，值由 cfg_model 驗證。OK 經原來的 library replace 提交，保留已保存的表單欄位及原來的寫入位置。寫入失敗時保留彈窗輸入；Cancel、Esc 和關窗不提交。
[Writeback 的 module Edit](../app/measure/writeback/README.md#dialog-lifetime) 使用同一個區塊和彈窗，但 Apply Selected 才寫 library。

`persistence.py` 是 app-neutral、強型別的 single-file caretaker；app 注入 codec 並保留
schema/version/trigger policy，shared 層不依賴 Pydantic、Qt、cfg 或 app module。
預設存放於 `utils.cache.user_cache_root()/gui`，與 session discovery 共用 user cache 根目錄。
`ZCU_TOOLS_CACHE_DIR` 指定非空絕對根路徑，空字串或相對路徑會在建立 caretaker 時 raise ValueError。
顯式 `cache_dir` 仍直接指定保存目錄，不讀取這個 override。
根目錄的 platformdirs 預設與 tempdir fallback 見 [utils README](../../utils/README.md#user-cache-root)。
JSON／UTF-8 或 codec 格式錯誤時，caretaker 以 defaults 開啟，透過
`RestoreOutcome.load_error` 交給 host 顯示。載入不改寫或備份原檔，正常保存時機不變。
Provider 和其他 restore 故障仍傳播。Measure 的 framework caretaker 只保存 `measure_layout_v1.json` 的視窗尺寸與左面板寬度，不保存、還原或遷移 SoC、devices、entry／point、tabs／input。Session preferences 是目前程序的 Entry／SoC 預填值，不負責 domain session 檔案。Workspace 快照與 FormInput reload 只在 RAM 中重建，不是持久 session schema，見 ADR-0063、ADR-0064、ADR-0079。

Measure 的預設 zcu_lab 腳本自行保存 user cache，依序嘗試連線 SoC、devices，再開 entry／point 與帶 input 的 tabs。失敗的 device 可 remember 為未連線列；略過的 tabs 不延後等待來源。Entry 與 point 各有自己的 `aliases.yaml`。開 entry 或選 point 載入對應表，Inspect 保存所選 Destination，預設腳本不另存或恢復 alias。Session 只提供 live read/build 能力，不選擇保存領域或讀取腳本檔案。腳本選擇與背景 runner 屬 [measure app](../app/measure/README.md)。

```
session/
├── types.py            — SocProtocol/SocCfgProtocol/SocHandle/SocCfgHandle/ContextReadiness/SessionEnv（P-a 值型別）
├── aliases.py          — AliasSnapshot 保存已驗證的表或延後回報的錯誤。scalar_alias_bindings 集中 template placeholder 的 scalar admission，Controller 與 NewEntryDialog 各自呈現 missing 訊息
├── events.py           — SessionEvent enum + SessionPayload base + 11 payload（Md/Ml/ContextSwitched/Soc/Device{Changed,SetupStarted,SetupFinished} + GateChanged/ConnectionFinished/DeviceOperationFinished）
├── device_models.py    — Device requests 與 read projections 的正式 owner，供 service、control facets、dialogs 與 remote 共用；DeviceSnapshot.info 是 cached reference，不是深層不可變的硬體 snapshot
├── state.py            — SessionState（session_env+devices/DeviceState+preferences/SessionPreferences+shared VersionTable+device mutators）；DeviceStatus
├── ports.py            — session service 依賴的 driven-adapter/seam ports：ExclusionGate(+OperationKind/OperationConflictError)、OwnerScheduler（owner-loop post/call/probe）、BackgroundExecutor（純 off-main 執行器，`submit(work,*,run_in_pool,on_done,on_error)` 無 scopes 參數）、ProgressHub、ProgressEvent/Kind/Transport、DeviceProtocol 與 DriverFactoryPort、DeviceRegistryPort（production 使用 session-owned DeviceManager，測試注入 in-memory fake，ADR-0066）、ContextReadPort、ProjectContextPort
├── hardware_gate.py    — RunBlocksHardwareGate：量測硬體互斥矩陣（RUN 擋 RUN/SoC/device mutation；device mutation 依 resource id 互斥；SoC connect 擋 RUN/SoC）；每個lease另保存captured origin、human note與monotonic start，register/release emit `GateChangedPayload`，`snapshot()`只投影active duration、不曝露raw epoch
├── operation_handles.py— OperationHandles（async Handle/Cancel facet，零 kind）+ per-op OperationChannel（單一有序事件 FIFO Settled/Stop，ADR-0066）+ captured EventOrigin operation record；`create(cancel_hook=, origin=)`要求caller顯式capture，`event_origin(token)`在live/retained-done record上投影string operation id；`has_cancel_hook`/channel.`can_cancel` 提供一般取消能力查詢；cancel hook例外只log，Stop事件仍入列且cancel_all繼續處理其它operation
├── operation_runner.py — OperationInfrastructure（app 組裝的 gate/background/runner/handles 明示注入組，不建立 owner 或改 operation policy）；OperationRunner（唯一 kind-agnostic operation 生命週期機制，ADR-0066：ensure_can_start→create→register→progress factory→submit→終局 settle）+ OperationSpec（各 op 把領域 policy 交給 runner）；`open_lease` 提供可跨 callback 保留的 token／settle／origin，`inline` 包裝 lexical 同步 body；lease lifetime 不保留 ambient origin，callback 只在執行期間進入 captured origin。run/analyze/device/SoC-connect 都是它的 client，runner 只認 port 不認行為，並隔離 terminal callback / cleanup 例外，確保 handle settle 與 exclusion release 仍 best-effort 執行；duplicate settle 是 logged no-op，不重複 cleanup 但會暴露 policy bug
├── scopes.py           — progress_ambient（session 層的 pbar ContextVar，無 Qt，ADR-0066）。Figure 使用 operation-owned Plots，不透過 ambient scope
├── device_control.py   — DeviceControlPort + DeviceControlFacet：device lifecycle/query/progress/event-subscription 的窄 control facet（DeviceService + ProgressService + BaseEventBus），供 shared DeviceDialog、PredictorDialog 與 main remote device handler 使用；cached numeric device-value query 只讀 State，不做 live hardware read；`poll_device_info()` 是可能更新 cache 的 live refresh，`try_poll_device_info() -> bool` 讓 guarded app / UI 明確取得 refresh 是否送出；不提供參數容器讀取
├── predictor_control.py — PredictorControlPort：PredictorService 直接提供 explicit-parameter queries 與 entry predictor file selection，供 dialog 與 remote 使用
├── progress_control.py — ProgressControlPort + ProgressControlFacet：owner-keyed progress subscribe/query 的窄 control facet（ProgressService），供 app-local run UI 使用；operation-id progress 查詢仍留在 app controller/remote operation handler
├── context_control.py  — ContextControlPort：ContextService 直接實作的窄契約，提供固定 parameter read、entry/point cached queries、全域 alias 表讀寫與 value-source。Alias Apply 一律 write-through，point=None 固定寫 global，未開 entry 時拒絕。單檔 reload、revision 檢查與同步狀態也經此介面使用。
├── library_entry.py    — LibraryEntryForm（Module／Waveform 兩個 family）、open_library_entry 與 new_library_entry：以共用 Form 生成器從持久 Spec 建表單，建立時固定 FormEnv 與 arb data 選項，選項包含 host 提供的 key 和載入內容已填的 arb data key；子項 library key 保持 key，文字欄位 expression 在 result 時求成數字；put／replace 產生 LibraryChange，交 apply_library_change 寫入開啟時的 target。不依賴 app，writeback 也用同一建構方式。範本新建經公開 template_input，保留其 specialized input model 建新 State，Expr 與 Slot 解析由生成器負責
├── arb_waveform.py     — ArbWaveformPort／ArbWaveformKeys：entry-scoped arb 資產的 host 中立 port 與 preview 結果型別；session service 實作，共用 ARB 對話框、Inspect 與各 host 的 remote 面使用
├── entry_control.py    — EntryControlPort／EntryControlFacet 擁有 entry open/new、point use/new 與 cached Entry prefill，公開 devices facet 供 cached label 建議。
├── soc_control.py      — SocControlPort／SocControlFacet 獨立提供連線、connection preferences 與 soccfg 查詢；SocControlFacet 持有單一可替換的連線完成訂閱
├── expression.py       — simpleeval 共用求值引擎，封裝函式／算子白名單、AST／數值大小限制及固定 DocumentSetCapture 查詢。裸 `$alias` 求值為名稱 str，不接受字串算術或插值。數值 `evaluate_scalar_expr` 保留 int/float/complex，`evaluate_numeric_expr` 在 real-only 邊界拒絕 complex；`**` 為冪次，`^` 沿用原生 XOR。函式為 sin/cos/tan/sqrt/exp/log/log10/abs/min/max，常數 pi/e；math 函式不自動轉 cmath。min/max 至少接受兩個數值參數，複數等無原生排序的值報 ExpressionError，不接受單一 iterable。下標以整數（不含 bool／float，可為負數）讀 list、以字串讀 mapping，index／key 可為運算式，例如 `$mux.wiring.ro_ch[0]` 與 `$qubit.flux.period[$qubit.flux_dev]`。字串 literal 與 captured path 字串只供下標 key，不參與算術；裸 `$alias` 名稱仍只接受獨立求值。容器只作中間值，最終值仍遵守數值契約。越界、缺 key 與錯容器／key 型別報 ExpressionError；來源故障原樣傳遞。Form 初值失敗時依既有規則留空必填，seed_sources 保存完整原文及 available／missing 狀態。AST、數值大小與資源限制不變，不開放 Python attribute、任意 call 或 slice。引用到的保留名稱若與來源衝突則拒絕。EvalRef 是 apply-time resolve marker，不持久化。
├── value_lookup.py     — read-only value source lookup（`ValueLookup`/`ValueRegistry`/owner-scoped replace/unregister/`ValueRef` resolve-once helpers）；純 session leaf，provider 來源由 service binder 負責，使用端只見 lookup
├── pbar_host.py        — ProgressBar(worker)/ProgressBarModel(主線程 SSOT)，Qt-free；worker API 同時支援 incremental `update(delta)` 與 absolute `set_progress(n)`
├── devices/            — 明確登錄的儀器 adapters；base 使用 ports.DeviceProtocol，定義 panel 契約與 bias_source/user_connectable 能力。各儀器 module 同檔保存 adapter 與專屬 Qt panel，service 和 dialog 共用同一 catalog，未知 type 不建立 driver 或專屬 panel
├── adapters/
│   ├── file_watcher.py — FileWatcher：以同一 watcher 監看已安裝的 global／point 目錄，QTimer 去抖後交 ContextService 比對 hash。flush 可同步排空去抖，close 解除 timer、目錄監看與 binding 訂閱。宿主注入執行時 reload admission，不由 session 讀取 app authority。
│   ├── manual_owner_scheduler.py — ManualOwnerScheduler（headless/test owner queue，由建立它的owner thread明確pump）
│   ├── thread_pool_background.py — ThreadPoolBackgroundExecutor（純threading worker，terminal delivery經OwnerScheduler回owner；quiesce等待worker與delivery ack）
│   ├── qt_owner_scheduler.py — QtOwnerScheduler（queued-signal owner-loop adapter）
│   ├── qt_background.py — BackgroundRunner（Qt runtime background adapter）
│   ├── qt_progress_transport.py — QtProgressTransport（worker→主線程 progress marshal，queued signal；app-agnostic）
│   └── qt_shutdown_driver.py — QtShutdownDriver（shared QTimer driving adapter，輪詢 ShutdownCoordinator，供 measure closeEvent 使用；QTimer tick/close callback 例外被 adapter 邊界 log 並 guarded close）
├── services/
│   ├── connection.py   — SoCConnectionService（SoC connect op；硬體 facet、OperationRunner client、cancel_hook=None 無 cancellation point；終局經typed `ConnectionFinishedPayload`，無Qt）
│   ├── predictor.py — Independent simulator queries and entry predictor file listing/loading through resources.predictor_file.
│   ├── context.py      — ContextService：owner-thread entry/point binding、固定 parameter capture、全域 alias、source facts 與目前 entry 的 ledger capability。current_point_label 只讀已安裝的 selection，未選時回 None，不做 I/O。reload_file 驗證單檔候選，安裝後才發布 FILE_CHANGED；作用中文件另發布內容 fact。非法候選只發布 error，未獲 admission 的 watcher 只發布 pending，兩者都不改資源或既有 capture
│   ├── file_sync.py — FileSync：集中已安裝版本與磁碟 hash 的比較、草稿 revision 檢查及觀察狀態。reload 比對 installed base；check_file_revision 比對磁碟。資源格式驗證與安裝仍由 ContextService 決定，切 point 清除舊觀察
│   ├── context_writeback.py — ContextWritebackTarget：把固定 entry／point 綁到有序 writeback，資產組共用 entry 的 arb_waveforms 版本，不增加交易或重試
│   ├── device.py       — DeviceService（connect/disconnect/setup off-main，**全 port 注入**：gate/bg/progress 必傳；connect/disconnect終局用`DeviceOperationFinishedPayload`，setup重用`DeviceSetupFinishedPayload`，無Qt）；`get_device_unit` 讀有效 YOKO／Fake cached Info 的 `value_unit`，分別為 A／V 與 native；缺 Info 的 UI／snapshot 標 none，不按 type 推測單位；strict binding 缺 Info 拋指名 device 的 `DeviceRegistrationError`，這些查詢不讀硬體、不改 connected／offline 狀態；`poll_device_info(name)` = best-effort off-main live-read（worker 純讀 driver、on_done 主線做 cache 比對+bump+DEVICE_CHANGED；memory-only/connect/disconnect skip，setup/ramp 允許 current-value refresh；單次讀失敗吞掉，不寫 State 於 worker）
│   ├── project_settings.py — ProjectSettingsService：以明確 result/Database roots 呼叫 ResultEntry.open/create，再交 ContextService.install_entry；記住的 entry/connection/device preferences 不證明來源已開啟。App Controller 直接向此 service 查詢記住的左面板寬度
│   ├── progress.py     — ProgressService（per-operation pbar 容器 + bound factory，吃 ProgressTransport；**共用**，非 app-held；owner listener 例外逐一 log 並隔離，壞 listener 會 detach，不阻斷其他 listener 或 terminal cleanup）
│   ├── shutdown.py     — ShutdownCoordinator（Qt-free cancel-all + poll state machine，吃 OperationHandles，ADR-0066；QTimer driver 在 adapters/）
│   ├── arb_waveform.py — ArbWaveformService：只依賴 SessionState，資產根目錄直接使用目前 entry 的 database path 下的 `arb_waveforms`；每次成功寫入 bump 共用 `arb_waveforms` version 一次；未設 project 時 list 回空，其他操作拒絕 no_project
│   ├── value_sources.py — ValueSourceBinder：訂閱 Context/Device event，把 live SessionState 投影註冊進 `ValueRegistry`；provider 只讀 cached state（device value 只看 `DeviceState.info`，不 poll hardware），並用 owner-level replace/unregister 維護 lifecycle
│   └── build.py        — SessionServices bundle 與 build_session_services：組裝 owning services/facets（含 arb_waveform），從 project_root 注入 result/Database roots，明確注入 entry-scoped asset binder
└── ui/                 — 共用 dialog，依賴各 domain 的窄 control ports
    ├── progress_bar.py   — LightweightProgressBar（native-free QWidget；`setValue` 只更新狀態並排程 repaint，避免高頻 progress 卡在 `QProgressBar.setValue`）
    ├── progress_stack.py — ProgressStack widget（唯一拉 Qt 的 progress 件；高頻 render 只對變更過的 maximum/format/value 寫入 LightweightProgressBar；可注入 profiling callback 拆量 derive / value writes）
    ├── alias_panel.py — AliasPanel：Inspect 的 Aliases 頁。每次儲存格完成編輯或 Remove 後，將有效有序 rows 經 ContextControlPort 原子保存。Add 的空列只留在畫面；無效列標紅。唯讀解析欄投影已安裝表。寫入失敗顯示 inline error，保留輸入與舊檔案。切換 point 丟棄未提交輸入，revision 衝突沿 FileBanner 的 Keep／Reload 流程
    ├── component_tree.py — ComponentTreeWidget：Field／Value／Unit／Metadata 四欄樹，Metadata 以單行 flow YAML 與多行 tooltip 顯示 caller 的 opaque mapping，不解讀 key；依 `component_field_specs` 列出全部欄位（未設定顯示 `(unset)`），Value 就地編輯；父欄位未設定時寫入最淺一層未設定祖先的巢狀 mapping。寫入走 owner，UI 不直接寫文件
    ├── soc_dialog.py — SocDialog 以 SocControlPort 提供 IP、Port、Connect、連線狀態與 soccfg 瀏覽。每次 explicit show 從 session cache 預填 connection preferences 並同步連線狀態與 soccfg，Disconnected 時清除舊內容；可見期間由 SocChanged 更新
    ├── entry_dialog.py — EntryDialog 由上到下為 Result entry、Working points 清單與 New working point；拉高視窗只增加清單高度。New entry／Open 與 point Switch／Create 都交既有 owner。Working points 清單包含 Global，選取它回到 global 文件組。Create 提交 Label、Mode、Clone from 與 Description。Mode 預設 inherit，繼承 global 三檔；empty 只建最小有效 parameters；clone 必須帶來源，其他模式禁止帶來源。Track device 只用 cached value＋unit 建議可修改的 Label，不讀硬體、不綁裝置。Reopen 使用 cached queries，不切 binding、不連硬體
    ├── device_dialog.py  — 設備管理；吃 `DeviceControlPort` + 獨立 parameter provider，eval mode apply-time resolve 不污染 device facet；專屬 panel 由 device adapter 建立並按需保留；host 可切 `set_read_only(read_only=True)` 進 inspection mode：Add/Drop/Apply/Reconnect/Stop 與 panel edit controls 禁用，Refresh、selection、poll、Close 保持可用；dialog-scoped + selection-scoped QTimer（1s）對當前選取 device 呼 `try_poll_device_info`，結果經 DEVICE_CHANGED 流回並保留目前選取；timer 僅可見+有選取時跑，hide/close/無選取即停（不常駐、不全 device 輪詢）
    ├── predictor_dialog.py — Detached energy/frame trials and local Calibrate. Calibration adds the shared result's Phi0 correction to the current offset and displays actual MHz/clamped. Save as writes v2; other edits never write the source or a component.
    ├── predictor_parameters.py — PredictorParameterEditor：持有 model／nullable 參數控件、已知欄位與宿主傳入的編輯狀態，以及顯式 file 預填。完整替換以同步 callback 通知 dialog，保留立即刷新與 cache 保存次序及例外傳遞。
    ├── predictor_flux.py — PredictorFluxEditor：檔案決定儀器列、signed periods 與各台單位，操作者編輯 offset／native 值並單選橫軸。缺 cache 的值留白，查詢時指名拒絕。
    ├── predictor_curves.py — PredictorCurveTabs：持有三張 canvas、toolbars、matrix capability 與跨圖 marker／highlight／xlim。CurveCoordinates 明示 frame、橫軸與固定儀器值；以公開 Service requests 查詢，不保留物理模型。
    ├── predictor_canvas.py — PredictorCurveCanvas：f_ij 曲線 over device value（雙 x 軸 flux/value）+ 可拖動 flux 垂線（方案 B：marker 不折、出窗平移）；支援多條 transition 同時 highlight；host 可關閉 marker interaction 讓 live view 只由外部 value 驅動；主線程同步繪圖不需 marshal
    ├── inspect_dialog.py — InspectDialog：各 host 共用的 Inspect。Parameters 是元件樹。Modules 使用固定 capture 的 FormEditor，在 Enter、一般 focus loss、改下拉或勾選時，以一次 replace 保存 Name 與有效 Spec；本頁停用文字 idle commit。成功保留表單與焦點，失敗顯示 inline error 並保留輸入。Aliases 由 AliasPanel 編輯。切換條目、point 或關閉不詢問，直接丟棄未提交輸入。三頁沒有 revert 或 undo。三頁的 Destination 列 Global 與目前 point 名，GLOBAL 只有 Global。New 使用共用 NewEntryDialog，固定選取範本時的 scope，Create 寫同一 scope。唯讀鎖住輸入，仍可讀取、捲動與折疊
    ├── new_entry_dialog.py — NewEntryDialog：Inspect 的 New。每次選範本讀一次 capture，從 cfg_model 的 TemplateDef.placeholder_names() 讀取佔位符名稱，以所選 Destination 的同名 alias 解析目標綁定，再用 new_library_entry 建新 State 與 FormEditor。缺少或未解析的 alias 逐名顯示，停用 Create；切換範本可恢復。欄位、折疊與捲動回範本初始；只保留使用者打過的 Name，未打時建議 default_name 並在同 family 內加 _2、_3 去重。Create 經 apply_library_change put，被拒時經 presenter 報錯並留在對話框
    └── arb_waveform_dialog.py — ArbWaveformDialog：arb 資產管理對話框，只收 ArbWaveformPort。Measure 經具名 `arb_waveform` dialog 開，workflows 直接開同一類別
```

共用 Entry、SoC、Inspect、Devices 與 ARB 對話框由宿主呼叫 `set_read_only` 決定是否可編輯。Entry 唯讀時保留 point 選取、description、paths、查詢刷新與 Close，停用 entry／point 提交。SoC 唯讀時停用 IP、Port 與 Connect，保留 soccfg 瀏覽與 Close。宿主持有唯讀狀態，連線完成與事件刷新後仍維持鎖定。ARB 唯讀時停用編輯與 Save，保留鎖前草稿；asset 選取、Refresh、預覽與 Close 照常可用。解鎖後 Save 仍受驗證結果限制。Inspect 唯讀時「Arb Waveforms…」入口仍可按，ARB 依宿主規則以唯讀開啟。

`SoCConnectionService.install_soc(soc, soccfg, release=None)` 可在 owner thread 替換 board/config，
`uninstall_soc()` 發布空 pair。兩者走 SOC_CONNECT gate，Run 或 connect 中拒絕。
Session 記錄一般 SoC 安裝、替換與卸載，並發布當前 pair，不查板子來源。
已發布的板子都歸 service：被替換或卸載後執行該板子的 release 一次。自建連線用 `release_soc_proxy`，`install_soc(..., release=...)` 安裝的板子用呼叫端給的 release，沒給就不執行。Release 失敗記 log，不阻斷替換。

`DeviceService.register_device(name, driver)` 接受已建好的 BaseDevice，先讀 info，
成功後才接管並發布 cache。Live 同名拒絕，idle MEMORY_ONLY 可替換並保留 remember。
Run 或同名 mutation 中拒絕；失敗不接管或關閉候選 driver。通用 DriverFactoryPort
仍服務手動連線；注入 registry 可用 `publish_initial_devices()` 發布既有 drivers。
Live rows 優先於同名 remembered rows，其他 remembered rows 不自動連線。

Host 在工作 drain 及 caller callbacks 完成後呼叫 `close_all_devices()`。Measure 透過 `finish_close()` 共用此順序，script callbacks 在 owner thread 反序執行一次，單一失敗記 log 後繼續。Drain 逾時不先消耗 callbacks 或關閉硬體。
每台 driver 各嘗試一次，成功轉 MEMORY_ONLY，失敗保留 CONNECTED 與 error，最後
拋彙整 ExceptionGroup。Measure 的 `Controller.close()` 收尾背景工作，不關閉硬體。
`close_hardware()` 才先卸載 SoC 並執行其 release，再逐台關閉 driver。後者記錄關閉錯誤而不阻擋 GUI 結束，重呼不自動重試。
使用者不能手動新增 FakeDevice。Add Device 類型選單只列硬體 driver，
已登記 FakeDevice 仍使用專屬 panel。Adapter 的 `user_connectable=False` 只禁止
手動 Add Device。可信 caller 透過 `register_device()`、`publish_initial_devices()` 或
`register_remembered_devices()` 建立的既有 row，皆可經已知 adapter 在原 address
Reconnect，未連線改名後也相同。Reconnect 與手動新增分開 admission；未知 type
沒有預設 factory。
顯式 FakeDevice address 取回 process-shared instance，不重設設定或模型綁定。
Session 不載入 simulation environment，也不組裝模擬資源。

Device panel 保留原 mode 顯示與 output／value／rampstep 控制，不提供獨立 `value_unit` 編輯。完整 cfg 的單位由 Info 驗證，snapshot 與 recipe 沿同一儲存事實。

首次 device 連線失敗保留 `MEMORY_ONLY` snapshot 與 error，operation handle 回報 failed。
GUI 與 remote 查詢讀取同一個失敗原因。Dialog 保留失敗的名稱與 address，使用者修改 address 後可再次 Add Device。

## Disconnected device rename

`DeviceService.rename_device(old_name, new_name)` 在 owner loop 同次改名 idle `MEMORY_ONLY` row，提交後刷新 live value sources。Live device snapshots 與 value sources 立即反映新名。連線中或有進行中操作時拒絕，即使新舊名相同。空字串、全空白與名稱衝突也拒絕，不改任何狀態。其他名稱原樣保留，不新增字元限制。DeviceDialog 的 Rename 欄位與按鈕只在未連線且可編輯時啟用。改名不更新 alias、已開 tab 或歷史紀錄，見 ADR-0076。

## Analysis-only operations

Fluxdep search 重用 OperationRunner、OperationHandles 與 ProgressService。
Runner 的 gate／progress injection 可為 None。begin 在建立 handle 前拒絕缺少的必要 facet。
純分析不用注入硬體 gate。OperationSpec 的 optional on_opened hook 在 lease registration、progress notification
與 submit 前交出 token，讓 domain owner 先提交 admission。帶 exclusion 的 hook 只提交 owner
state，不通知 listeners 或呼叫 reentrant UI；無 exclusion 的分析 owner 可發布 activity。
Hook、registration、factory 或 submit 失敗時，runner 清理並重拋。
Measure client 保留自己的硬體 policy。

## Same-operation continuation

Domain owner 在 producer delivery 後可保留未 settle 的 operation，再以 `continue_operation`
提交下一個 producer。Runner 重用同一 token、原始 event origin 與 settle closure，不新增
handle、lease、cancel hook 或 progress factory。Owner 負責 producer exclusivity 與 closure
歸屬；Runner 不另建 producer registry。同步 continuation submit 失敗保留 ownership，讓 owner
重試或終結。Worker failure 交給 terminal policy，escaping policy exception 則 settle failed。
最終清理仍經原來的 call-once closure，只 discard progress、settle handle、release lease 一次。

## Operation markers

`DeviceDialog` reads named driver activity through `DeviceControlPort` on the GUI
thread while visible. Each row uses the compact blue `●` during an operation and
for about one second after its last finish. Repeated short operations keep the
marker steady. Activity reads do not access hardware, rebuild selection, or decide
admission. Apply, experiments, remote callers and workflows share the same driver
observations. State-owned setup status still controls Stop and editing, separately
from these markers. The selected-device value poller keeps its independent lifetime.

## 關鍵設計

- **Add input lifetime**：ComponentTree 的 read-only mode 停用 Add。Local Add dialog 不接 control authority；modal 期間 remote adapter 拒絕 Local 接管。Finished 退休輸入，晚到 submit 不會重新寫入。

- **expected failure逐一opt in**：session service只讓caller可修正的concrete exceptions加入
  `ExpectedError` taxonomy；`OperationConflictError`、context validation、predictor readiness與
  value-lookup expected leaves攜帶typed category。`ValueLookupError` parent、`ProviderError`、
  SoC/device async terminal與registration failures保持unexpected，不因共同ancestry被降級
  （ADR-0068）。
- **app 注入 infra 經 port**：concrete `OperationGate`（衝突 policy，app-local）+ runtime-specific `BackgroundExecutor` 各自建；Qt composition 使用 `session/adapters/qt_background.py` 的 `BackgroundRunner`，headless composition 使用注入 `ManualOwnerScheduler` 的 `ThreadPoolBackgroundExecutor`。兩者都保留 shared-pool / dedicated-worker 語意，terminal callback 一律回 owner thread；具體 owner 可在 teardown 呼 `quiesce()` 等待 worker 與 terminal delivery。
  `SessionServices.runner: OperationRunner` 與 `SessionServices.progress: ProgressService`
  保留 build 輸入的同一 instances。共用 session 的 operation caller 從這份 bundle
  取用，不另傳 runner／progress。Composition root 仍建立基礎物件並注入 build。
  `build_session_services(operations=OperationInfrastructure(...), progress=...)`
  與 `DeviceService` 共用同一組 gate/background/runner/handles；具名組只轉交既有
  instances，不從 runner 反查 ports。Progress 仍獨立注入且原樣保留於 bundle。
  Operation policy、exclusion 與 owner-thread 契約不變。
  `tests/gui/session/test_headless_composition.py` 在同一程序穿過正式 build 與
  offline MockSoc success/cancel lifecycle，驗證無 `QApplication` 的 owner-thread、
  progress 與 exclusion 行為。`ProgressService`、`QtProgressTransport` 與
  `QtShutdownDriver` 是共用 session service/adapter。
  Session service 只依賴
  `ExclusionGate`、`BackgroundExecutor`、`ProgressHub` ports。
  `BackgroundExecutor` 只宣告 `submit`，`quiesce` 留在 concrete adapter。
- **ExclusionGate str-keyed**：session `OperationKind`（soc/device kinds）+ app 自己的 kind（measure `RUN`）用 wire 字串比較，故兩 enum 同一 gate。共享硬體互斥規則住在 `RunBlocksHardwareGate`，app-local gate 只保留 RUN kind 與 import boundary。
- **app 繼承/實作**：measure `State(SessionState)`；Controller 暴露 `entry_control: EntryControlPort` / `soc_control: SocControlPort` / `context_control: ContextControlPort` / `device_control: DeviceControlPort` / `predictor_control: PredictorControlPort` / `progress_control: ProgressControlPort` 供 shared dialog、main remote handler 與 app-local run UI 走窄 ports。Context 與 Predictor 直接使用 owner service；Device、Entry、Soc 保留組合 facet，Progress facet 不變。SessionServices 的 context_control／predictor_control 與各自 owner 是同一物件，欄位與參數仍標 Port 型別。
- **Inspect 元件樹**：`ComponentTreeWidget` 透過 ContextControlPort 讀取 global／point 文件並提交元件與參數命令。獨立的 general/ext 分支顯示所選文件的擴充欄位與巢狀 mapping，不把 general 當成 component。可定址欄位沿用 Value 就地編輯與唯讀限制。`ContextService` 擁有驗證與資源交易，widget 不寫檔。Global 文件編輯不改現有 point 或 alias 表。Modules 與 Aliases 在明確完成編輯時 write-through，Invalid 與 local parse error 不寫入。Modules 子項 library key 保持 key，Name 與 Spec 一次 replace 保存；Delete 先固定 capture 再確認。
- **Entry binding**：GUI Entry 和 remote entry.new/open 使用同一個 ProjectSettingsService。EntryInfo 提供目錄名稱與 result／database 絕對路徑，不帶 UUID。Open 只開既有 entry，New 明確建立。成功發布 entry metadata，不自選 point、不碰硬體。失敗保留舊 binding；New 已建資源而安裝失敗時保留 entry，以 Open 恢復，不重試 New
- **Entry 與 point**：ResultEntry 擁有 entry roots、global 與 points。ProjectSettingsService 只負責明確 open/new 與 preferences，ContextService 安裝 binding。Point 操作作用在目前 opened entry，不從 chip／qubit／resonator 推導身分。`ContextControlPort.get_fast_drag_designs_path()` 回傳 opened entry 的設計檔目錄，不建立目錄，也不要求選 point。
- **operation callback 邊界**：`OperationRunner` terminal delivery 會 catch/log policy callback 例外並把 operation settle failed；`settle()` 的 progress discard / handle settle / exclusion release 各自 best-effort 執行，避免 progress UI 或 cleanup 例外讓 handle 永遠 pending。第二次呼叫同一 settle closure 會記 error 並 no-op，讓 double-terminal policy bug 可診斷但不破壞 cleanup idempotence。`ProgressService` owner listener 逐一隔離，壞 listener 不阻斷其他 view 或 terminal cleanup。
- **共用層邊界**：types、events、operation_handles、ports、state、pbar_host 與 control facets 不依賴 Qt widgets。UI 和 Qt adapters 承接 Qt；headless composition 的行為由 `tests/gui/session/test_headless_composition.py` 驗證。Session 不反向依賴 app，由 `.importlinter` 的 `session-no-app` contract（C2）檢查，不把 composition 測試當成所有 leaf 的 import 禁令。
- **wire name 來源**：`SessionEvent.X` 的字串值即 wire event name；measure-gui 的 wire-name lock 測試（`test_remote_event_dialog_view.py`）鎖全集，搬移/改名 payload 不得動字串值。
- **`SessionEnv.values`**：只攜帶 read-only `ValueLookup` facade，供 default generation / resolve-once 讀目前 session 投影；`ContextService.list_value_sources/read_value_source` 是 GUI/remote 共用查詢面，mutable `ValueRegistry` 只在 session composition root / source binder 內使用。`ValueSourceBinder` 以 owner-scoped replace/unregister 維護 `context.*` / `project.*` / `device.<name>.*`；named device source 包含 `device.<name>.name` 與 cached info（如 `value`/`status`），device provider 只讀 cached `DeviceState.info`、不 poll hardware，也不推導 active/flux 語義。內部 `ValueRef`／`resolve_value_ref` 提供立即讀值的型別檢查。`SessionEnv` 仍是 live environment facade，不是 snapshot。

跨模組設計見 ADR-0067（shared session、event ownership、frontend 邊界、參數容器／library 寫入權威）、ADR-0065（cfg 編輯與 lowering）、ADR-0002（version table 與 off-main handler）、ADR-0066（operation handle、執行、取消、關閉與跨線程互動 channel）。

開 entry 後，Run、WB 與 Inspect 編輯都可使用 GLOBAL 文件組，不要求 point。未開 entry 的持久編輯仍拒絕。WB 的 Preview／Apply 使用命令當下作用中的文件組，歷史參數來源不授予寫入目的地。選了 point 時，Global 編輯只更新 global cache 與文件，不修改作用中 point 或既有 capture。

## 獨立 predictor

`zcu.predictor` v2 的 `params` 只含能量／asymmetry，`flux` 保存 offset、各儀器 signed period 與 unit。Service 與 predictor RPC 以明確 frame 和每台 device_values 換成 reduced flux，再交 simulate 查詢，不從 component、alias、dialog 或 cache 補值。缺任何 frame 儀器都報錯指名。檔案的 flux 是該批數據的 alignment，不代表目前 component 校準。

`PredictFreqRequest` 與 `CalibrateOffsetRequest` 帶 frame 與完整 device_values。`PredictCurveRequest`／`PredictMatrixCurveRequest` 另指定 axis_device、native values 與其他固定 device_values，掃描軸不需要當下值。Service 的 `calibrate_offset` 只回 additive Φ0 correction、actual MHz 與 clamped；caller 把 correction 加到目前 offset。Flux 數學由 `analysis.flux` 擁有，GUI→analysis 依賴沿用 C8／C9。

Qt-free 的 `PredictorTrial` 保存 model、能量草稿、可選 flux frame、offset、各儀器值與橫軸儀器。它集中組裝請求，提供 predict、table 列值、曲線座標、欄位錯誤、校準 readiness 與 calibration。校準頻率解析回傳具名結果，不 logging；control 的未預期例外原樣傳出，由 dialog 記錄。Trial 不持有 widget。

`PredictorParameterEditor` 與 `PredictorFluxEditor` 必須接收同一份 trial，只呈現與提交草稿。`PredictorCurveTabs` 持有曲線與跨圖互動。Dialog 保留版面、tracked table、live mode、timer、status、檔案對話框、marker 與生命週期，不把整個 dialog 交給 child。它只在載入 frame 時讀取 device cache，沒有 device 訂閱；live 值由宿主供應。Programmatic 預填同步完成整批編輯，再由 dialog 停止參數 timer、立即刷新、同步 calibration 並保存一次。User edit 則先清舊結果、同步狀態及保存，再啟動 150ms debounce。校準先呈現新 offset，再發布成功 status。使用者 2026-10-29 裁決與原先的 widget 分工見 ADR-0067。

`simulate.fluxonium.predict.FluxoniumParams` 與 `simulate.transmon.TransmonParams` 保存可未知的具名物理輸入，missing() 指出缺項。
齊全且有效才建立中性 query model。Service 不持有 installed model，不讀 dialog。
PredictorService 透過 ContextControlPort 取得 ResultEntry 擁有的 predictors_path。list_files 列出當前 entry 的 predictors/*.json 檔名，load_file 只接受含 .json 的單一檔名，拒絕絕對路徑與路徑片段。resources.predictor_file 擁有 JSON 格式與驗證。未開 entry 時清單為空，load_file 拒絕；開 entry 後不必選工作點就能載入。格式與檔案錯誤向 caller 傳遞，不以預設參數代替。
Dialog 選檔後按 Load 才預填本地 energy/frame trial。每台儀器的值由 device cache 帶入，缺值留白，操作者可改。預設橫軸為檔案第一台儀器，不讀 component。Refresh files 保留選取但不載入；沒有檔案時提示開 entry 或新增檔案。重開視窗不覆寫手動值。能量旁標 GHz，d 無因次；儀器值各用檔內單位，offset 用 Φ0。校準式預設空白。能量留空代表 None，非法文字顯示具名錯誤。查詢與 Calibrate 不寫元件、來源檔案或版本，只有 Save as 明確寫出指定 v2 檔。
模型選單有 Fluxonium 與 SQUID transmon，各自顯示自己的能量欄位，flux 欄位共用。載入檔案會依其 model 選模型。Fluxonium 顯示頻率與 |n|、|phi| 曲線。Transmon 沒有矩陣元素能力，只顯示頻率曲線。
Measure registry 啟用獨立 predictor.json user cache。`gui/session/predictor_cache.py` 擁有 PredictorSnapshot v2 與 codec，格式不變。Trial 的 snapshot／restore 保存及替換 model、nullable 能量、可選 flux frame、已知 native 值與所選軸；PredictorFile 匯出只含能量與 frame，來源未知。Dialog 只協調控件呈現、SingleFileCaretaker 與另存 I/O。Caretaker 在可寫且草稿可解析時保存。唯讀時關窗不寫 cache，非法草稿不覆寫上次 cache。Standalone caller 用 enable_parameter_cache(cache_dir=...) 啟用隔離 cache，立即還原。舊版或無效 cache 回空 trial 並顯示錯誤，不遷移、不讀寫 component DocumentStore。
