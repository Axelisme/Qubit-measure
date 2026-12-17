**讀者：** framework-dev。組裝量測 session，查工作文件、固定 capture、硬體及 operation 的接縫。

# `zcu_tools.gui.session`

## 快速開始

宿主開 entry 後，從 [`ContextControlPort`](context_control.py) 呼叫 `read_context()` 取得 global capture。若要作用中的 point，傳目前的 label。兩種查詢都不讀硬體、不重讀檔、不改焦點。要組裝新的宿主，從[關鍵設計](#關鍵設計)選 ports，再按[結構](#結構)找實作。

## Learn

### Context、session environment 與 Run snapshot

[`ContextService`](services/context.py) 安裝 entry、切焦點並發布 context facts；[`SessionEnv`](types.py) 表示目前能讀到什麼。不要從 preferences 或硬體推斷工作焦點。

| Readiness | 作用中的文件及操作 |
| --- | --- |
| `EMPTY` | 沒 entry、binding 或參數。`clear_context()` 回到此狀態，不刪資料。 |
| `GLOBAL` | Open／New 或 `use_point(None)` 選 entry 層文件，`active_label=None`。這組文件供 Run、寫回或 Inspect，不必先選 point；操作放行另見 [Measure〈Tab admission〉](../app/measure/README.md#tab-admission)。 |
| `POINT` | `use_point(label)` 或 `new_point` 後選定 point 的整組文件。Global 仍獨立安裝供檢視。 |

[ADR-0081〈同一種資料不因 global 或 point 分兩套〉](../../../../docs/adr/0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)說明整組切換和不逐名回退。先備妥文件和 asset capability 才更換 binding、版本與 facts。安裝失敗保留原 binding；若 point 已建立，報 `PointBindingError`，不刪新 point。Global／point 環境的 `parameters` 是未綁 alias 的 capture，不是現行裝置觀察或可寫文件 handle。

[`ProjectSettingsService`](services/project_settings.py) 用明示 Result／Database roots 開或建 entry，再交 ContextService。Open 不建 entry；New 若成功建立但安裝失敗，可用 Open 恢復。Entry 以 Result root 下的目錄名識別；`EntryInfo` 另帶 Result／Database 的絕對路徑。成功不自選 point 或操作硬體。Point discovery 檢查 `parameters.yaml` 的可讀性、文件形狀與 schema header，不讀 library 或 aliases，也不預驗所有欄位。清單保留不可用列及原因，不以清單狀態額外攔 Load 或 Save。檔案版面見 [ResultEntry](../../resources/entry/README.md)。

### Alias 的工作焦點

[ADR-0081〈Global 與 point alias 表〉](../../../../docs/adr/0081-point-data-disk-sync.md#global-與-point-alias-表)定義 alias 的用途及壞表隔離。[Entry alias 表](../../resources/entry/README.md#global-與-point-alias-表)定義有序 mapping 的語法。[`build_alias_table`](aliases.py) 驗有序表的語法。只有 `AliasSyntaxError` 轉為 `InvalidInputError(alias_invalid)`，不改寫 I/O 或查值錯誤。`AliasSnapshot` 固定同次讀取的表（或錯誤）與 hash，修復後舊 capture 仍保留原錯。

### 檔案重讀與 revision

[ADR-0081〈外部改檔由 watcher 重載〉](../../../../docs/adr/0081-point-data-disk-sync.md#外部改檔由-watcher-重載)定義候選驗證、安裝與 Inspect 衝突處理。區分四項資料：[`FileRevision`](context_types.py) 記文件種類、絕對路徑及原始 bytes 的 SHA-256，缺 library 或 aliases 時雜湊欄為 `None`；`ContextSourceBinding` 識別已安裝的來源組；資源版本追蹤作用中狀態；MD／ML facts 分別通知參數與 module library 已發布的內容。重讀單檔不換 binding ID。此版本表的責任見 [ADR-0088〈資源版本表〉](../../../../docs/adr/0088-gui-state-owner-and-versions.md#資源版本表)。

`get_file_revisions()` 只讀已安裝的 parameters、library、aliases 的絕對路徑與 revision；EMPTY 回空，壞 aliases 仍有已觀察的 hash。`get_installed_file_revisions()` 先列作用中組，POINT 才再列 global。 [`FileWatcher`](adapters/file_watcher.py) 以 100 ms 去抖，`flush()` 同步排空，`close()` 退訂。 [`FileSync`](services/file_sync.py) 分開比 installed base 與磁碟上的 revision。`FILE_CHANGED` 的狀態有 `error`、`pending` 和 `reloaded`。前兩種只通知觀察，不換舊資源；`reloaded` 表示磁碟已與安裝版本一致，不代表一定跑了新安裝。非作用中 global 的重讀不推進作用中版本。

### 固定 capture

[`DocumentSetCapture`](parameters.py) 固定文件、來源錯誤及資產目錄，不凍結[波形樣本 bytes](../../resources/waveform_assets.md#資產與-recipe-約束)。它可讀裸 `$alias` 的名稱或有序名單；`$alias.path` 只接受單一名稱。不改用同名元件或 live 值。查 `component(path)` 載入並驗整個元件；普通 leaf 查詢只驗該欄。詳細驗證界線見 [Entry 的元件與定義](../../resources/entry/README.md#元件與定義)和 `DocumentSetCapture` docstring。Point、general 或 alias 讀取不因未用的 library 故障失敗。

`has_library_key(path)` 從固定 library root 或 slot 查有無 key，不讀資產。缺 key、unset／dangling slot 或未綁 alias 回 False；其他來源錯照傳。`ModuleSlotError` 把 unset／dangling 與 provider failure 分開，Expression 不攔普通 `AttributeError`。Measure 的 [source binding](../app/measure/services/app_services.py) 允許 EMPTY 且覆寫省略或為空時回 `None`，非空覆寫仍走 `read_context()`。何時更新見 [Measure〈Sources and workflow〉](../app/measure/README.md#sources-and-workflow)。

### Run capture

[ADR-0063〈設定快照與 acquired 事實〉](../../../../docs/adr/0063-persistence-ownership.md#設定快照與-acquired-事實)區分本次 Run 的證據與活的 session。 [`capture_parameters`／`restore_parameters`](parameter_capture.py) 將 point、library 和 alias 轉交 `ParameterSnapshot`；Load 的還原不授予持久寫入能力。舊快照的 `names` 不參與解析。缺快照可用 `DocumentSetCapture.empty()`，沒有 target、storage 或 general。GUI Run 或 workflow 的 `RunSnapshot.roles` 都由本次 capture 的 `alias_names()` 投影，不用 live alias 重展。這是保存當次來源，不只為實驗公式查值；若固定的 alias 表壞掉，有 storage 的 Measure Run 在 [capture_run_inputs](../app/measure/services/guard.py) 準備 `roles` 時便拒絕，即使 cfg 不讀 alias。

`DeviceState.info` 是已發布快取，不是 Run 的硬體觀察。Run 前讀取和終局後更新快取的分界見 [ADR-0076〈活動資訊與數值讀回〉](../../../../docs/adr/0076-device-activity-and-readback.md#活動資訊與數值讀回)；參數與實際採集證據的保存分工見 [Run 證據](../app/measure/services/README.md#run-證據)。單次 Run 與 [workflow](../../../../docs/adr/0062-experiment-workflow.md#裝置讀回) 的終局都用 `DeviceService.refresh_connected_device_info`，與 Device 視窗及裝置查詢共用同一份快取。

### 寫入與發布

ContextService 驗明示的同 entry target；EMPTY 拒絕持久寫入。`set_parameter` 驗 schema 與 metadata 的 YAML 表示，不解讀其他來源；`set_module`／`set_waveform` 驗 Spec，不查 ledger。作用中 target 寫好才裝投影、推進版本並發 MD／ML fact，不換焦點或 binding ID。非作用中 target 可獨立寫，不換作用中投影或舊 capture。[ADR-0081〈磁碟是真相，記憶體是帶 revision 的快取〉](../../../../docs/adr/0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)定義先寫入再發布的邊界。

`ContextService.apply_writeback` 綁 [`ContextWritebackTarget`](services/context_writeback.py) 後委派 [Entry 的共用 executor](../../resources/entry/README.md#apply_writeback)。每份已提交文件只發布一次，不事後重讀。Asset 完成或留下已確認前綴時，entry 的 `arb_waveforms` 版本加一次。項目失敗拋 `WritebackApplyError`，帶 committed indices 和原 cause；上層依 indices 標確認項目，再拆封 cause 以維持分類。[ADR-0008〈Writeback proposal 與提交〉](../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)定義來源、目的地及接受的上層分工。

[`ArbWaveformService`](services/arb_waveform.py) 寫已開 entry 的 Database `arb_waveforms`，成功才推進共用版本。未開 entry 時 list 回空，其餘操作報 `no_project`。 `overwrite=False` 遇到占用的 key 報 `data_key_exists`，版本不變。

### Inspect 的編輯與範本

三頁的提交、關窗和 revision 衝突見 [Session UI〈Inspect〉](ui/README.md#inspect)。

[`open_library_entry`／`new_library_entry`](library_entry.py) 固定 FormEnv、宿主給的 arb keys 及開啟或範本預填的 key，不接受任意 arb key 文字。子項 library key 保留，Expression 在 result 時求值。既有條目不能換 concrete family；另建條目。`put`／`replace` 生成 `LibraryChange`，`ContextService.apply_library_change` 寫原 target。範本的輸入型別與求值見 [Form adapter 的範本與 Slot](../form_adapter/README.md#範本與-slot)。

### 關鍵設計

用 [`build_session_services`](services/build.py) 組裝 session。Host 先建立 app 的 gate、background、runner、handles，裝入 `OperationInfrastructure`；另提供 progress。Bundle 保留注入的 runner、progress 原物件，DeviceService 也用同組 ports。依 `project_root` 綁 Result／Database roots 和 entry 資產。Host 不從 runner 反查依賴，也不另建第二套 runner。

[ADR-0067〈Session、狀態與協作〉](../../../../docs/adr/0067-gui-application.md#session狀態與協作)及 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)界定依賴方向。`.importlinter` 的 `session-no-app`（C2）阻止 session 匯入 app。Qt 投遞和視窗分別由 adapters 與 `ui` 提供。`SessionState` 持 live env、devices、preferences 與 `VersionTable`，依 [ADR-0088〈OwnerScheduler port〉](../../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)提交。[`SessionEvent`](events.py) 的字串是 wire name vocabulary。移動 typed payload 不改既有 wire 名稱，但名稱本身不保證會遠傳；投遞邊界見 [ADR-0068〈事件與錯誤〉](../../../../docs/adr/0068-remote-transport.md#事件與錯誤)。

#### Operation 的 lease 與取消

[`RunBlocksHardwareGate`](hardware_gate.py) 的 app run kinds 互斥，且擋 SoC 與 device 操作。SoC 互斥但不擋 device；device 按 resource ID 互斥，請求未帶 ID 時任何 device lease 都會擋下。Gate snapshot 只列有效 leases 和 `active_for_seconds`，不按經過時間放行，也不是 handle 清單。登記或釋放發布 `GateChangedPayload`。跨 owner 規則見 [ADR-0066〈Hardware gate presence〉](../../../../docs/adr/0066-operation-lifecycle.md#hardware-gate-presence)。

[`OperationRunner`](operation_runner.py) 依 `OperationSpec` 先做 admission，再建 handle、登記所需 lease、建 progress、submit。跨 callback 用 `open_lease`，同步 body 用 `inline`；執行 callback 時才進 captured origin。Terminal policy 拋出則記錄並 settle failed。Cleanup 按 progress、handle、exclusion 順序嘗試，任一步失敗仍做後續；二次 settle 記錯並跳過。

[`OperationHandles`](operation_handles.py) 的 `active_operations()` 和 `live_count()` 讀同一 live registry；`event_origin` 可從 live 或保留的 done record 投影 operation ID。`OperationChannel` 在呼叫 cancel hook 前先排 Stop，與 Settled 共用一個 FIFO。Cancel hook 拋錯只記 log；單一 consumer 按到達順序以換行合併理由，只有 cancelled 終局帶 `AwaitResult.feedback`。同一 channel 由一個 consumer 等待，不保證多個 awaiter 取得相同 feedback，也不消除 cancel hook 的競爭或規定 MCP 回覆形狀；[ADR-0066〈取消與互動〉](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)區分等待與操作終局。

[`ProgressService`](services/progress.py) 提供 operation 範圍的 progress factory 與訂閱。Worker 以 [`pbar_host.ProgressBar`](pbar_host.py) 更新，owner 由同模組的 `ProgressBarModel` 保管狀態。個別 listener 失敗則退訂，不影響其他 listener 或 cleanup。[`QtProgressTransport`](adapters/qt_progress_transport.py) 將 worker 進度交到 GUI thread，Figure 另由 [Plots](../../plotting/README.md#操作與呈現)持有。

#### Analysis-only operations

不取硬體 lease 時，用 `OperationSpec(exclusion=None, ...)`。缺所需 gate 或 progress facet，`begin` 在建 handle 前拒絕。`on_opened` 在登記 lease、發 progress 和 submit 前交 token。帶 exclusion 的 hook 只改 owner state，不回呼 UI；無 exclusion 的分析 owner 可發活動。啟動失敗會清理並重拋；若已交 token，domain 可用該 token 報失敗。

#### Same-operation continuation

Producer 交付後可用 `continue_operation` 繼續原 operation。重用 token、origin 和 settle closure，不新增 handle、lease 或 progress。Owner 保證 producer 互斥及 closure 歸屬。同步 submit 失敗仍由原 owner 重試或終結。 [Qt 與 headless 投遞](../README.md#owner-loop-execution-sessionadapters)說明 adapter 如何交回終局。

#### Shutdown

[`ShutdownCoordinator`](services/shutdown.py) 只輪詢開始關閉時的 handles，回 `WAITING`、`SETTLED` 或 `TIMED_OUT`。 [`QtShutdownDriver`](adapters/qt_shutdown_driver.py) 在 settled、逾時或輪詢拋錯時走 close callback。[ADR-0066〈Shutdown 與 device 資源〉](../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)說明宿主還須確認哪些工作，以及何時才可關硬體。

### 程序偏好與保存

[`SingleFileCaretaker`](persistence.py) 接收 app 的 codec，不決定 schema 或保存時機。預設目錄為 `user_cache_root()/gui`，顯式 `cache_dir` 不讀環境覆寫。[User cache root](../../utils/README.md#user-cache-root)列與 discovery 共用的環境設定。JSON、UTF-8、codec 格式或 I/O 讀取失敗時回 fresh defaults 與 `RestoreOutcome.load_error`；不覆寫或備份舊檔，不把 I/O 誤報成解碼錯。其他 provider／restore 故障照傳。

Session preferences 只供本程序預填。啟動腳本、資源移交與 Measure 持久偏好見 [ADR-0064〈保存與關閉〉](../../../../docs/adr/0064-process-startup.md#保存與關閉)和 [Measure〈Composition root〉](../app/measure/README.md#composition-root)。

## Reference

### DocumentSet

[`DocumentSet`](parameters.py) 持三個已安裝的文件 handles 和 alias 觀察。Global 狀態的 global 和 active 是同一組；point 狀態才另有 active 組。`content()`、`library_content()`、`revisions()` 不開檔或 refresh。

### DocumentSetCapture

`from_set(documents, target=..., storage=...)` 固定參數與 library；storage 由 caller 顯式傳入。`bind_aliases(aliases, alias_error=...)` 再固定 alias。`alias_names()` 保留已綁列與名單順序，略過未綁列及以未綁結尾的單名連結；壞連結或來源故障照傳。

#### DocumentSetCapture.resolved_aliases

`resolved_aliases()` 回有序 `ResolvedAliasRow(alias, value, resolved, error)`，`value` 保留 softlink。單列 `RoleResolutionError` 可投影到該列，整份來源或讀取失敗則拋出，不向 live 補值。

### DocumentSetRef

[`DocumentSetRef`](parameters.py) 指 Result root 下的 entry 資料夾及可選 point label。`point=None` 指 global；不含 handle、UUID 或 session generation。

### ContextService.read_context

預設讀 global，僅明示目前 focus label 才讀 point。EMPTY 報 `FailedPreconditionError(no_context)`，不同 point 拒絕。回傳已安裝的 capture，可用 `aliases=` 單次覆寫具名列，不改已安裝的 authored links、版本或焦點。

### ContextService.read_target

按 `DocumentSetRef` 從磁碟開參數／library，不讀 aliases、不用已安裝組。回傳未綁 alias 的 capture，不發布事件。

### ContextService.apply_aliases

`apply_aliases(aliases, *, point=None)` 寫 global；只有作用中 label 可寫 point。沒有 entry 報 `no_context`，未 focus 的 label 在驗表或讀寫前報 `point_not_focused`。先驗整表再原子保存，失敗保留舊表、版本和檔。作用中表內容或順序變更、或修復舊錯時，在安裝後加 context 版本並發 `AliasesChangedPayload`；內容與順序都沒變且舊表有效，只安裝本次 revision。非作用中 global 則發 `EntryDocumentsChangedPayload`，不改作用中版本。

### 值來源與 Expression

[`ValueLookup`](value_lookup.py) 是 `SessionEnv.values` 的唯讀 facade。[ADR-0037〈Resolve-once 輸入〉](../../../../docs/adr/0037-measure-gui-value-lookup-resolve-once.md#resolve-once-輸入)區分即時 lookup 與 capture。 [`ValueSourceBinder`](services/value_sources.py) 依 context／device facts 維護 `context.active_label`、`project.result_dir`、`project.database_path` 和 `device.<name>.*`，只讀已發布快取。Lookup 區分未知 key、不可用、provider 故障及型別錯誤。`ValueRegistry` 拒絕重複 key。

[`evaluate_scalar_expr`／`evaluate_numeric_expr`](expression.py) 讀[固定 capture](#固定-capture)。前者可回 int、float、complex，裸 `$alias` 可回單一名稱；後者只收 real。`**` 是冪次，`^` 是 XOR；函式與常數見模組宣告。下標可用整數讀 list（含負數，拒 bool／float），用字串讀 mapping，例如 `$qubit.flux.period[$qubit.flux_dev]`。容器只當中間值，不允許任意呼叫、attribute access 或 slice。Alias 名要緊接 `$`，來源路徑依 [Entry AliasReference](../../resources/entry/README.md#aliasreference)。語法、鍵或越界錯用 `ExpressionError`；來源故障照傳。`EvalRef` 是 apply-time marker，不保存。

### SoC 配對與釋放

[`SoCConnectionService`](services/connection.py) 在 owner 取 `soc` lease，再用 `install_soc(soc, soccfg, release=None)` 或 `uninstall_soc()` 發布 pair。換不同 SoC 或卸載時，先發布新 pair，再執行舊 release 一次。重裝同一實例且不提供 release 則沿用舊 callback；提供新的則取代，不執行舊的。自建連線使用 `release_soc_proxy`。Release 失敗記 log，不阻擋替換。Connect 在背景執行，不設取消點，終局發 `ConnectionFinishedPayload`。資源交接見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](../../../../docs/adr/0064-process-startup.md#啟動腳本交付的資源歸-gui)。

### Device 的註冊、讀值與關閉

[`DeviceService`](services/device.py) 透過 ports 使用 gate、background 和 progress。 [`DeviceSnapshot.info`](device_models.py) 是 cache 引用，不是深複製或新硬體讀值。Connect／disconnect 發 `DeviceOperationFinishedPayload`，setup 發 `DeviceSetupFinishedPayload`。`register_device(name, driver)` 先讀 info，再接管及發布；Run、同名 mutation 或 live 同名拒絕，不代 caller 關候選。Idle `MEMORY_ONLY` 可替換並保 remember。失敗的首次連線保留 `MEMORY_ONLY`、address 和 error，可改 address 再加。已記住的列不自動連線。

新增儀器的 adapter 與 panel 在 `gui.session.devices` 同模組登錄，未知 type 不造 factory。 `user_connectable=False` 讓 Add 選單不列該 type，service 也拒絕手動新增該 type；已登錄列仍可按原 address Reconnect。FakeDevice 的 address identity 見 [ADR-0076](../../../../docs/adr/0076-device-activity-and-readback.md#fakedevice-的-address-身分)。`get_device_unit` 取 info 的 `value_unit`，不從 type 猜；strict binding 缺 info 報 `DeviceRegistrationError`。

`poll_device_info(name)` 在背景盡力讀取。未連線、連線中、斷線中或未知 mutation 不讀；setup/ramp 可讀。回 owner 時若已不可讀或 driver 已換實例，丟掉結果；不替同一實例的並行讀取排序。接受讀值就清該列 error，即使 info 等值。整份 info 值有變才推進 device 版本並發 `DEVICE_CHANGED`，單次讀失敗保留快取。集合版本 `devices:__set__` 只隨成員增減，移除單一 device 不清同名前綴的其他版本。

`read_connected_devices()` 在 owner 執行緒同步讀每台已連線儀器一次，用讀值更新裝置快取。沒有已連線儀器時直接返回，連硬體占用也不檢查。有 Run、workflow 或裝置操作時，拋 `OperationConflictError`（`device_busy`），指明占用的操作種類與 owner，不讀取操作中途的值。任何一台讀不到就停止，即使表單用不到它。`FailedPreconditionError`（`device_read_failed`）指出儀器及原因，並保留原例外。較早成功的觀察不回滾，變更的值仍會推進版本並通知。儀器不回應時，視窗會卡到 driver 的 I/O 逾時，設定見 [`BaseDevice`](../../device/base.py)。表單何時呼叫此方法見 [ADR-0065〈固定來源與 Form library key〉](../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)。

`close_all_devices()` 逐台交 registry `close_device`。成功轉 `MEMORY_ONLY`，失敗保 `CONNECTED` 和 error，嘗試完再拋 `ExceptionGroup`。普通 disconnect 也走同一 registry 路徑。斷開不保證儀器狀態不變，也不保證 RF off、歸零、reset 或重試安全。宿主關閉與 callback 順序由 [ADR-0064〈保存與關閉〉](../../../../docs/adr/0064-process-startup.md#保存與關閉)定義。

#### Disconnected device rename

`rename_device` 在 owner 更改 idle `MEMORY_ONLY` row，State 與 registry 都要查撞名，不更動 registry 鍵。一次提交兩個 State 鍵後才發集合變更。條件、名稱格式和不改寫的資料見 [ADR-0076〈未連線 device 改名〉](../../../../docs/adr/0076-device-activity-and-readback.md#未連線-device-改名)。

#### Operation markers

[`DeviceDialog`〈裝置活動標記〉](ui/README.md#裝置活動標記)說明藍點與讀值更新。

### Entry、SoC 與 device dialog

[Session UI〈Dialog owners〉](ui/README.md#dialog-owners)列出各 dialog 的可用操作、唯讀及查詢邊界。

### 結構

| 接縫 | 接入點 |
| --- | --- |
| Context、Predictor | `SessionServices.context_control` 與 `predictor_control` 直接提供 service 本身；組裝以 `ContextControlPort`／`PredictorControlPort` 型別檢查結構相容，不靠純轉發 wrapper。 |
| Entry、SoC、Device | `EntryControlFacet`、[`SocControlFacet`](soc_control.py)、`DeviceControlFacet` 各提供窄 port；SoC 有一個可替換的連線終局訂閱。Cached numeric 查詢不碰硬體。 |
| Progress、Arb | [`ProgressControlFacet`](progress_control.py) 供 owner-keyed 查詢及訂閱；按 operation ID 查詢屬宿主。`ArbWaveformPort` 供資產和 preview。 |
| 注入的機制 | [`ports`](ports.py) 定義 owner scheduler、互斥、background、driver registry、context 和 progress。Qt／headless 選擇見 [owner-loop execution](../README.md#owner-loop-execution-sessionadapters)。 |
| Library entry | [`ModuleEntryForm`](library_entry.py) 保留開啟時的 metadata，包含仍為原 family 的 inline 子 module。`metadata()` 回副本；`replace_metadata` 或 `set_metadata_key` 更新原稿；提交仍經完整 Spec 的 `LibraryChange`。摘要及彈窗見 [ModuleMetadataBlock](../widgets/README.md#module-metadata-block)。 |

### 獨立 predictor

[ADR-0067〈獨立 predictor〉](../../../../docs/adr/0067-gui-application.md#獨立-predictor)界定物理模型、檔案和 UI 草稿的分工。[`PredictorService`](services/predictor.py) 收明示 frame 及裝置值，不從 component、alias、dialog 或 cache 補。Curve request 給 axis、native 格點與其他固定值，不需掃描軸的當下值；calibrate 回應加到原 offset 的 Φ0 correction、actual MHz 和 clamped，不寫元件。Entry 的 `predictors/*.json` 由 service 列出。它們以 [`PredictorFile`](../../resources/predictor_file.py) 保存一批資料的 alignment，不代表現行元件校準；`load_file` 只收含 `.json` 的單一檔名。未開 entry 時 list 回空、load 拒絕；不要求 point，格式或 I/O 錯照傳。

[`PredictorTrial`](predictor_trial.py) 是 Qt-free 草稿，集中請求、欄位錯誤、曲線座標、校準 readiness 與 snapshot。 [`predictor_cache`](predictor_cache.py) 持有本機 `PredictorSnapshot` v2 codec，不遷移或改 component `DocumentStore`。Dialog 如何預填、保草稿及另存，見 [Session UI〈Predictor 與生命週期〉](ui/README.md#predictor-與生命週期)。
