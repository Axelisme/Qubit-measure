# `zcu_tools.gui.session`

**讀者：** framework-dev。組裝 GUI session，區分工作焦點、固定 capture、operation 與持久資源。

## 快速開始

在已有 session 的 host 中，從 [ContextControlPort](#結構) 讀目前 [global 文件組](#contextsession-environment-與-run-snapshot)。先開 entry。這個讀法不啟動硬體、不重讀檔，也不變更選取。

```python
from zcu_tools.gui.session.context_control import ContextControlPort


def read_global(context: ContextControlPort):
    return context.read_context()
```

組裝新宿主時，先讀[關鍵設計](#關鍵設計)。[Headless composition](../../../../tests/gui/session/test_headless_composition.py) 用正式 build 接上可手動推進的 owner loop；Qt 宿主改用 [Qt adapters](#結構)。

## Learn

### Context、session environment 與 Run snapshot

要明確知道 Run 或 Inspect 正在用哪三份文件，先看 `zcu_tools.gui.session.types.SessionEnv` 的 readiness，不要從 preferences 或硬體狀態推測。`zcu_tools.gui.session.services.context.ContextService` 擁有 `ResultEntry` 的安裝、選取、工作焦點和來源 facts。`zcu_tools.resources.entry.ResultEntry` 管理 [entry 資源與檔案版面](../../resources/entry/README.md)。`zcu_tools.resources.context.library.ModuleLibrary` 管理 library。關閉 context 不刪資料。

| Readiness | 作用中的文件組 | 如何進入 |
| --- | --- | --- |
| `EMPTY` | `parameters=None`，無 entry metadata、來源 binding 或 point 清單。 | 尚未開 entry，或呼叫 `clear_context()` 關閉 entry。 |
| `GLOBAL` | Entry 層 parameters、library、aliases 和 storage；`active_label=None`。 | Open 或 New，不自選 point；或 `use_point()`／`use_point(None)` 重讀並切回 global。 |
| `POINT` | 選定 point 的整組文件與 storage，沒有逐名稱 fallback。 | `use_point(label)` 或 `new_point`。 |

作用中組和 entry 組由 [DocumentSet](#documentset) 持有。`ContextService` 在切換前先準備全部資源及 asset capability，然後替換 binding、版本與 fact。準備失敗不動舊 binding。Point 已建但安裝失敗時報 `PointBindingError` 並保留有效 point。GLOBAL／POINT 的 `SessionEnv` 都給尚未綁 alias 表的 [DocumentSetCapture](#documentsetcapture)，`has_context()` 與 `is_active()` 均為 True。它沒有 md/ml 欄位。SoC、device、cached values 和獨立 predictor 各自判斷可用性。

GUI Entry 和 remote entry.new/open 共用 `zcu_tools.gui.session.services.project_settings.ProjectSettingsService`。它以明確 Result/Database roots 開啟或建立資源，再交 `ContextService` 安裝。`EntryInfo` 提供目錄名稱與 Result/Database 絕對路徑，不帶 UUID。Open 只開既有 entry，New 才建立。失敗保留舊 binding；已建 entry 在安裝失敗後保留，用 Open 恢復，不重試 New。成功發布 metadata，不選 point 或操作硬體。Point 只屬於已開 entry，不從 chip、qubit、resonator 名推導。`ContextControlPort.get_fast_drag_designs_path()` 讀已開 entry 的目錄，不建檔、不需 point。

Point 清單只投影 `general.description`。可用性看 `parameters.yaml` 能否讀取，以及 mapping、header 和目前 schema 是否合格，不讀 library 或 aliases。局部元件或 leaf 壞值只在使用或寫入時報錯。清單保留失敗列、路徑與錯誤；Entry dialog 停用該列及 clone 選擇並顯示 tooltip，remote `point.list` 投影 `available`／`error`。它不是 use_point、Load、Save 或其他讀取的額外前置條件。

### Alias 的工作焦點

元件與 device 使用同一張[有序 alias 表](../../resources/entry/README.md#global-與-point-alias-表)。`ContextService` 開 entry 時裝 global 表，選取或建立 point 時裝該 point 的表，clear 時清空。不從 global 回退、不自填缺檔、空表或空列。GUI 解析 alias 時不預查 kind 或裝置可用性。`zcu_tools.resources.entry.aliases.AliasValue` 是 alias mapping、YAML、事件、remote 和 Run metadata 共用的值型別。

`zcu_tools.resources.entry.alias_table.AliasTable` 擁有[整表語法與查值](../../resources/entry/README.md#aliastable)。GUI 草稿先拒絕重複名稱，再透過 `zcu_tools.gui.session.aliases.build_alias_table` 驗證有序 mapping 的語法。GUI 只將 `AliasSyntaxError` 轉為 `zcu_tools.gui.expected_error.InvalidInputError`，`reason_code="alias_invalid"`。格式、I/O 和查值錯不混入這項轉譯。Measure GUI 和 MCP 沿用相同分類。

Open 或切換時，`zcu_tools.gui.session.aliases.AliasSnapshot.from_read` 以同次觀察的作者資料建立 `AliasTable`，沿用該次 revision，不重讀檔案。讀到無效內容時，snapshot 保存同次觀察的錯誤及 bytes hash，不阻擋 point 選取或裸參數／library 讀寫。格式錯保留原錯；語法錯保留已轉譯錯誤及原 `AliasSyntaxError` cause。只有 alias 讀取或投影才報該錯。無效表不是有效空表。Reload 或 Apply 成功可安裝修復的表，舊 capture 仍保留原錯。

### 檔案重讀與 revision

要修復外部編輯的 aliases，`ContextService` 用 `ResultEntry.aliases` 開候選，不 refresh 已安裝的 `AliasFile`。Open 和 scope 切換也用 opener。`ContextService.reload_file(path, expected_revision)` 要求候選的讀取結果無錯。成功才一起換 handle、已驗證表與 revision。失敗丟棄候選，原 binding、表與 revision 不變。參數和 library 的重讀則用各自 strict refresh。Reload 不寫檔、不修復、不備份，見 ADR-0081。

`ContextService.get_file_revisions()` 只讀已安裝快取，按 parameters、library、aliases 順序回絕對路徑和原始 bytes 的 SHA-256。EMPTY 回空 tuple，GLOBAL／POINT 都有三筆。缺 library 或 aliases 是 revision=None，讀不建檔；library 首次非空 edit 才建。壞 aliases 仍有觀察到的 hash。`entry.info` 與 MCP `status` 以 `files` 投影這份快取。`get_installed_file_revisions()` 先列作用中組，POINT 再列 global 組。

`zcu_tools.gui.session.adapters.file_watcher.FileWatcher` 用同一 watcher 監看已裝目錄，100 ms 去抖後請 `ContextService` 批次比對 hash。宿主在實際重讀時提供 admission。`flush()` 同步排空去抖；`close()` 解除 timer、目錄監看和 binding 訂閱。`zcu_tools.gui.session.services.file_sync.FileSync` 集中 installed base、disk hash、draft revision 的比對與觀察狀態。Reload 比 installed base，`ContextService.check_file_revision` 比目前 disk。切換 point 清掉舊觀察。安裝後才發 `FILE_CHANGED`，作用中內容另有內容 fact。非法候選只發布 error，未獲 holder admission 只發布 pending，兩者都不換資源或既有 capture。非作用中 global reload 只發 file status，不推進作用中版本。

[read_context](#contextserviceread_context) 與 `ContextService.get_aliases` 只讀已安裝文件，不讀候選或繞過 pending。Alias 保存用已安裝 handle，保留缺檔先被外部建立時的 revision 衝突。Inspect 乾淨頁面讀新快取；dirty draft 保留輸入及原 revision，提交仍須通過衝突檢查。

### 固定 capture

要讓查值不受後續選取或編輯影響，用 [DocumentSetCapture](#documentsetcapture)。裸 `$alias` 在 capture 查得單名或有序名稱清單；`$alias.path` 和 `resolve_path` 只接受單名。裸具體路徑走獨立 namespace。名稱不參加數值算術或插值。未綁列可留在 capture，實際使用才指名報錯，不能以同名元件補值。讀取不 refresh、不讀 YAML，不跟隨後續全域修改。GUI adapter、Tab、Run、Load 和 template create 使用 alias-aware capture，不宣告角色。Tab 在 Open／Refresh／Reset 固定當下作用中組。App 的 EMPTY 在無 override 時可回 None，保留 context-free 或 deferred 路徑；非空 override 仍報 `no_context`。省略、None 和 `{}` 等價。Notebook 直接使用具體元件名讀取參數。

`DocumentSetCapture.component(path)` 完整投影單一元件，執行 model validators 和跨欄位檢查。Mux 和 FTF 以此查接線與群員長度，不先驗其他元件。普通 leaf 讀取只跑欄位檢查，保留 defaults 和 field validators；詳見 [元件驗證邊界](../../resources/entry/README.md#元件與定義)。`snapshot_value(path)` 交所需路徑給參數 owner，不預驗其他欄。`summarized_document(describe)` 驗會輸出的欄位，不消費只描述形狀的 sequence elements；`whole_document()` 才全驗。

`bind_aliases` 保留來源故障。Point、general 與 alias 讀取不因未用的 library source fault 失敗，library lookup 實際使用時才報。

`zcu_tools.gui.session.parameters.ModuleSlotError` 繼承 `AttributeError`，區分 unset／dangling slot 與來源故障。`DocumentSetCapture.library_key` 及沿 slot 的 leaf lookup 保留路徑和原因。`has_library_key(path)` 查固定的 root 或 slot，不 materialize。缺 root、unset／dangling slot 或缺／未綁 alias 回 False；語法、其他 alias 錯與來源故障仍 raise。Form 的 `ctx.has(ref)` 共用此查詢。Expression 把明確的 slot error 轉為 `ExpressionError`，不攔一般 `AttributeError` 或其他 source fault。Tab 保留 invalid cfg 並停用 Run。

### Run capture

Run 接受後固定該次 cfg 與輸入。Live `SessionEnv`、SoC 和 driver handles 不是不可變證據。GUI Run 和 workflow 用 `DocumentSetCapture.alias_names()` 將所有已綁列的名稱寫入 `RunSnapshot.roles`。Storage 只給持久化能力，不解析 alias。Device 名稱不必在 components 或裝置 catalog。歷史 Run 不用 live 表重展 alias；欄位有效性仍由讀取 owner 判斷。舊 Run 的 Analyze／Writeback／Save 用原 capture 作來源。

`zcu_tools.gui.session.parameter_capture.capture_parameters` 把 point、library 和 alias 交給 `zcu_tools.experiment.metadata.ParameterSnapshot` 保存。Form 用的 [DocumentSetCapture](#documentsetcapture) 不依賴 experiment。`restore_parameters` 只還原檔內的 point、library 與 alias 表，不授予持久寫入能力。舊快照的 `names` 不參與解析。缺快照時可用 `DocumentSetCapture.empty()`，沒有 target、storage 或 general。未使用內容保 opaque，需要的部分才驗證。

`DeviceState.info` 和 `ValueSourceBinder` 的 device sources 是給 dialog、defaults 和 resolve-once 的已發布快取，不是硬體控制或 Run snapshot。Measure 的 Run host 在取得硬體 lease 後、`adapter.run` 前，對每台已連線裝置讀 `get_info` 一次。任何一台失敗就拒絕 Run，不用快取補值；沒有 device 則記 `{}`。`RunMetadata` 將該次觀察組為 JSON 存在 `record.metadata`；後續 sweep 或 Save 不重讀、不改寫。實驗 helpers 操作選定 driver，RunContext 不給 setters。`DeviceService` 的手動 setup 和 best-effort poll 不取代 Run snapshot。Run 終局後，host 另請 `DeviceService` 背景讀一次全部已連線裝置。State owner 更新成功的快取，失敗保原值，不改 snapshot、終局或 lease。

### 寫入與發布

在 GLOBAL 可 Run、writeback 或編輯 Inspect，不必先選 point。EMPTY 不准持久寫入。`zcu_tools.gui.session.services.context.ContextService` 驗明示的 entry／point target，拒跨 entry，讓各資源 owner 驗證值或 Spec。`set_parameter` 驗 schema 與 opaque metadata 的 YAML 表示，不讀來源或解讀 key。`set_module`／`set_waveform` 驗 library Spec，不建立來源或查 ledger。兩種 scope 都用同一套單檔交易。作用中 target 寫好才裝固定投影與版本，再發一個 MD／ML fact。焦點和 binding ID 不變。同 entry 的非作用中 target 可獨立寫，不改作用中投影；舊 capture 不受影響。

`ContextService.apply_writeback` 綁明示 target 後委派 [共用 executor](../../resources/entry/README.md#apply_writeback)。執行順序、accepted、成功前綴和錯誤見 [Records ledger](../../resources/entry/README.md#records-ledger)；沒有自動建點、回滾或重試。GUI 每份已提交文件只發布一次，不事後重讀目的地。資產組完成或遇 I/O error 而留下已確認前綴時，將 entry 的 `arb_waveforms` 版本加一次。GUI 還原錯誤時先用 committed index 標記已確認項目，再原樣拋 producer cause，維持 wire 分類。Receipt 以 index 對應供應位置，不用成功數量切供應序前綴。

Preview／Apply 用命令當下作用中文件組。歷史來源不是寫入目的地。Global target 不要求 point；detached target 不改 selection。GUI 和 MCP 透過 context owner 寫入，不私取 point handles。[Measure writeback](../app/measure/writeback/README.md) 擁有 proposal、目的地與 receipt 的 app 契約。

`zcu_tools.gui.session.arb_waveform.ArbWaveformPort.set_formula` 寫 recipe 與渲染後 I/Q 樣本；`zcu_tools.gui.session.services.arb_waveform.ArbWaveformService` 使用已開 entry 的 Database `arb_waveforms`，每次成功寫入才加共用版本。未開 entry 時 list 回空，其餘操作報 `no_project`。FAST-DRAG 傳 `overwrite=False`，key 被占用報 `data_key_exists`，版本不變。

### Inspect 的編輯與範本

工作文件的提交所有權見 [ADR-0089](../../../../docs/adr/0089-inspect-document-commit.md)。

`zcu_tools.gui.session.ui.inspect_dialog.InspectDialog` 的 Parameters、Modules、Aliases 都有 Destination。GLOBAL 只有 Global；POINT 可在 Global 和目前 point 間選。編輯 Global 不改作用中 point 或既有 capture。關閉或切換 entry／point 直接丟未提交輸入，不詢問；三頁不顯示 Saved／Unsaved，也無 revert 或 undo。唯讀仍可讀、捲動和折疊。

- `zcu_tools.gui.session.ui.component_tree.ComponentTreeWidget` 經 `ContextControlPort` 讀取與寫入，由 `ContextService` 驗證及提交，widget 不寫磁碟。樹列 Field、Value、Unit、Metadata 和未設值 `(unset)`。Metadata 用 flow YAML 和多行 tooltip 顯示原 opaque mapping。General/ext 獨立，不是元件。Parameters 沿用 `YamlValue`／`FieldSpec`，不使用生成的 Form。Value 就地編輯；父欄未設定時從最淺的未設定祖先寫入巢狀 mapping。Global 編輯不改 point 或 alias 表。唯讀停用 Add；local Add modal 不接 control authority，remote adapter 拒絕 Local 接管，finished 後的晚到 submit 不寫。
- Modules 使用固定 capture 的 FormEditor。Enter、一般 focus loss、改下拉或勾選時一次 replace 保存 Name 與有效 Spec；停用文字 idle commit。無效值或 local parse error 不寫。成功保表單和焦點，失敗 inline 顯示並留輸入。Delete 先固定 capture 再確認。`zcu_tools.gui.session.library_entry` 的 `open_library_entry`／`new_library_entry` 固定 FormEnv、host 供應的 arb keys 和已載入或範本預填的 arb key；這些欄位不接受自由輸入。子項 library key 保持 key；expression 欄位在 result 時求值。既有條目不能換 concrete Spec family，須另建條目。`put`／`replace` 交 `LibraryChange` 給 `apply_library_change`，寫到原 target。Writeback 共用建構方式。範本沿公開 `template_input` 的 specialized input model 建 State，Expr／Slot 維持 Form 生成器的解析權責。
- Aliases 用 `zcu_tools.gui.session.ui.alias_panel.AliasPanel`。Add 空列先留在畫面；名稱有效時空 Value 表示未綁。完成 cell 編輯或 Remove 後，整份有效 mapping 立即由 [apply_aliases](#contextserviceapply_aliases) 保存。重複名稱等無效輸入標紅且不寫檔。解析欄唯讀，只投影已安裝表。Value 可輸入 YAML flow list，保存後重開仍保留清單。失敗保留輸入、舊表及舊檔，revision 衝突走 FileBanner 的 Keep／Reload。

`ModuleEntryForm` 是 `LibraryEntryForm` 的 ModuleSpec 版本，保留開啟時 metadata，包括仍為原 family 的 inline 子 module。普通欄位編輯輸出的 Spec 仍帶 metadata。`metadata()` 回根 metadata 副本；`replace_metadata(mapping)` 整份替換，`set_metadata_key(key, value)` 只改一 key。新條目起始空 metadata，無效值不改草稿。`replace(source, name)` 回 `LibraryChange`，讓 `apply_library_change` 一次提交完整 Spec。

Modules 表單下有 Metadata，waveform 沒有。唯讀可複製摘要，不能開 Edit。Key／Value 彈窗用 YAML flow，由 `cfg_model` 驗值。OK 走原 library replace，保既有表單欄位和寫入位置；失敗保輸入。Cancel、Esc 或關窗不提交。[Writeback 的 module Edit](../app/measure/writeback/README.md#dialog-lifetime) 共用區塊和彈窗，只在 Apply Selected 寫 library。

`zcu_tools.gui.session.ui.new_entry_dialog.NewEntryDialog` 在選範本時固定一份 Destination capture，從 `TemplateDef.placeholder_names()` 取所需名稱。`zcu_tools.gui.session.aliases.scalar_alias_bindings` 用同名 resolved aliases 對應 `Template.bindings`；只能單名。缺列、未綁、解析錯或清單會顯示診斷並停用 Create，診斷由 Controller 或 dialog 決定。換範本重新捕捉並重建 State 與 Editor，重設欄位、折疊和捲動。只保留手填 Name，未填取 `default_name`，同 family 用 `_2`、`_3` 去重。Create 經 `apply_library_change` 提交 put 到原 scope；失敗由 presenter 報錯並留在 dialog。其他 caller 也要明填 bindings，展開缺 binding 報 `ValueError`。Measure RPC 使用固定 capture 的同名 scalar aliases，缺列或未綁先逐名報錯，不從 entry 名猜角色。

### 關鍵設計

`zcu_tools.gui.session.services.build.build_session_services` 是共用量測 session 的組裝點。Host 建立 app-local gate 和 background，再注入 operation infra。`OperationInfrastructure` 明示轉交 gate、background、runner、handles，不擁有政策、不另建 instance，也不從 runner 反查 ports。`build_session_services` 接收 `operations` 和 `progress`，讓 `DeviceService` 共用同組 instances；progress 獨立注入，`SessionServices.runner` 與 `SessionServices.progress` 保留原 instance。Operation caller 從 bundle 取用，不另傳 runner/progress。Bundle 還組裝 services/facets，依 `project_root` 注入 `result`、`Database` roots 和 entry 資產 binder。

`zcu_tools.gui.session.ports` 的 `ExclusionGate`、`BackgroundExecutor`、`ProgressHub` 分別隔離互斥、背景工作和進度。`BackgroundExecutor.submit(work, run_in_pool=..., on_done=..., on_error=...)` 不接 scopes。Concrete Qt 與 thread-pool adapter 都支援 shared-pool 或 dedicated worker，終局回 owner thread。`quiesce()` 只在 concrete adapter，等待 worker 和 delivery ack。`ManualOwnerScheduler` 由建它的 owner thread pump；[headless 測試](../../../../tests/gui/session/test_headless_composition.py) 用正式 build 驗證無 `QApplication` 的 MockSoc success/cancel、owner 投遞、progress 和 exclusion。

Types、events、operation handles、ports、state、pbar_host 和 control facets 不依賴 Qt widget。Qt adapters 與 `ui` 接 Qt。此共用層不反向 import `gui.app.*`；`.importlinter` 的 `session-no-app`（C2）檢查方向。Composition 測試不是所有 leaf 的 import 禁令。

`zcu_tools.gui.session.events.SessionEvent` 的字串值就是 wire event name。Typed payload 帶 entry、point、MD/ML、SoC、device setup、gate、connection 或 operation facts；搬移 payload 不改 wire 字串，見 Measure 的 `test_remote_event_dialog_view.py`。`zcu_tools.gui.session.state.SessionState` 持有 live `SessionEnv`、device 狀態、preferences 與共用 `VersionTable`；Measure State 繼承它。`ExpectedError` 只逐一納入 caller 可修正的 concrete failure。`OperationConflictError`、context validation、predictor readiness 及 value lookup 的 expected leaves 帶 typed category。`ValueLookupError` parent、`ProviderError`、SoC/device async terminal 及 registration failure 仍是 unexpected。

#### Operation 的 lease 與取消

`zcu_tools.gui.session.hardware_gate.RunBlocksHardwareGate` 以 wire 字串識別 app 注入的 run kinds 和共用的 `soc`、`device`。App run kinds 彼此互斥，也擋 SoC 與 device 操作。SoC 操作彼此互斥，但不與 device 操作互斥。Device 操作按 resource ID 互斥；新 device 請求未指定 ID 時，任何有效的 device lease 都會擋下它。App 可另加自身的政策。

Owner 在 [`OperationSpec`](operation_runner.py) 提供 `kind`、非空白的 `note` 和可省略的 `tab`。`note` 只供顯示。`exclusion=None` 表示不取 lease；`ExclusionRequest` 只帶排他政策用的 resource ID。Runner 把同一份 kind 與描述交給 handle 和需要的 lease。Gate 記下發起者類別 `origin_kind` 和單調起始時間；[`RunBlocksHardwareGate.snapshot()`](hardware_gate.py) 回傳 `GatePresence` 的 `kind`、`origin_kind`（`user`、`agent`、`system`）、`note` 和 `active_for_seconds`，不暴露原始時鐘值，也不按經過時間裁決互斥。每次登記或釋放 lease 都發出 `GateChangedPayload`，包含當時仍有效的 leases。這不是 live operation 清單；兩者的分工見 [ADR-0066〈Hardware gate presence〉](../../../../docs/adr/0066-operation-lifecycle.md#hardware-gate-presence)。

`zcu_tools.gui.session.operation_runner.OperationRunner` 不認領域 kind。它依序 ensure admission、create handle、register lease、建 progress、submit、settle。Run、Analyze、workflow、startup、device 和 SoC 操作走同一機制。`open_lease` 交可跨 callback 保存的 token、settle、origin，`inline` 包同步 lexical body。Lease 不常駐 ambient origin，callback 執行時才進 captured origin。Terminal policy callback 例外記 log 並 settle failed。Cleanup 依序丟 progress、settle handle、release exclusion；任一步失敗記 log，仍嘗試其餘步驟。再次呼叫同一 closure 記錯並 no-op。

`zcu_tools.gui.session.operation_handles.OperationHandles` 紀錄 kind、描述、tab、captured origin 和單調起始時間。Owner thread 的 `active_operations()` 與 `live_count()` 讀同一個 live registry，分別列出及計數未 settle 的 handles。`create` 要 caller 明示 captured origin；`event_origin(token)` 從 live 或 retained-done record 投影字串 operation ID。`has_cancel_hook` 和 channel 的 `can_cancel` 查一般取消能力。[`OperationChannel`](operation_handles.py) 將 Settled／Stop 依單一 FIFO 投遞，先送 Stop 再呼叫 hook；單一 consumer 依到達順序用換行合併理由，只對 cancelled 終局填 `AwaitResult.feedback`，不替 hook 或多個 awaiter 消除競爭，也不規定 MCP 回覆欄位。Cancel hook 失敗只記 log，Stop 仍入列，`cancel_all` 繼續其他 operations。

`zcu_tools.gui.session.services.progress.ProgressService` 提供 per-operation pbar、bound factory 和 owner subscriptions，經 `ProgressTransport` 投遞。壞 listener 逐一記錄並 detach，其他 view 與 cleanup 繼續。`zcu_tools.gui.session.scopes.progress_ambient` 是 Qt-free pbar ContextVar，Figure 用 operation-owned Plots，不用該 scope。`pbar_host.ProgressBar` 給 worker `update(delta)` 與 `set_progress(n)`，主線程 `ProgressBarModel` 保狀態。UI 的 `LightweightProgressBar.setValue` 只更新狀態並排 repaint；`ProgressStack` 只寫改變的 maximum/format/value，可注入 profiling callback 分量測 derive 與 writes。

#### Analysis-only operations

Fluxdep search 重用 `OperationRunner`、`OperationHandles` 和 `ProgressService`。Runner 的 gate／progress 可為 None；`begin` 在建 handle 前拒缺必要 facet。純分析不用硬體 gate。`OperationSpec.on_opened` 在 lease registration、progress notification 和 submit 前取得 token，讓 domain 先提交 admission。帶 exclusion 的 hook 只改 owner state，不通知 listener 或重入 UI；無 exclusion 的分析 owner 可發布活動。若啟動在交付 token 後失敗，owner 可用同一 token 回報；hook、registration、factory 或 submit 失敗時 runner 清理並重拋。Measure 持有自己的硬體政策；Fluxdep 的輸入捕捉、版本比對與結果提交留在 [Fluxdep search owner](../app/fluxdep/search.py)。

#### Same-operation continuation

Producer delivery 後，domain 可保留未 settle 的 operation，呼叫 `OperationRunner.continue_operation` 交下一個 producer。Runner 重用 token、captured origin 與原 settle closure，不建 handle、lease、cancel hook 或 progress factory。Owner 管 producer exclusivity 和 closure 歸屬；runner 不另建 registry。同步 submit 失敗保留 ownership，讓 owner 重試或終結。Worker 失敗交 terminal policy；policy 例外逃出則 settle failed。最後仍走原 call-once cleanup。

[Qt executor](adapters/qt_background.py) 與 [headless executor](adapters/thread_pool_background.py) 將 `Exception` 或 `KeyboardInterrupt` 原樣交回 owner，不自行改成 cancelled，也不捕捉所有 `BaseException`。

#### Shutdown

[`ShutdownCoordinator`](services/shutdown.py) 只輪詢開始關閉時的 handles，回 `WAITING`、`SETTLED` 或 `TIMED_OUT`；[`QtShutdownDriver`](adapters/qt_shutdown_driver.py) 在 `SETTLED`、`TIMED_OUT` 或輪詢拋錯時交付 close callback。Measure 另等背景工作，見 [ADR-0066〈Shutdown 與 device 資源〉](../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。

### 程序偏好與保存

`zcu_tools.gui.session.persistence.SingleFileCaretaker` 是 app-neutral、typed 的單檔保存器，codec 由 app 注入，schema、版本和觸發時機歸 app。它不依賴 Pydantic、Qt、cfg 或 app。預設使用 `zcu_tools.utils.cache.user_cache_root()/gui`，與 discovery 共用 user cache root。`ZCU_TOOLS_CACHE_DIR` 要非空絕對路徑，不符在建立 caretaker 時報 `ValueError`。顯式 `cache_dir` 直接使用，不讀 override。Platformdirs 與 temp fallback 見 [user cache](../../utils/README.md#user-cache-root)。

JSON、UTF-8 或 codec 格式錯，以及讀檔 I/O 失敗，都用 fresh defaults 開啟並透過 `RestoreOutcome.load_error` 通知 host；I/O 不冒充 decode 失敗。不改寫或備份原檔，正常保存時機不變。Provider 或其他 restore 故障照傳。Measure framework 只保存 `measure_layout_v1.json` 的視窗尺寸與左面板寬度，不保存、還原或遷移 SoC、device、entry／point、tabs／input。Controller 從 `ProjectSettingsService` 查已記住的左面板寬。Session preferences 只供本程序 Entry／SoC 預填，不代表已開 entry 或硬體。Workspace snapshot 和 FormInput reload 只在 RAM，不是持久 schema，見 ADR-0063、ADR-0064、ADR-0079。

Session 只提供 live read/build，不選腳本或決定要保存的領域資料。框架預設腳本的位置見 [ADR-0064〈Measure 啟動腳本〉](../../../../docs/adr/0064-process-startup.md#measure-啟動腳本)，逐項還原見 [Measure 組裝](../app/measure/README.md#composition-root)。

## Reference

### DocumentSet

`zcu_tools.gui.session.parameters.DocumentSet` 持[已安裝組](#contextsession-environment-與-run-snapshot)的三個 handles 和准入過的 alias 觀察。GLOBAL 的 global set、active set 是同一組；POINT 保留 global 給 Inspect 和 watcher，active set 指向 point。兩種參數 handle 均由 `ResultEntry.parameters` 開成 `ParameterView`。`content()`、`library_content()`、`revisions()` 只讀已安裝狀態，不開檔或 refresh。

### DocumentSetCapture

`zcu_tools.gui.session.parameters.DocumentSetCapture` 是[固定投影](#固定-capture)。`DocumentSetCapture.from_set(documents, target=..., storage=...)` 從已安裝組固定參數與 library。Caller 用 `capture_storage(view)` 從原參數來源取得 storage，再顯式交 factory。`bind_aliases(aliases, *, alias_error=None)` 固定當次有序 alias mapping 和來源錯。`capture.aliases` 回 mapping 副本。`alias_names()` 回所有已綁列的解析結果，保留列和清單順序，略過空列及以空列結尾的單名連結。無表回空 mapping。壞連結或來源故障照常拋出。`lookup`／`lookup_point`／`value` 都支援裸 `$alias`。Load 只用快照的 alias 表和參數解析 `$alias`。

#### DocumentSetCapture.resolved_aliases

`capture.resolved_aliases()` 是[固定表](#alias-的工作焦點)的瀏覽投影。依原序回 `ResolvedAliasRow(alias, value, resolved, error)`，保留表中的 softlink。只有單列 `RoleResolutionError` 轉成 `resolved=None` 和 `error`；來源與可讀性故障使整次讀取失敗，不從 live 補值。

### DocumentSetRef

`DocumentSetRef(entry_name=..., point=None)` 指 [Result root](#contextsession-environment-與-run-snapshot) 內的一個 scope，以資料夾名認 entry。None 指 global，label 指 point。不含 kind、handle 或 session generation，不以 UUID 認來源。

### ContextService.read_context

`read_context(*, aliases=None, point=None)` 回[已安裝的固定 capture](#固定-capture)。預設讀 global，明示目前 focus label 才讀 point。其他 label 拒絕；EMPTY 報 `FailedPreconditionError(no_context)`。固定 parameters、library、storage 和全表。`aliases={"qubit": "Q2"}` 只覆寫當次具名列，保留 dependent authored links，不改已安裝的表、版本或 selection。語法錯走 [GUI 轉譯](#alias-的工作焦點)。

### ContextService.read_target

`read_target(target)` 開[固定 target](#documentsetref) 當下磁碟的 parameters／library，不讀 aliases，不用已安裝組。回傳的 capture 不綁 alias 表。壞 alias 檔不擋查詢。它不改 selection、版本或事件。

### ContextService.apply_aliases

`apply_aliases(aliases, *, point=None)` 接收有序的 `Mapping[str, AliasValue]` 並保存 [alias 表](#alias-的工作焦點)。None 寫 global；只有目前 focus label 才能寫 point，其他 label 在驗證和讀寫前報 `InvalidInputError(point_not_focused)`。未開 entry 先報 `FailedPreconditionError(no_context)`。不暫存或提供預設表；startup 先開 entry，再呼叫 `ctx.context.apply_aliases(aliases)`。

`ContextService` 先驗整表，再由 `AliasFile` 原子保存。錯誤保留舊表、版本和舊檔。成功後先安裝表與確切 revision。作用中表的內容或順序改變，或修復舊錯時，推進 context 版本並發布帶有序 mapping 的 `AliasesChangedPayload`。內容和順序相同且舊觀察有效時仍保存與安裝 revision，不加 context 版本，也不發該事件。非作用中的 global 寫入在更新 global 快取與 revision 後發 `EntryDocumentsChangedPayload`，不改焦點、作用中版本或舊 capture。

### 值來源與 Expression

`zcu_tools.gui.session.value_lookup.ValueLookup` 是 `SessionEnv.values` 的唯讀 facade，供 defaults 和 resolve-once。`zcu_tools.gui.session.services.value_sources.ValueSourceBinder` 訂閱 Context／Device facts，用具 owner 的 replace/unregister 維護 `context.active_label`、`project.result_dir`、`project.database_path` 及 `device.<name>.*`。Named device source 包含 `.name` 和 cached info，如 `value`／`status`。Provider 只看 `DeviceState.info`，不 poll、不推論 active 或 flux。`ValueRegistry` 只有組裝根和 binder 修改；`ContextService.list_value_sources`／`read_value_source` 給 GUI 與 remote 查詢，`ValueRef`／`resolve_value_ref` 做即時型別檢查。Lookup 分別回報 key 未註冊、值不可用、provider 故障與型別錯誤。重複的 key 由 `ValueRegistry` 在註冊時拒絕。架構分工見 [ADR-0037〈Resolve-once 輸入〉](../../../../docs/adr/0037-measure-gui-value-lookup-resolve-once.md#resolve-once-輸入)。`value_lookup.name_from_type(type_)` 定義 int、float、str、bool 的 scalar type name；app 決定帶領域 context 的錯誤文字和 unsupported-target 轉譯。

`zcu_tools.gui.session.expression` 用 simpleeval 的函式／算子白名單、AST 和數值大小限制查[固定 capture](#固定-capture)，不使用 Python `eval` 或 SymPy。`evaluate_scalar_expr` 保留 int、float、complex；單獨 `$alias` 只能求單一名稱 str，顯示 alias 的原解析訊息。`evaluate_numeric_expr` 只接受 real 結果。`**` 是冪次，`^` 沿用 XOR。函式為 sin、cos、tan、sqrt、exp、log、log10、abs、min、max，常數 pi、e。Math 不自動轉 cmath。Min/max 至少兩個數值參數，不收單一 iterable；無原生排序也報 `ExpressionError`。

Expression 與固定 capture 共用 entry 的 [AliasReference](../../resources/entry/README.md#aliasreference) 判斷 alias 根。Expression 中 `$` 和名稱須緊鄰；固定 capture 的點路徑仍由參數文件解讀。

下標以整數讀 list（可負，拒 bool 或 float），以字串讀 mapping，兩者可為運算式，如 `$mux.wiring.ro_ch[0]` 或 `$qubit.flux.period[$qubit.flux_dev]`。字串 literal 和 captured path 字串只作 key，不做算術。容器只作中間值。越界、缺 key、容器或 key 型別錯均為 `ExpressionError`；來源故障照傳。保留名稱撞來源時拒絕。沒有 Python attribute access、任意呼叫或 slice。Form 初值失敗按既有規則留空必填，`seed_sources` 保完整原文及 available／missing 狀態。`EvalRef` 是 apply-time marker，不保存。

### SoC 配對與釋放

`zcu_tools.gui.session.services.connection.SoCConnectionService` 在 owner thread 以 `SoCConnectionService.install_soc(soc, soccfg, release=None)` 換 board/config，`uninstall_soc()` 發布空 pair。兩者走 `soc` lease，依[共用 gate 的互斥規則](#operation-的-lease-與取消)與 app 設定的 run kinds 放行，例如 Measure 的 [`run` 與 `workflow`](../app/measure/README.md#workflow-hosting)。放行後發布 pair，不依發起者類別決定是否發布。同一實例只影響 release。換成不同的 SoC 實例或卸載時，先發布新 pair，再在 owner thread 執行舊板的 release 一次。重裝同一實例時，省略 `release` 會沿用原 callback；另給 callback 則換用新的，不執行舊的。自建連線用 `release_soc_proxy`；caller 安裝不同實例時若沒給 `release`，新板沒有釋放 callback。Release 失敗記 log，不阻止替換。SoC connect 是 off-main、無取消點的 `OperationRunner` client，終局發 `ConnectionFinishedPayload`。

### Device 的註冊、讀值與關閉

`zcu_tools.gui.session.services.device.DeviceService` 由 ports 注入 gate、background、progress。Connect、disconnect、setup 在 off-main 執行；前兩者終局是 `DeviceOperationFinishedPayload`，setup 用 `DeviceSetupFinishedPayload`。`device_models` 定義共用 request 和 read projection；`DeviceSnapshot.info` 是 cached reference，不是深層固定的硬體 snapshot。

`register_device(name, driver)` 在 owner 接受現成 `BaseDevice`。先讀 info，成功才接管並發布。Live 同名拒絕，idle `MEMORY_ONLY` 可替換並保 remember。Run 或同名 mutation 中拒絕；失敗不接管或關閉候選。通用 `DriverFactoryPort` 供手動連線，注入 registry 可用 `publish_initial_devices()` 發已有 drivers。Live rows 優先於同名 remembered rows，其他 remembered rows 不自動連線。首次連線失敗保留 `MEMORY_ONLY`、address 與 error，operation failed；GUI 與 remote 讀同一原因，可改 address 重試 Add。

Adapters 的同一 catalog 供 service 和 dialog 使用，base 定義 `DeviceProtocol`、panel、bias_source、user_connectable 等接縫。各已知儀器的 adapter 與專屬 Qt panel 同模組，未知 type 無預設 factory 或專屬 panel。FakeDevice 不列手動 Add，已有 row 用專屬 panel。`user_connectable=False` 只禁手動新增。經 `register_device`、`publish_initial_devices` 或 `register_remembered_devices` 建立的已知 adapter row 可依原 address Reconnect，未連線改名後亦然。顯式 FakeDevice address 取 process-shared instance，不重設設定或模型，session 不載入模擬環境或組裝模擬資源。

`DeviceService.get_device_unit` 從有效 cached Info 取 `value_unit`，YOKO 是 A/V，Fake 用 native。無 Info 時 UI／snapshot 顯示 none；strict binding 拋指名的 `DeviceRegistrationError`，不從 type 推測、不查硬體或改 connected/offline 狀態。Panel 保留 mode、output、value、rampstep，不給 `value_unit` 編輯。完整 cfg 以 Info 驗單位，snapshot 和 recipe 用同一事實。

`DeviceService.poll_device_info(name)` 在背景盡力讀 driver。Memory-only、connecting、disconnecting 和未知的 mutation 略過；setup/ramp 仍可讀 current value。回 owner 時若目標已不可讀，或同名 driver 已不是讀取時的實例，就丟棄讀值，不改快取、版本或發布事件。這是身分檢查，不替同一實例的多次讀取排序。仍可讀且實例相同時，更新快取並清除該裝置列的 `error`。State 比對整份 `BaseDeviceInfo` 的值，只在值不同時遞增版本；service 此時才發出 `DEVICE_CHANGED`。單次讀失敗保留快取，worker 不改 State。

`SessionState.remove_device(name)` 只刪除 `device:<name>` 的版本鍵，不改同名前綴的其他 device 版本。裝置集合的 `DEVICE_SET_VERSION_KEY`（`devices:__set__`）在新增或移除成員時遞增，只改既有成員的狀態或讀值不會推進它。Cached lookup 不等於這項 live refresh；`DeviceControlPort.try_poll_device_info(name)` 由 guarded UI/host 判斷是否送出。背景觀察與 Run 證據的分界見 [ADR-0076〈活動資訊與數值讀回〉](../../../../docs/adr/0076-device-activity-and-readback.md#活動資訊與數值讀回)。

正常關閉先 drain，再在 owner thread 反序執行 caller callbacks 各一次，最後關硬體。Callback 失敗記 log 後繼續，drain 逾時不先消耗 callbacks 或關閉硬體。`DeviceService` 的一般 disconnect 與 `close_all_devices()` 都用 registry 的 `close_device()`，整批關閉時每台各嘗試一次。成功轉 `MEMORY_ONLY`；失敗保 `CONNECTED` 與 error，最後拋 `ExceptionGroup`。Measure 的 `Controller.close()` 只收背景，`finish_close()` 共用關閉順序，`close_hardware()` 先卸載 SoC 和 release，再逐台關閉。錯誤記錄不阻擋 GUI 結束，重呼不自動重試。
Disconnect 不隱含 RF off、歸零、reset 或自動重試，也不保證儀器狀態不變或重試安全。

#### Disconnected device rename

`DeviceService.rename_device(old_name, new_name)` 在 owner loop 改 idle `MEMORY_ONLY` row，不換 DeviceManager 的鍵，也沒有 MCP rename RPC。兩個 State 鍵同次提交後才發布集合變更，live snapshots、value sources 和後續 preferences 使用新名。名稱用 `zcu_tools.cfg_model.validate_device_name` 驗證。改名時同時在 State 與 driver registry 查撞名；同名的 idle 請求不修改資料。Dialog 只在未連線且可編輯時開 Rename 欄與按鈕。允許改名的條件、名稱限制和不連帶改寫的資料見 [ADR-0076〈未連線 device 改名〉](../../../../docs/adr/0076-device-activity-and-readback.md#未連線-device-改名)。

#### Operation markers

`zcu_tools.gui.session.ui.device_dialog.DeviceDialog` 可見時在 GUI thread 透過 `DeviceControlPort` 讀 driver activity。操作中及最後完成後約一秒顯示藍點，接續的短操作維持穩定。讀取不碰硬體、不重建 selection 或決定 admission。Apply、實驗、remote、workflows 都用同一 driver 觀察。State 的 setup status 仍獨立控制 Stop 和編輯；選定 device 的 value poll 也有自己的生命週期。

### Entry、SoC 與 device dialog

`zcu_tools.gui.session.ui.entry_dialog.EntryDialog` 由上到下放 Result entry、Working points 和 New working point。拉高只擴點清單。New/Open 與 Switch/Create 均交 [context owner](#contextsession-environment-與-run-snapshot)。Global 列可切回 global。Create 收 Label、Mode、Clone from、Description，遵循 [seed 契約](../../resources/entry/README.md#文件與-seed)。Track device 用 cached value 和 unit 建議可編輯的 Label，不讀硬體或綁裝置。重開只查快取，不切 binding 或連線。

`zcu_tools.gui.session.ui.soc_dialog.SocDialog` 經 `SocControlPort` 提供 IP、Port、Connect、狀態與 soccfg 瀏覽。每次 show 用快取預填並同步，Disconnected 清舊 soccfg，可見時由 SocChanged 更新。

`DeviceDialog` 只收 device control 與獨立 parameter provider。Eval mode 在 Apply 解析，不污染 control facet。專屬 panel 由 adapter 建立、按需保留。Dialog 只在可見且有選取時，以一秒 QTimer 對選定裝置 `try_poll_device_info`，`DEVICE_CHANGED` 回來時維持選取。Hide、close 或無選取就停，不常駐、不輪詢全體。

Host 用 `set_read_only` 鎖 Entry、SoC、Inspect、Device 和 ARB。連線完成或事件刷新不解除鎖。Entry 保 point 選取、description、paths、查詢刷新與 Close，禁止 entry／point 提交。SoC 保 soccfg 和 Close，鎖 IP、Port、Connect。Device 禁 Add／Drop／Apply／Reconnect／Stop 和 panel 編輯，仍可 Refresh、選取、poll、Close。Inspect 的「Arb Waveforms…」仍可開，`ArbWaveformDialog` 只接 `ArbWaveformPort`，Measure 和 workflows 共用。ARB 唯讀保草稿，禁編輯與 Save；資產選取、Refresh、預覽和 Close 可用，解鎖後 Save 仍須有效。

### 結構

| 接縫 | Owner 與 caller |
| --- | --- |
| Context | `context_control.ContextControlPort` 由 `services.context.ContextService` 直接實作，提供固定讀取、cached entry/point、alias、revision、單檔 reload、同步狀態和 value-source。 |
| Predictor | `predictor_control.PredictorControlPort` 直接用 `services.predictor.PredictorService`，查顯式參數與 entry predictor 檔，供 dialog／remote。 |
| Entry、SoC | `entry_control.EntryControlFacet`、`soc_control.SocControlFacet` 分別提供 `EntryControlPort`、`SocControlPort`。Entry facet 透過 devices 提供 cached label 建議；SoC facet 有單一可替換的 connection 完成訂閱。 |
| Device | `device_control.DeviceControlFacet` 組 DeviceService、ProgressService、BaseEventBus，透過 `DeviceControlPort` 給 DeviceDialog、PredictorDialog 和 remote。它管 lifecycle、query、progress、訂閱與 live poll；cached numeric 讀取不碰硬體，port 不給參數容器。 |
| Progress | `progress_control.ProgressControlFacet` 以 `ProgressControlPort` 提供 owner-keyed 訂閱和查詢；operation-ID 查詢留 app controller／remote。 |
| Arb waveform | `arb_waveform` 定義 host-neutral port、keys 和 preview 結果，供 shared ARB dialog、Inspect 和各宿主 remote。 |
| Context 寫回 | `services.context_writeback.ContextWritebackTarget` 綁固定 entry/point 到 executor，共用 `arb_waveforms` 版本，不增加交易或重試。 |
| 基本 ports | `ports` 定義 `OwnerScheduler`、`DeviceProtocol`、`DriverFactoryPort`、`DeviceRegistryPort`、`ContextReadPort`、`ProjectContextPort` 與 operation/progress ports。Production registry 是 session 的 `DeviceManager`，測試可注入 in-memory fake。 |
| Runtime adapters | `adapters.manual_owner_scheduler.ManualOwnerScheduler` 與 `adapters.thread_pool_background.ThreadPoolBackgroundExecutor` 組 headless；`adapters.qt_owner_scheduler.QtOwnerScheduler` 用 queued signal，`adapters.qt_background.BackgroundRunner` 做背景，`adapters.qt_progress_transport.QtProgressTransport` 將 worker progress 投到 GUI thread。 |
| 關閉 | `services.shutdown.ShutdownCoordinator` 在 Qt 外 cancel-all/poll；`adapters.qt_shutdown_driver.QtShutdownDriver` 用 QTimer 供 Measure closeEvent，tick 或 close callback 失敗記 log 並 guarded close。 |

Measure Controller 依表中六個 control ports 對外，caller 欄位仍標 port 型別。`SessionServices.context_control`、`predictor_control` 與 owner service 是同一物件。`types` 定義 `SocProtocol`、`SocCfgProtocol`、`SocHandle`、`SocCfgHandle`、`ContextReadiness`、`SessionEnv`；device requests 由 `device_models` 定義。

### 獨立 predictor

給 [PredictorControlPort](#結構) 一個明確 frame 和各台 `device_values`，才能查頻率或校準。`zcu_tools.resources.predictor_file` 的 `zcu.predictor` v2 保存能量／asymmetry `params`，以及 offset、各台 signed period 和 unit 的 `flux`。檔案描述一批資料的 alignment，不是現行元件校準。`zcu_tools.gui.session.services.predictor.PredictorService` 和 predictor RPC 不以 component、alias、dialog 或 cache 補值，缺哪台就指名。Flux 換算由 `zcu_tools.analysis.flux` 擁有，再交 simulate。GUI→analysis 的依賴沿 ADR-0072 的 C8/C9。

`PredictFreqRequest`、`CalibrateOffsetRequest` 帶 frame 和完整 `device_values`。`PredictCurveRequest`、`PredictMatrixCurveRequest` 另帶 `axis_device`、橫軸 native values 與各台固定值，不需掃描軸的當下值。`calibrate_offset` 只回應加到目前 offset 的 Φ0 correction、actual MHz 和 clamped。Dialog 先顯示新 offset，再發布成功狀態。

`zcu_tools.simulate.fluxonium.predict.FluxoniumParams` 與 `zcu_tools.simulate.transmon.TransmonParams` 可帶未知欄位，`missing()` 指名。齊全且有效才建中性查詢模型。Service 不持 installed model、不讀 dialog。它經 `ContextControlPort` 取 `ResultEntry.predictors_path`，`list_files` 列 entry 的 `predictors/*.json`，`load_file` 只收含 `.json` 的單一檔名，不收絕對路徑或路徑片段。未開 entry 時 list 回空，load 拒絕；開 entry 不需選 point。格式或 I/O 錯照傳，不用預設參數代替。

Qt-free `PredictorTrial` 保 model、能量草稿、可選 frame、offset、裝置值與橫軸，統一組 requests，提供 predict、table、curve coordinates、欄位錯誤、校準 readiness 和試算。頻率解析回具名結果、不記 log；control 未預期例外照傳，由 dialog 記錄。`PredictorParameterEditor`、`PredictorFluxEditor` 共用同一 trial，分別呈現 model／nullable 參數及 frame/native 值草稿。Flux editor 用檔案建立儀器列、signed periods 和各台單位，手動編 offset、native 值與單選軸；缺值留白，查詢才指名拒絕。參數 editor 的完整預填用同步 callback，保刷新及保存次序和例外傳遞。

`PredictorCurveTabs` 持三張 canvas、toolbars、matrix capability 和跨圖 marker、highlight、xlim，不保物理模型。`CurveCoordinates` 指定 frame、橫軸及固定值，透過公開 request 查詢。`PredictorCurveCanvas` 畫頻率的 native value／flux 雙 x 軸，支援多 transition highlight。可拖 marker 不折回，出窗時平移；host 可關掉拖動，live mode 只接外值。繪圖在 GUI thread 同步，不 marshal。

`PredictorDialog` 管版面、tracked table、live mode、timer、狀態、檔案 UI、marker 和生命週期，不把整個 dialog 傳給 child。不訂閱 device；只有載入 frame 時讀快取，live 值由 host 給。Programmatic 預填一批結束後停參數 timer、立即刷新、同步校準並保存一次。User edit 先清舊結果、同步狀態並保存，再啟動 150 ms debounce。ADR-0067 記錄 widget 分工的依據。

選檔後按 Load 才預填。Native 值取快取，缺值留白，可手動改。初始橫軸是檔中第一台儀器，不讀 component。Refresh files 保選取但不載入；無檔案提示開 entry 或新增檔。重開不覆寫手動值。能量標 GHz，`d` 無因次，裝置用檔內單位，offset 用 Φ0。校準頻率預設空白；能量空白為 None，非法文字指名錯誤。模型選單有 Fluxonium、SQUID transmon，各自顯示能量欄位，共用 flux。Load 按檔內 model 選型。Fluxonium 顯示頻率、`|n|`、`|phi|` 曲線；transmon 沒矩陣能力，只顯示頻率。試算與 Calibrate 不寫元件、來源或版本；只有 Save as 明確寫指定 v2 檔。

Measure registry 啟用 `predictor.json` user cache。`zcu_tools.gui.session.predictor_cache` 擁有既有 `PredictorSnapshot` v2 與 codec。Trial snapshot／restore 保存與替換 model、nullable 能量、可選 frame、已知 native 值與所選軸；匯出的 PredictorFile 只有能量和 frame，不知道來源。Dialog 協調控件、`SingleFileCaretaker` 與另存 I/O。只有可寫且草稿可解析才保存，唯讀關窗或非法草稿不覆蓋舊 cache。Standalone 以 `enable_parameter_cache(cache_dir=...)` 啟用隔離 cache 並立即還原。壞或舊 cache 回空 trial 和錯誤，不遷移、不讀寫 component `DocumentStore`。

上位設計見 ADR-0088、ADR-0063、ADR-0064、ADR-0065、ADR-0066、ADR-0067、ADR-0068、ADR-0072、ADR-0076、ADR-0079、ADR-0081。
