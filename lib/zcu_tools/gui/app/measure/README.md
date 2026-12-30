**讀者：** framework-dev。組裝 Measure、註冊 adapter，查找 tab、Form 與結果的 owner。

# `zcu_tools.gui.app.measure`

Measure 接收 lab 注入的實驗定義，管理實驗與 workflow tabs。開發時從 [Owners](#owners) 找執行、保存、寫回和呈現的入口。操作量測見 [Measure 共用操作流程](../../../../../zcu_lab/v2/operator-workflow.md)。

從命令追查結果時，先看 [Tab admission](#tab-admission)，再查 [services 的操作分工](services/README.md#操作-owners)。查通用連線和回覆送出，讀 [GUI RPC 傳輸](../../remote/README.md)。

## Immutable definition values

[`Adapter`](adapter/value.py) 是固定的實驗宣告。`spec` 指名實驗 tag 和持久格式，`make_form` 從固定 `FormContext` 建立 fresh Form，`run` 將表單輸入轉為實驗實際使用的 cfg，並回 `RunRecord`。即使不用轉型，仍由 adapter 宣告 `run`。`RunService` 依 [Run 證據](services/README.md#run-證據) 附上 metadata，不另包一份 record，也不以 Form input 替換 record 的 cfg，包括 `cfg=None`。[ADR-0067〈Adapter capability 與事件〉](../../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)說明這項交接與事件分工。

| 宣告 | 決定的能力 |
| --- | --- |
| `analysis=Analysis(...)` | 提供 Primary Analyze。 |
| `analysis=None` | 不提供 Primary Analyze。 |
| `post_analysis=PostAnalysis(...)` | 提供 Post Analyze，仍須有已採用的 Primary 結果。 |

`AdapterCapabilities` 從此推導能力，不另收旗標。每個 adapter 都可嘗試 Load，由 spec 判斷相容性；Run 一律需要 SoC。能開 tab 不等於能執行，見 [Tab admission](#tab-admission)。`Analysis` 和 `PostAnalysis` 的 options callback 以固定來源產生可編輯選項，Post 另取已採用的 Primary 結果。只有圖而無數值的 Primary 也算已採用；此時 `PostAnalyzeRequest.analyze_result` 是 `None`。宿主準備新來源或 Primary 時建立並保留選項；`options=None` 表示沒有選項表單，不表示沒有能力。簽名見 [`adapter/value.py`](adapter/value.py) 及保留 `context=`、`plots=` 的 [`adapter/hooks.py`](adapter/hooks.py)。

`Guide(markdown, schematic=None)` 是文件宣告；新增文件種類屬於 `Guide`。`Adapter.guide()` 讀 Markdown、不讀示意圖；讀不到時拋出含檔名的錯誤。[ADR-0067〈Adapter capability 與事件〉](../../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)記錄不按檔名找文件的裁定；作者簽名見 [Guide 與 Form 的 lab hooks](../../../../../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks)。

Primary 可用 `summary_lines(source)` 從保留的 `RunRecord` 產生有序文字，無內容回 `()`。[Analysis presentation](remote/README.md#analysis-presentation) 說明採集文字如何和 wire 的 native summary 分開，[R10](../../../../../zcu_lab/v2/figure-style.md#r10圖放理論重點採集設定放摘要)說明該寫哪些資訊。

摘要的成長上限是 [ADR-0072 所定的 O(log N)](../../../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)，N 為掃描點或 shots。回擬合結果、純量、小型固定大小的值，或每個 tone／qubit 一筆結果。Primary 與 Post 發布前用 [`summarize_analysis`](summary.py) 驗證；違規保留舊 pane。摘要將列舉成員換成其值，巢狀欄位也一樣；Save 與 RPC 共用此轉換。檢查每個陣列或序列的 64 元素上限，不量測整個物件的成長率，不能用來代替作者遵守上限。Figures-only 的空摘要與尚無結果如何區分，見 [Analysis presentation](remote/README.md#analysis-presentation)。

## Owners

| 入口 | 查什麼 |
| --- | --- |
| [`adapter/value.py`](adapter/value.py) | Adapter 定義、能力推導、從已讀 Container 還原與產物交接。[Adapter 公開入口](adapter/__init__.py)重新匯出 writeback 型別。 |
| [Measure services](services/README.md) | Tab、Run、Load、分析、結果索引及操作放行。 |
| [Measure artifacts](artifacts/README.md) | 輸出預覽、Save 放行、逐檔狀態。 |
| [Measure writeback](writeback/README.md) | 提案、draft、Apply 和提交收據。 |
| [Measure Qt views](ui/README.md) | 表單診斷、圖、對話框與主窗。 |
| [Measure RPC](remote/README.md) | GUI 程序內的 RPC 投影；MCP 不屬本 package。 |

[`State`](state.py) 在 owner thread 安裝已備妥的 pane 與 artifacts，交換時回傳退役資源，不決定存哪些檔、遞增版本或清理。`preview_pane_transition` 與 Analysis／Post swap 共用退役選擇；唯讀預覽不改版本、artifacts、draft 或 plots。關 tab 時 `State.remove_tab` 清掉 `tab:<id>` 及其 `tab:<id>:` 子鍵，不波及同名前綴的其他 tab。跨執行緒交付見 [ADR-0088〈OwnerScheduler port〉](../../../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)。

[`pane_commit`](services/pane_commit.py) 交 State 交換 pane、登記[要存的檔](artifacts/README.md#輸出規劃)、遞增版本，最後關閉退役 draft、釋放 plots。Analysis／Post 的檔登記不了時，不發布該次結果。Run 或 Load 換來源時清空兩個分析 pane，Primary 換結果時清空 Post，Post 不動 Primary。移除 tab 也走退役清理。單項清理失敗只記 log，不回滾提交或跳過其餘資源。未發布的 plots 走 `discard_unpublished_plots`，不畫最後一幀。採集、`completion` 與終局見 [Run 證據](services/README.md#run-證據)；背景瀏覽與 RPC 查詢的差異見 [Results index](results.md#results-index)。

Artifact 與 Writeback 由 app 組裝，不彼此依賴，但可共用 State、events 和 context；import contracts 見 [ADR-0067〈Adapter capability 與事件〉](../../../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)。

## Composition root

[`MeasureGuiBehavior`](app.py) 接收 [`MeasureGuiLab`](lab.py) 與程序選項。先註冊 components，再用 `lab.templates` 建 Registry 並註冊 experiments。`CatalogReloadPolicy` 指名重載與保留的模組邊界；`lab.workflow_attachments` 在掛載 UI 前交給 workflow facet。框架不反向 import `zcu_lab`，見 [ADR-0072〈Lab 定義與組合根〉](../../../../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

Behavior 組裝 State、Controller、MainWindow、caretaker 與 RemoteControlAdapter。`Controller` 提供操作 facets；生命週期、重載及 library template 入口留在 Controller。`startup_context.simulation_workers` 依呼叫端提供的 CPU 數保留一核心，未知也至少給一個 worker；它不建立環境或改 factory defaults。`apps.measure` 把零參數 behavior factory 交給 [GUI runtime](../../README.md#process-runtime-runtimepy)，logging 就緒後才註冊 catalog。作用中文件 watcher 依 holder 決定只報 pending 或自動重載，切換 holder 時重查 pending；Controller 關閉先卸下 watcher 及 listener。[ADR-0081〈外部改檔由 watcher 重載〉](../../../../../docs/adr/0081-point-data-disk-sync.md#外部改檔由-watcher-重載)管檔案與重載裁定；[Session〈檔案重讀與 revision〉](../../session/README.md#檔案重讀與-revision)管 pending 與 revision，這裡只接 holder 和關閉事件。

腳本選擇和可信邊界見 [ADR-0064〈Measure 啟動腳本〉](../../../../../docs/adr/0064-process-startup.md#measure-啟動腳本)。視窗顯示後 `after_show` 才排腳本 worker；沒有腳本時開 Entry。`--clean` 也略過已存 Qt 外觀。腳本用 [`StartupContext`](startup_context.py) 的 facets 跨到 owner；各 facet 的 docstring 說明哪些命令只能從 worker 等待。`StartupService` 的 `startup` lease 排除另一 startup、experiment Run 和 workflow，不排除腳本自己的 SoC／device 命令。進度與終局更新狀態列及 Run 控制。未處理的例外報腳本路徑與行號，保留已完成工作。腳本的 device 失敗留診斷於 operation 終局和 log，不另彈單項錯誤；手動操作仍通知。預設腳本另外嘗試記住裝置的名稱、類型與位址，以便從未連線列 Reconnect，不重用舊操作 handle。

框架只用 `measure_layout_v1.json` 保存視窗尺寸和左欄寬度。[預設 startup 腳本](default_startup.py)以 `measure-session.json` 依序嘗試 SoC、devices、entry／point、實驗分頁、workflow 分頁。Entry 開啟失敗或已存的具名 point 無法選取便略過兩種分頁，不回退至 Global，也不在日後選來源時補開。Point 為 `None` 時，成功開 entry 即可用 Global。裝置失敗時能保留的就記成未連線列。工具列的 Retry skipped tabs 只用於 catalog reload，不重試這些 startup tabs。腳本用 `TabInput` 傳回 `FormInput.to_json()` 的原稿；來源和結果不在其中。Workflow 分頁由 `ctx.workflows` 用 `WorkflowDrafts` 傳回 Plan 與 Tunables 兩份原稿；run 紀錄和圖不在其中，還原後是閒置分頁，畫面留在實驗分頁。格式壞掉，或 adapter、workflow 名稱未知時，不發布該分頁。Aliases 由工作文件管理；腳本的 `apply_aliases` 入口見 [`StartupContext`](startup_context.py)。

還原 tab 時，丟棄路徑記 log，狀態列的還原摘要寫出有幾個 tab 的欄位變回預設值，並指向 log；不列舊值，不擋 Run。啟動腳本只數自己還原的分頁，兩種都算。Reload experiments 與 Retry skipped tabs 用同一規則，有 tab 還原失敗時，對話框之外仍寫這句摘要。使用者 2026-12-24 裁定沿用 log 與狀態列，不為此新增提示元件。

跨 session 記得 tabs 只求盡力而為，好維護優先，不為少見的漏存加機制（使用者 2026-12-24 裁定）。關 GUI 時，預設 startup 腳本把當下的 SoC、devices、entry、point 和兩種分頁寫進 `measure-session.json`，當下沒開著的就不記。Workflow 分頁也保存草稿，由使用者 2026-12-30 裁定。唯一例外是 SoC：啟動時連不上、關閉時也沒連上別的，就留上次的位址。

沒有 Form 的歷史 tab 沒有輸入可存，`ctx.tabs.current()` 對所有 startup 腳本都略過它，所以預設腳本下次啟動不會重開它。

`Controller.close()` 停止接線並 drain，`finish_close()` 另做 callback 與硬體釋放，順序見 [ADR-0064〈保存與關閉〉](../../../../../docs/adr/0064-process-startup.md#保存與關閉)。`MeasureGuiBehavior.dispose()` 等 `finish_close()` 成功後才停 remote adapter，再處置 Qt tree。`MainWindow.dispose()` 結束隱藏對話框、拆離 tabs 後交付 deferred delete；主 loop 已返回也照辦。部分組裝保留已建視窗供同一清理路徑使用，drain 逾時保留 adapter 與視窗以供重試。成功 dispose 可重複呼叫，隱藏視窗不等於已 dispose。

## Figure presentation

[`MeasurePlotHost`](services/run_analyze_control.py) 在 canvas 掛載後交付原本的具名圖，不改 FigureCollection。頁次、目前圖、Data 閱讀和清理見 [Measure Qt views〈圖面與 Data〉](ui/README.md#圖面與-data)。若要保存整組分析產物，或擷取某張具名圖，見 [Measure RPC〈Completion and provenance〉](remote/README.md#completion-and-provenance)；固定 PNG 幾何和 Run Save 範圍見 [R7](../../../../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)。

## Workflow hosting

`Controller.workflow_control()` 提供不需 Qt pane 的 `WorkflowControlFacet`；`Controller.session_services` 借出同一 session bundle。呼叫端用 [`WorkflowAttachment(script=...)`](services/workflow_attachment.py) 包裝已宣告的腳本，再交 `configure`；Plan、Tunables 與選填 Summary 型別來自該腳本。每次 `open(name)` 建立獨立草稿，即使名稱相同。`tab_id` 指草稿 owner，`run_id` 由每次 Start 產生。Busy 或等 Ask 時拒絕關 tab。腳本結束而分頁還沒釋放時，狀態是 `finishing`；變成 `done`、`cancelled` 或 `failed` 時，該分頁已不再擋 Start 與關閉。關最後一個閒置 tab 也不 drain 或斷開 session。[ADR-0067〈Workflow 嵌入 Measure〉](../../../../../docs/adr/0067-gui-application.md#workflow-嵌入-measure)與 [ADR-0062〈一個 run 的 operation〉](../../../../../docs/adr/0062-experiment-workflow.md#一個-run-的-operation)說明共享 runner、gate 與分開的 lease。

[`WorkflowTab`](services/workflow_tab.py) 固定表單來源。Start 執行目前兩份草稿，用這份來源求值、決定存檔位置與記錄 provenance，和 Run 相同，見 [ADR-0062〈操作對齊單次 Run〉](../../../../../docs/adr/0062-experiment-workflow.md#操作對齊單次-run)。Start 的前提由 `start_admission(tab_id)` 查，按鈕和 `start` 共用，依序是：沒有開啟 entry 回 `no_active_context`；沒連 SoC 回 `no_soc`；該分頁執行中回 `tab_busy`，此時 `start` 和 Refresh、Defaults 一樣拋 `InvalidRunState`。這項查詢不求值草稿，表單錯誤由 `start` 回 `FormErrors`，排在 entry 之後、`no_soc` 之前，和 Run 相同；硬體是否被佔用由 gate 裁決，在清掉上次的內容之前先查。Start 被拒時，上次的 run、它的圖和之後改過的草稿都留著；只有提交給 worker 時才失敗的，圖已釋放。Running 或 waiting 可 Apply Tunables，送完整 model 及新 revision，下一次 `tun.current` 讀得到，不改已固定的 operation cfg。Stopping 不再接受編輯或提交。Start 不重取裝置快取，也不查 driver。作者的 [`Scope.get_device_cfg`](../../../experiment/workflows/README.md#operation-與控制) 才走 [`SessionDevices.get_device_cfg`](services/workflow_devices.py) 即時讀取。Workflow 終局的裝置讀回見 [ADR-0062〈裝置讀回〉](../../../../../docs/adr/0062-experiment-workflow.md#裝置讀回)。

`WorkflowControlFacet.prepare_forms(tab_id)` 與 `reset_forms(tab_id)` 只接受閒置分頁，遵循 [ADR-0065 的表單來源規則](../../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)。Refresh 保留 Plan 與 Tunables 的原稿。Defaults 重建兩份草稿，任一份準備失敗都保留舊草稿與舊來源。已執行 run 的 Tunables 仍可用 `run_id` 查詢。Agent 用 [`workflow.refresh_sources` 與 `workflow.reset_cfg`](remote/README.md#workflow-namespace) 呼叫同兩個入口。

一個 worker 從 Start 跑到終局，Ask 不交還 lease。Stop 使等待中的作者收到 `ScriptCancelled`，不是空答案。真實的 control I/O 失敗保留原錯，清理後交付。Python 答案 model 或欄位有誤時拋 `TypeError` 或 `ValidationError`，不終止 run。問題比對和合作取消見 [ADR-0095〈Async 協作與控制命令〉](../../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)，狀態欄位和 request ID 的比對方式見 [Workflow namespace](remote/README.md#workflow-namespace)，本機 Stop 與問答畫面見 [Qt Workflow tabs](ui/README.md#workflow-tabs)。

宿主為每次 `Scope.call` 建同 host 的 Plots，回傳或拋錯前收尾。`WorkflowPlots.figures()` 把 operation 的圖投影為 `operation/<name>`，workflow 本身不得註冊此類名稱。新嘗試替換整組 operation 圖，終局保留最後一組；重新 Start 或關 tab 才釋放兩組呈現資源，不銷毀已保留的 Figure。

## Sources and workflow

`Session.cfg` 持有 [`TabFormResource`](services/tab_form.py)，與其 `FormState` 一起保留固定來源。Open、Refresh 與 Defaults 的讀取時機、草稿和換 alias 的規則見 [ADR-0065〈固定來源與 Form library key〉](../../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)。Defaults 只在使用者確認後執行。讀取被拒或失敗時，實驗分頁用對話框顯示原因並保留未提交文字。Logical 草稿命令交 `TabFormResource`；readonly 讀固定 capture，不建立可寫草稿。操作清單被拒時的處理與路徑接縫見 [Measure RPC〈草稿讀寫〉](remote/README.md#草稿讀寫)。

只有 `open_tab_from_file` 隔離 `make_form` 失敗，讓歷史檔可在沒有 Form 的 tab 開啟；template binding 或 defaults 失敗仍阻擋發布。無 Form 時顯示 factory 原因。Defaults 可安裝歷史分頁的第一份 Form。裝置讀取被拒或失敗時保留歷史分頁狀態及原診斷；若後續準備 Form 失敗，更新診斷並拋回原錯，不留下半成品。Native cfg 不填 Form。歷史 Form factory 的裁定見 [ADR-0073〈捕捉來源與使用時驗證〉](../../../../../docs/adr/0073-measure-form-derivation.md#捕捉來源與使用時驗證)；檔案來源、參數快照與 pane 提交見 [Run、Load 與 pane 提交](services/README.md#runload-與-pane-提交)。

Run 後的裝置讀回與本次採集證據分開，見 [Run 證據](services/README.md#run-證據)。在 Global 或 point 操作時，Run／Load 的歷史來源與 Writeback 的當前目的地不互換；[Writeback〈Apply〉](writeback/README.md#apply)說明如何選目的地。Predictor 是獨立查詢，不隨 Analyze 或 Post 傳入。

## Tab admission

[`GuardService.admit`](services/guard.py) 在 owner thread 查 domain 前提，回傳是否放行、第一個拒絕的 `reason` 和共用 `message`。放行時 reason 為 `None`、message 為空字串。各 action 先查 `experiment_unavailable`、`unknown_tab`，再按下表順序查：

| Action | 其餘檢查 |
| --- | --- |
| `RUN` | active context → cfg → SoC 連線 → tab busy |
| `LOAD` | tab busy |
| `ANALYZE` | Run result → analysis capability → 選項已備妥 → tab busy |
| `POST_ANALYZE` | Primary result → post-analysis capability → 選項已備妥 → tab busy |
| `WRITEBACK` | opened entry → Primary result → tab busy |

缺分析能力分別回 `no_analysis`、`no_post_analysis`。Options callback 失敗時保留 Run 或 Primary 結果，原因記在該 pane 的 `options_error`，按鈕與 RPC 都以 `analysis_options_failed` 帶同一個原因拒絕。下次 Run 或 Load 重新準備 Analysis 選項，下次 Analyze 成功重新準備 Post 選項。Load、Analyze 不要求開啟 entry。Run 要，因為按下時就固定存檔位置；分頁開啟時還沒有 entry 的，用當下開著的 entry 和工作點。Save 不用此表，見 [Save 的放行](artifacts/README.md#save-的放行)；Writeback 的各目的地由其 owner 另驗，Post 不能取代 Primary 前提。

Run 只透過 `capture_run_inputs` 做一次 admission 並接受當前 cfg。`TabFormResource.run_invalid_reason()` 先報 Form unavailable，再報 model 或 lowering 首因，其餘計為 `(+N more)`。查詢不接受或發布 cfg；resource revocation、lower hook 例外照傳。命令送出後若被資源或重入規則拒絕，保留 `CfgPreconditionError`。同一次還會取檔名前段，adapter 給不出或不合法就回 `unsavable_name`；表中的查詢不先查這項，所以按鈕仍可按。放行不持有 lease，啟動仍由 [ADR-0066〈問題與決策〉](../../../../../docs/adr/0066-operation-lifecycle.md#問題與決策)所述 gate 裁決。UI 的額外門檻見 [表單與動作](ui/README.md#表單與動作)，wire reason 見 [Authority and dispatch](remote/README.md#authority-and-dispatch)。

## Experiment reload

[`ExperimentReloadService`](services/experiment_reload.py) 保存 RAM-only `WorkspaceSnapshot`，透過注入的 `ExperimentCatalogLoader` 換 registry，再走 Workspace 的正常 close/apply 入口重建 tabs。沒有 Form 的歷史 tab 以 `form_input=None` 擷取，重載後用預設值重建（使用者 2026-12-24 裁定）。任何 tab 重建時拋出例外，都只略過那一個，可用 Retry skipped tabs 再試，其他 tab 照常還原。其他 tab 用 fresh capture 加上同一份 `{data,selections}` codec 還原原稿，丟棄路徑放進 `ReloadReport.dropped_inputs`，呈現見[還原摘要](#composition-root)。`TabSnapshot.cfg_input` 是目前 raw input，不是 RAM reload payload。重載不重建持久範本、硬體 context 或 framework。工具列的確認、重試和 recovery 呈現見 [主窗與對話框](ui/README.md#主窗與對話框)；[ADR-0067〈Source catalog reload〉](../../../../../docs/adr/0067-gui-application.md#source-catalog-reload)說明重載邊界。

## Shared owners and decisions

[Session](../../session/README.md) 提供 SoC、裝置、context 與操作接縫；[Form](../../form/README.md) 定義原始輸入如何還原，[Form adapter](../../form_adapter/README.md) 由 cfg 產生表單，並負責讀寫一份草稿；[Plotting](../../plotting/README.md) 管理 Figure host。

- [ADR-0073](../../../../../docs/adr/0073-measure-form-derivation.md)／[ADR-0079](../../../../../docs/adr/0079-form-field-transitions.md)：表單推導、欄位轉換與還原。
- [ADR-0063](../../../../../docs/adr/0063-persistence-ownership.md)／[ADR-0008](../../../../../docs/adr/0008-cfg-editor-session.md)：Run 持久化和寫回。[ADR-0089](../../../../../docs/adr/0089-inspect-document-commit.md)另管 Inspect 的提交。
- [ADR-0070](../../../../../docs/adr/0070-control-identity.md)／[ADR-0068](../../../../../docs/adr/0068-remote-transport.md)：Local／Remote holder 及 RPC 邊界。
