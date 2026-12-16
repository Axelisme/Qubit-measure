# `zcu_tools.gui` — GUI framework cheat-sheet

**讀者：** framework-dev。共用 GUI 層、app 邊界與生命週期速查。

High-level map of the shared GUI layer. App-specific detail lives in each app's
own README under `app/<name>/`. The common layer includes `event_bus`,
`plotting`, `session` and `widgets`. Only measure uses `remote` to serve RPCs.

## Source catalogs (`catalog_loader.py`)

`SourceCatalogLoader[CatalogT]` 共用 bounded prepare/load、namespace inventory、preserved/fixed source 與 restart 契約。App 注入零參數 typed builder，負責 catalog validation 和發布；loader 不認識 measure Registry 或具體 workflow。SourcePackage、PreparedCatalogReload 與 CatalogReloadError 位於同一 shared owner。Measure 使用 registration adapter，workflows 使用 typed callable/form/panel pairing。Import 並非任意 Python 副作用交易；fixed-source integrity 失敗要求重啟。App 仍擁有 active admission、draft recovery 與呈現政策（ADR-0067）。

## Owner-loop execution (`session/adapters/`)

[ADR-0088〈OwnerScheduler port〉](../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)定義 State owner 與背景終局的投遞接縫。Qt 使用 queued signal 與 QThread／QThreadPool；headless 使用 `ThreadPoolBackgroundExecutor` 與須由 owner pump 的 `ManualOwnerScheduler`。Headless `quiesce()` 是 terminal close，會停止新工作並等待worker與owner delivery
ack。如果只剩等待 owner 處理的 queued delivery，owner 呼叫 headless `quiesce()` 會回 `False`，應先 pump 再重試。其他返回條件見 [headless executor 的 `quiesce()`](session/adapters/thread_pool_background.py)。Qt `quiesce()` 保持可重複 drain；terminal shutdown 先呼叫 `stop_accepting()`，再取消與 drain。
關閉入口後兩個executor的`submit`都立即拋`BackgroundAdmissionClosedError`，不排worker或callback。
Session services只依賴`submit` port，不持有另一份admission狀態。

## Remote response delivery (`remote/`)

Shared framing 的 request/response 上限為 8 MiB UTF-8 bytes，不含換行。
仍採單則 NDJSON 訊息，不分批；完整 context read 失敗不回部分資料。
Per-client writer 在 socket backpressure 時保存尚未送出的 byte cursor，等待可寫後接續；
不重送整則訊息，停止或斷線會退出等待並釋放連線。
每個 client 的待送預算為16 MiB，包含 queue 與 writer 持有的完整 encoded frame；
完成交付才釋放預算，超出則中止該連線，IO owner 清空 queue 並釋放 app context。
Shared endpoint 無法編碼 RPC 回覆時送有界的 `internal` error，reason 為
`response_encoding_failed`。Handler 可能已執行，caller 不可因回覆失敗而盲目重送 mutation。
若 correlated fallback 仍無法編碼，或 reply queue 拒收，就中止該連線，交 IO owner
釋放其 app context。Push 的 drop policy 不變；shared transport 不解讀 method、guard 或 operation。

## Resource version lifecycle

資源版本在何時推進，見 [ADR-0088〈資源版本表〉](../../../docs/adr/0088-gui-state-owner-and-versions.md#資源版本表)。`VersionTable.retire(key)` makes an absent resource read
as 0 while retaining its last counter. Same-key recreation advances beyond that
counter, so owner projections can distinguish replacements after name reuse.
`drop(key)` forgets only the exact key, even if its counter is retired.
`drop_prefix(prefix)` forgets every live or retired counter whose key starts with
that literal prefix. To clear a group, drop the exact group key and use a prefix
ending in the separator for its children. Later bumps restart at 1. Owners choose whether replacement history must survive name reuse.
History lasts only for the table lifetime.

## Control identity

Measure injects its application-owned `ControlIdentity` into both shared
remote dispatch and its Qt views. Business RPCs require holder unless explicitly readonly.
The owner loop checks current authority before domain effects. Reads provide
current data, not per-connection version baselines. Authentication, domain busy,
result provenance and operation lifetimes remain separate checks.

The main window alone observes control identity. Its `set_writable` updates
write controls and pushes availability into existing and new tabs/views. Domain
busy/valid gates and pure viewing remain separate. Local modal dialogs refuse
owner acquisition with `local_busy` and "Local 使用中" on the Qt owner turn.
Choosers use non-native presentation so Qt can detect them. Dialogs do not
subscribe to authority or recheck holder after choices. Measure Entry, SoC,
Inspect, Devices, ARB Waveforms and Predictor receive read-only state on open
and on control transfers. Local restores editing without overriding busy/valid
gates. See [Measure Qt views](app/measure/ui/README.md) for Predictor's viewing and edit controls.
Only Measure experiment, embedded workflow and device Stop reclaim
locked Local before requesting cancellation. Main windows dispose their own
watch on final teardown; domain sessions and background drains retain their
existing lifetimes. See [ADR-0070](../../../docs/adr/0070-control-identity.md).

## Remote parameter declarations

`gui.remote.ParamSpec` owns optional string enum declarations, schema projection
and request membership validation. Callers without an enum keep their existing
required/null/default behavior. ARRAY declarations also own the schema element
kind. The default is string. Fit bounds can declare number, and path arrays
can declare string keys or integer indexes. The domain handler still validates
array elements. MCP preserves
scalar JSON types for GUI admission instead of converting malformed inputs.
Domain plugins supply their own authoritative choices; MCP does not maintain
another allowlist.

## Expected Errors (`expected_error.py`)

Caller-correctable failure使用Qt-free、remote-independent的nominal `ExpectedError`
seam。closed category只有`INVALID_INPUT`與`FAILED_PRECONDITION`；producer以concrete
exception或raise site明列分類，optional `reason_code`提供stable machine tag。普通
`RuntimeError`、provider/persistence/async terminal與invariant failures不自動opt in。
RuntimeError-compatible fixed leaves讓既有view/handler catches維持相容（ADR-0068）。
`gui.remote`的shared dispatch在main/off-main兩條路徑以同一translator投影nominal
`ExpectedError`；generic mapping保留message/reason且不攜帶structured data。direct
`RemoteError`仍供request coercion與domain-special payload使用，ordinary exception則保留
controller error與traceback。

## Form generator (`form_adapter/`)

`form_adapter` 是 Qt-free 前端框架，從 core cfg 與作者樹生成 `gui.form` 的 FormModel 並轉回 core cfg。各 app 與表單定義從它的公開 root import `Form`；它不依賴任何 app。細節見 [form_adapter README](form_adapter/README.md)。

## 共用表單與持久 Spec

`gui.form` 提供 Qt-free FormState、單層 describe、preview、result 與錯誤，`widgets/form` 的 FormEditor 顯示同一份 caller-owned state。Measure、Library／Inspect、writeback 與 workflows 共用這套工具，宿主各自決定 lifetime、capture 與提交時機。跨宿主契約見 ADR-0079；Measure 表單、Inspect 與寫回的宿主邊界見 ADR-0065、ADR-0089、ADR-0008。

`gui.form_adapter` 集中 core cfg／持久 Spec 的生成與轉換。FieldMeta 的呈現資訊、合併的 None／keys／Inline 選項與屏蔽欄位政策都由生成器處理。Library 寫入直接提交 ModuleSpec／WaveformSpec，保留 child key，不先展開 runtime cfg。表單 expression 使用固定 env，Library 保存求得的數字。

Complex 表示轉換直接使用 `core.complex_codec`。Measure 的來源 provenance 與 precondition 型別由 `app/measure/services/form_contracts.py` 擁有，remote 錯誤轉譯由 `app/measure/remote/form_errors.py` 擁有。編輯入口由 `gui.form`、`gui.form_adapter` 與 `widgets/form` 提供。

## Process runtime (`runtime.py`)

Rendering 初始化在 mathtext prewarm 之前，以 `matplotlib.style.use` 套用
[共用樣式](../plotting/README.md#預設外觀)。後續新圖使用共用字級、格線與 tight layout。
這一步不切換 backend，也不登記 pyplot figure。App 或作者在初始化後，以原生
Matplotlib 呼叫參數或 `plt.style.context(...)` 覆寫外觀。

`gui.runtime` owns process-level startup mechanics for launchable GUI apps:
logging, `QApplication` creation, rendering initialization, shared plot-host
lifecycle, remote-control option construction, adapter start/stop, and integer
exit-code handling. Apps expose a fixed `GuiRuntimeBehavior.spec` class variable
for static process contract and implement `assemble(control)` for app-local
controller/window/adapter wiring. Launch-time CLI values stay in
`GuiLaunchOptions` and behavior constructor arguments. App modules expose
behavior classes. Repo-root `apps.measure`, `apps.fluxdep` and `apps.dispersive`
provide `main(argv)` composition roots.
`scripts/app/run_*_gui.py` are user-facing thin shells that delegate to them.

三個根各從 `zcu_lab.assembly.lab_definitions()` 取得 frozen lab 描述，並以
`functools.partial` 綁定 behavior 的明確參數。
`launch_gui_runtime(spec, options, *, behavior_factory, logging_namespaces)`
先初始化 logging，再呼叫 zero-arg factory，讓註冊與建構失敗寫入 session log。
根直接傳入 lab 的 `logging_namespaces` tuple，不新增 logging Protocol。
Measure、fluxdep、dispersive behavior 各依自己 package 的最小 Protocol 消費 lab。
具體 dataclass 留在 lab，framework 不 import lab；measure MCP 也不為共用型別新增 GUI import。
欄位與 Protocol owner 見 [ADR-0072](../../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

After app teardown, the runtime logs the remaining Python threads and appends
a `GUI exit watchdog armed` header to the session log. If the process has not
exited after 5 seconds, all Python thread stacks appear at the end of that same
log, including waits during interpreter finalization. Send the session log to
the developers when reporting a slow exit. With file logging disabled, the
header and stacks go to stderr. Normal exit adds the header without stacks.

`GuiAssembly.exit_without_finalizers` is optional. After the event loop and
`behavior.close` finish, the runtime calls this nonblocking query if provided.
Only an app that lets the user explicitly abandon live work should return true.
The runtime then shuts down logging and exits using the event-loop exit code,
without running Python finalizers or waiting for Qt worker destruction. With no
query or a false result, the runtime returns the code to the caller as usual.

只有 measure 的 runtime spec 宣告控制 port。Fluxdep 與 dispersive 不開啟
控制 socket；若程式呼叫者仍要求 port、token 或對外連線，runtime 會拋出
`ValueError`。共用 `gui.remote` 擁有傳輸與 dispatch，measure 擁有 RPC handlers，
`gui.session` 擁有量測 session 機制。Measure 在同一 session 承載 workflow 與 experiment tabs。
Behavior 讀取 lab 的 `workflow_attachments`，`WorkflowControlFacet` 擁有 headless drafts 與 native run routing。
Qt panes 與 remote commands 使用同一 facet。關閉 workflow tab 不 drain session，也不斷開硬體。

三個 launcher 都用 `gui.launcher.add_runtime_cli_options` 加入 logging 旗標。
Measure 另外用 `add_control_cli_options` 加入控制旗標。
`runtime_options_from_args` 將 parser 結果轉成 `GuiLaunchOptions`。
`app.analysis_project` 擁有 `AnalysisSelection`，以
`project_root`、`entry`、`component` 保存尚未開啟的選擇。
其 `launcher.analysis_selection_from_args` 只轉換 CLI，不讀檔或註冊 components。
Fluxdep／dispersive behavior 先註冊 lab components，再呼叫 `AnalysisTarget.open(selection)`。
未選 entry 時不開 target，只有 component 沒有 entry 時報錯。註冊與開啟失敗原樣傳遞。
Shared `gui.launcher` 在 module import 時不載入 Qt、matplotlib 或 app modules。
Runtime 等到 QApplication 建立後才初始化 explicit plot host、shutdown callback 與 mathtext。
它不選擇 process-wide Matplotlib backend。
Runtime 掛在共用 `QApplication.aboutToQuit` 上的 shutdown callback 由本次啟動的 `LifetimeScope` 持有，
`behavior.close` 完成後在 finally 解除；外部對同一 app 的其他訂閱不受影響。
Production 退出時 plotting 的 shutting-down 旗標設為 True 後保留，讓 interpreter finalization 期間的 canvas removal 不再派送；
只有共用同一 `QApplication` 的測試由 runtime 測試 fixture 經公開 getter／setter 把旗標還原到進入前的值。

When runtime gets or creates the `QApplication`, it calls
`gui.widgets.selectable_text.install_selectable_message_boxes(app)`. The call
installs one idempotent application event filter. Every `QMessageBox` shown in
the process then lets users select its main text, informative text and detailed
text with the mouse or keyboard. Call sites keep using plain `QMessageBox`; all
three launchers get the filter because runtime is their only `QApplication`
factory.

A `QLabel` that shows a data value (device address, name, path, computed value,
status or error message) calls `make_label_selectable(label)` from the same
module, so users can select and copy it with the mouse. Labels for field names,
hints, placeholders and decoration stay unselectable.

## Entry selection

Measure 的 shared EntryDialog 使用 `ProjectSettingsService` 開啟或建立 Result Entry，
再透過 ContextService 選取或建立 Working Point。Entry discovery 由 resources owner
列出含 parameters.yaml 的條目，普通查詢重用 cache，明確 refresh 才重讀。開啟 entry
不自選 point，不連硬體，也不從 chip／qubit／resonator 名稱推導路徑。

Fluxdep／dispersive 的 `AnalysisEntry`、`AnalysisTarget`、`EntryDialog`、
與 entry CLI 由 [`app.analysis_project`](app/analysis_project/README.md)
擁有。它開啟既有 entry，從 global 選 fluxonium component，不使用 chip／qubit
兩級目錄或 params.json。分析 app 不執行 Database Save。
Measure 的 entry binding 仍由 session 擁有。共用 GUI 不依賴此分析 owner。

## Shared session dialogs (`session/ui/`)

`EntryDialog`、`InspectDialog`、`ArbWaveformDialog`、`DeviceDialog` 與
`PredictorDialog` 由 shared session UI 擁有，依賴各 domain 的窄 control facet。
`session/ui/alias_panel.py` 的 AliasPanel 是共用 Inspect 的 Aliases 頁，編輯元件與 device
共用的有序 alias 表；沒有獨立的 Aliases 對話框或入口。
Apply 要求已開啟 entry，先驗表，再由 entry owner 原子保存所選 Destination 的 `aliases.yaml`，成功後才安裝 memory 並發布 fact。
空表也會保存。失敗保留舊表、舊檔與 draft。切 point 載入該 point 的表，缺檔就是空表，不回退 global 或 caller preset。
Inspect 的 clean draft 隨切換換表。Dirty draft 固定來源 entry／point，跨 target 拒絕 Apply；Revert 載入所選 Destination 的表。
未存 draft 在關閉 Inspect 時走 Save／Discard／Cancel。
App 保留 dialog lifecycle 與呈現政策，shared dialog 不反向 import app。

## Dialog presentation and lifetime

Hosts choose dialog presentation separately from lifetime. Measure named windows
use NonModal plus `show()`; `open()` remains window-modal and is not a synonym
for non-modal. The owner retains dialogs until accepted/finished cleanup.
Short-lived modal choices may use a nested event loop, including measure's
single RunLoadDialog interaction. Measure exception reports retain a non-modal
message box with traceback. Modal owner admission protects Local
input, including file choosers and confirmations, without dialog control wiring.

RunLoadDialog discards further input on finished. MainWindow rejects it before
teardown, and a late file chooser cannot accept a new selection. Persistent
dialogs that hide and reopen keep their existing owner lifetime.

Short-lived modal confirmations and text prompts are the
deliberate exception. A synchronous `QMessageBox.question` / `.warning` /
`.critical` or `QInputDialog.getText` may block: it is raised by a direct,
synchronous user action while no operation is in flight, carries no
long-running flow, and never marshals a worker result back to the main
thread. Its nested modal loop still services the control socket's queued
notifier, so it neither stalls startup nor deadlocks cross-thread
marshalling. The `open()` rule still governs every dialog that hosts a
long-running flow or can surface while an operation is running.

Widgets that need information messages, warnings, critical errors,
confirmations, or explicit destructive confirmations receive the shared
`DialogPresenter` port. Production uses `QtDialogPresenter`; when a
`DialogRefStore` is supplied, information, warning, and critical boxes stay
non-blocking and retained through the shared lifecycle helper, but remain
window-modal by default. Measure explicitly selects non-modal notifications;
confirmation policy is unchanged. Close paths or operation-running prompts use callback-style `confirm_async` /
`destructive_confirm`, so the Qt event loop keeps pumping while the decision is
pending. `destructive_confirm` takes a `DestructiveConfirmation` with the title,
message, action label, safe-alternative label and default choice; the parent and
decision callback remain explicit inputs. Tests inject a recording presenter
instead of monkeypatching `QMessageBox`, so dialog decisions are scripted at the
object boundary.

Non-modal dialogs shown with `show()` use the shared dialog lifecycle helper,
or an equivalent named registry when remote screenshot/list semantics require
stable names. Either path keeps a Python reference until `finished` / `destroyed`
cleanup runs.

## 共用 Qt Form editor

`widgets/form` 擁有 FormEditor 與 `value_widgets.py` 的共用 scalar 控制項 helpers，analysis forms 也使用這些 helpers。Editor 透過 `FormState.describe(path, env)` 讀取單層 description，首次展開才查下一層。Editor 讀取 preview 與 errors，不求值、不複製 Library，也不擁有 Apply。

文字在 Enter 或失去焦點時提交，未解析文字留在 view，宿主提交前檢查 local_parse_errors。唯讀時仍能複製文字、折疊與捲動。選項與 Expression 的呈現、訂閱生命週期見 [FormEditor README](widgets/form/README.md)。

## Callback lifetime (`lifetime.py`)

`LifetimeScope` groups a view's callbacks and borrowed resources. `callback(fn)`
returns a no-op after retirement. `connect(signal, fn)` also registers the Qt
connection's disconnection and preserves Qt's trailing-argument adaptation.
`install_event_filter(watched, callback)` forwards events through a Qt proxy and
removes it on close. The proxy also ignores virtual calls during cyclic GC after
Python attributes have been cleared. QObject bound slots use weak receivers.
Owners register unsubscribers, timer stops, event-filter removal and matplotlib
cid disconnections as acquired. `close()` first retires callbacks, then releases
resources in reverse order. The first cleanup failure propagates; unfinished
items remain for retry and completed items do not run again.

Owners obtain domain close permission before retiring a view, and delete Qt
children only after close succeeds. Child rows and replaceable editors have
separate scopes. A scope neither owns the session nor drains background work.
The optional Qt owner guard handles externally deleted C++ objects, but does
not replace explicit cleanup. Form state subscriptions retain their weak-view
boundary so a long-lived state does not keep a deleted widget alive.
See ADR-0067 and `docs/code-quality.md` for the callback registration rule.

## EventBus Lifecycle

`BaseEventBus` stays Qt-free and payload-type keyed. `subscribe()` returns an
idempotent cleanup handle, and long-lived windows / bridges group those handles
so close/stop tears down callbacks explicitly. Event delivery rules are
unchanged: callbacks for the concrete payload type run in order, and one
subscriber raising is logged without aborting later subscribers.
Every emit also receives a process-wide monotonic `EventMeta(seq, origin)` stamp.
Legacy `subscribe()` callbacks still receive only the payload; attribution-aware
boundaries use `subscribe_with_meta()`. The per-bus origin is a nested
`ContextVar` defaulting to `user`, but it does not cross worker threads:
`OperationHandles` captures the origin at creation and `OperationRunner` restores
it with the string operation id around terminal delivery. Remote dispatch declares
an opaque per-connection `agent` origin; persistence restore declares `system`.
Remote clients observe snapshots and bounded operation waits instead of EventBus
subscriptions. Controller diagnostics retain their independent two-field
`event` / `payload` envelope, per-client queues and backpressure. RPC attribution
still uses the app EventBus; no remote business-event serializers are installed.

Views hold render caches only and never apply optimistic domain updates. Pending
state is broadcast by core so every attached view renders the same authoritative
state.

## Logging

`gui.runtime.launch_gui_runtime` 將 `zcu_tools.gui`、app spec 的
`logging_extra_namespaces` 與組合根傳入的 lab `logging_namespaces` 交給
[`utils.logging_setup.setup_session_logging`](../utils/README.md#session-logging) 收錄 DEBUG 以上訊息。
GUI launcher 預設使用 `gui` 群組，寫入 `<repo>/logs/gui/<app>/`。
檔案層級、保留規則與顯式路徑的優先順序由共用 helper 定義。

建立 operation、提交背景工作等高頻事件使用 DEBUG。
Operation 結束、裝置連線結果、保存或還原、寫回套用等生命週期事件使用 INFO。
失敗使用 WARNING 或 ERROR。

Measure GUI 的 exception hook 以 ERROR 記錄未處理的主執行緒例外及其 traceback，
再呈現例外並委派給原有 hook。`KeyboardInterrupt` 不記錄也不呈現。

## Qt Typing Invariants

Qt override signatures must match the binding stubs exactly, including nullable
event parameters and stub parameter names. `closeEvent` implementations use
`a0: QCloseEvent | None`; `eventFilter` implementations use
`a0: QObject | None, a1: QEvent | None` and immediately delegate nullable inputs
to `super()`.

Qt table header accessors are treated as optional by the stubs. Code that
configures `horizontalHeader()` must assert the header is not `None` before
calling resize APIs; the assert records the widget invariant and keeps the
runtime failure explicit if a binding ever violates it.
