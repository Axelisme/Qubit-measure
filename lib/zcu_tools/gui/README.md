**讀者：** framework-dev。查共用 GUI 的啟動、owner 投遞與生命週期，找到 app 或子模組的接縫。

# `zcu_tools.gui`

| 要找的規則 | 入口 |
| --- | --- |
| 個別 GUI 的命令、裝配及資料 | [GUI applications](app/README.md) |
| 量測 session 的文件、裝置及 operation | [Session](session/README.md) |
| 共用輸入、畫布及互動 | [Form](form/README.md)、[Qt plotting](plotting/README.md) 與 [Interactive Session](interactive/README.md) |

只需產生或保存 Figure 時，直接用 [plotting](../plotting/README.md)，不用建立 GUI app。

## Source catalogs (`catalog_loader.py`)

以 [`SourceCatalogLoader`](catalog_loader.py) 和零參數的 typed builder 準備、載入及保存有界 namespace 的 inventory。Fixed-source integrity 失敗要重啟；import 不能回滾任意 Python 副作用。[ADR-0067〈Source catalog reload〉](../../../docs/adr/0067-gui-application.md#source-catalog-reload)定義 app 的驗證、發布及 draft recovery 分工。

## Owner-loop execution (`session/adapters/`)

按 [ADR-0088〈OwnerScheduler port〉](../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)交付背景終局。Qt 背景執行器以自己的 queued signals 投遞。一般 Qt owner scheduling 用 [`QtOwnerScheduler`](session/adapters/qt_owner_scheduler.py)；沒有 Qt event loop 的 owner 用須由 owner pump 的 [`ManualOwnerScheduler`](session/adapters/manual_owner_scheduler.py)。背景執行器將 `Exception` 或 `KeyboardInterrupt` 交回 owner，不將例外自動當取消。

[`BackgroundRunner.quiesce()`](session/adapters/qt_background.py) 在 owner 執行緒等待 worker 與終局投遞完成，可重複呼叫，不停止接收新工作。Terminal shutdown 先 `stop_accepting()` 再取消和 drain。停止接收後，`submit` 立即拋 `BackgroundAdmissionClosedError`，不排 worker 或 callback。Session services 借 `submit` port，不維護第二份 admission 狀態。

## Remote response delivery (`remote/`)

[共用 NDJSON transport〈回覆與連線〉](remote/README.md#回覆與連線)說明 frame、每條連線的待送預算與回覆失敗。

## Resource version lifecycle

[ADR-0088〈資源版本表〉](../../../docs/adr/0088-gui-state-owner-and-versions.md#資源版本表)定義版本推進及移除裝置時的清理分工。[`VersionTable`](version_table.py) 的 `retire(key)` 使讀值為 0，但同 key 重建後從原計數往上加。`drop(key)` 忘掉確切 key（含退休計數）；`drop_prefix(prefix)` 忘掉匹配的 live 或 retired keys。清一組時分別清根 key 與帶分隔符的 prefix，避免清到近似名稱。忘掉後下一次 bump 從 1 開始。歷史僅存於同一 table 的生命週期。

## Control identity

[ADR-0070〈RPC 與 GUI 寫入〉](../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)定義 holder、唯讀同步、modal 和 Stop；[Session UI](session/ui/README.md)列各共用視窗的本機唯讀操作。

## Remote parameter declarations

[共用 NDJSON transport〈參數驗證〉](remote/README.md#參數驗證)說明 `ParamSpec` 的 schema 宣告與 transport admission 的區別。

## Expected Errors (`expected_error.py`)

[`ExpectedError`](expected_error.py) 使用 `INVALID_INPUT` 或 `FAILED_PRECONDITION`，可帶穩定的 `reason_code`。通用投影保留 message 與 reason，沒有 structured data。兩類的選擇見該模組的 docstrings；[ADR-0068〈事件與錯誤〉](../../../docs/adr/0068-remote-transport.md#事件與錯誤)定義由誰分類，及何時由 handler 明示 `RemoteError`。

## 顯示時間 (`local_time.py`)

檔案、ledger、RPC 和 run ID 都用 UTC。畫面顯示已記錄的時間時，用 [`local_time`](local_time.py) 轉成這台電腦的當地時間。使用者 2026-12-30 裁定載入清單和 Results browser 顯示當地時間，長期有效。

## Form generator (`form_adapter/`)

[Form adapter](form_adapter/README.md)說明由輸入型別與持久 Spec 生成表單、轉回驗證值，以及如何選用 template、module 或 logical 操作。

## 共用表單與持久 Spec

[ADR-0079〈中立 Core 與單一安裝流程〉](../../../docs/adr/0079-form-field-transitions.md#中立-core-與單一安裝流程)分開 FormState、生成器、Qt 與宿主。[Form](form/README.md)說明原稿、describe、驗證與還原，[ADR-0089〈Library 與 Inspect〉](../../../docs/adr/0089-inspect-document-commit.md#library-與-inspect)說明持久 Spec 的直接提交。

## Process runtime (`runtime.py`)

從 [CLI 組合根](../../../apps/README.md#從-cli-組裝-app)接入 [`launch_gui_runtime`](runtime.py)；docstring 列固定 spec、選項、factory 和 logging 的呼叫契約。Behavior 的 `assemble(control)` 接 app-local window、controller 和 adapter。Runtime 管 QApplication、適配器啟停和退出碼。未宣告控制 port 的 spec 若收到 port、token 或對外連線選項，拒絕啟動。程序與 app 分工見 [ADR-0064](../../../docs/adr/0064-process-startup.md)及 [ADR-0072〈Lab 定義與組合根〉](../../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

[`gui.launcher`](launcher.py) 將 CLI 參數與 startup 選擇交給 runtime，不在 import 時載入 Qt、Matplotlib 或 app。Runtime 取得 QApplication 後，套用[共用圖樣式](../plotting/README.md#預設外觀)，再 prewarm mathtext，不切換 backend、不登記 pyplot Figure。退出 callback 由本次啟動的 `LifetimeScope` 持有，`behavior.close` 返回或拋錯後解除，不移除其他訂閱。Plotting 的 shutdown guard 保持到程序結束；共用 QApplication 的 runtime 測試由 fixture 經公開 `is_shutting_down()`／`set_shutting_down()` 還原旗標。

Runtime 安裝一個 application event filter，讓 `QMessageBox` 的主文字、補充與詳細資料可選取，不需換類別。顯示資料的 `QLabel` 用 [`make_label_selectable`](widgets/selectable_text.py)，欄位名、提示和裝飾不開放選取。

`behavior.close()` 和 scope 都關完後才 arm watchdog；若卡在清理中，不會有 watchdog 記錄。Teardown 後看 session log 中的 `GUI exit watchdog armed`。若 5 秒後程序仍未退出，Python thread stacks（含 interpreter finalization）會進同一 log。停用 file logging 時改到 stderr。回報慢退出時附這份 log。

視窗接受關閉後，若 [`GuiAssembly.exit_without_finalizers`](runtime.py) 表示不能等待在途的背景工作，runtime 先寫完 log，然後用 Qt 事件迴圈的退出碼直接結束程序，不析構仍可能使用的 Qt 物件。是否接受由 app 決定，見 [Fluxdep 的強制關窗](app/fluxdep/README.md#關窗)與 [Dispersive 的逾時處理](app/dispersive/README.md#gui-組裝與背景工作)。

其它退出路徑在 behavior 與 scope 都成功關閉後，趁 QApplication 還在時析構剩餘視窗，避免 Python reference cycle 延長 Qt 視窗生命。關閉失敗則將視窗留給 app 重試並傳出錯誤；成功拆除視窗也不吞掉原啟動錯誤。

## Entry selection

量測使用 [Session 的 entry/point 接縫](session/README.md#contextsession-environment-與-run-snapshot)。單機分析依路徑讀寫，只在 Export 時可選 [global 寫回目標](app/analysis_project/README.md#選填的寫回目標)，不建立量測 session。

## Shared session dialogs (`session/ui/`)

[Session UI〈Dialog owners〉](session/ui/README.md#dialog-owners)列 dialogs 使用的 ports、提交動作與唯讀邊界。[〈Inspect〉](session/ui/README.md#inspect)說明三頁的提交時機與 revision 處理。

## Dialog presentation and lifetime

Qt `show()` 搭 NonModal 才是非 modal；`open()` 是 window-modal，不能用來替代。用 [`dialog_lifecycle`](widgets/dialog_lifecycle.py) 或需要穩定名稱時由宿主 registry 保留 Python reference，到 `finished`／`destroyed` 再清理。可 hide 後重開的 dialog 仍由原 owner 管。Measure 具名窗的 view 見 [Measure Qt views](app/measure/ui/README.md#measure-qt-views)，可傳入 RPC 的名稱見 [Named dialogs](app/measure/remote/README.md#named-dialogs)。[`RunLoadDialog`](app/measure/ui/run_load_dialog.py) 的 docstring 另定單次載入的巢狀 loop、結束與晚回 chooser。

Widget 需提示或確認時收 [`DialogPresenter`](widgets/dialog_presenter.py)。有 `DialogRefStore` 時，提示、警告與錯誤框非阻塞而且保留 reference，預設仍是 window-modal。長流程或可與 operation 並行的 dialog 用非阻塞呈現。Close path 或已有 operation 的確認用 `confirm_async`／`destructive_confirm`。同步 `QMessageBox` 或 `QInputDialog` 只供宿主沒有 in-flight operation 時的直接短互動；Qt 的巢狀 loop 仍交付 owner 已排隊的回呼。不要讓同步 dialog 等 worker 才能關閉或顯示結果；等待背景結果的視窗用非阻塞入口，由 owner 回呼更新。測試可注入 presenter，不需修改 `QMessageBox`。

## 共用 Qt Form editor

[FormEditor](widgets/form/README.md)說明控件何時交出本地文字、怎麼顯示拒絕，及如何收回訂閱。

## Callback lifetime (`lifetime.py`)

用 [`LifetimeScope`](lifetime.py) 登記 callback、Qt connection、timer、event filter 或 Matplotlib cid。`callback` 在退休後是 no-op；`connect` 保留 Qt 的尾端參數配合，QObject method 用弱 receiver。`install_event_filter` 用可解除的 Qt proxy。兩者在 Python 端已由 GC 清除、C++ 物件仍在等 `deleteLater()` 時都不轉送。撤回及失敗重試的細節見 `close()` docstring。[ADR-0067〈GUI callback lifetime〉](../../../docs/adr/0067-gui-application.md#gui-callback-lifetime)規定換 view 和關閉的順序，[程式碼品質〈GUI 回呼與拆除〉](../../../docs/code-quality.md#gui-回呼與拆除)說明登記方法。

## EventBus Lifecycle

[`BaseEventBus`](event_bus.py) 不依賴 Qt，同一具體 payload type 的 subscriber 依序執行。個別 subscriber 失敗記 log，不停止後續 callback。`subscribe()` 回可重複清理的 handle；要取同程序遞增的 `EventMeta(seq, origin)` 時用 `subscribe_with_meta()`。每個 bus 的 origin 可巢狀，預設 user，不跨 worker thread；持久狀態還原用 system。Operation 在建立時捕捉 origin，交付終局暫時恢復並加入 operation ID。[ADR-0067〈Adapter capability 與事件〉](../../../docs/adr/0067-gui-application.md#adapter-capability-與事件)與 [ADR-0068〈事件與錯誤〉](../../../docs/adr/0068-remote-transport.md#事件與錯誤)區分程序內 facts、畫面投影和 socket 診斷，不要從 `SessionEvent` 推論有 wire 訂閱。

## Logging

`launch_gui_runtime` 收錄 `zcu_tools.gui`、spec 的 `logging_extra_namespaces` 和組合根傳入的 lab namespaces，最低 DEBUG。Launcher 的 GUI log 群組寫 `<repo>/logs/gui/<app>/`；路徑覆寫、層級與保留見 [`setup_session_logging`](../utils/README.md#session-logging)。高頻建立／提交用 DEBUG，operation 終局、裝置連線結果、保存、還原與 Apply 使用 INFO，失敗用 WARNING 或 ERROR。[Measure 的 exception hook](app/measure/utils/error_handler.py) 以 ERROR 記主執行緒未處理例外及 traceback，以保留 reference 的非阻塞訊息框呈現，並委派原 hook；`KeyboardInterrupt` 不記或呈現。

## Qt Typing Invariants

Qt overrides 用 binding stub 的 parameter names 和 nullable 型別。`closeEvent` 用 `a0: QCloseEvent | None`，`eventFilter` 用 `a0: QObject | None, a1: QEvent | None`；空參數先交 `super()`。呼叫 header 的 resize API 前，用 `assert header is not None` 明示 header 必須存在；不是略過沒有 header 的 resize。
