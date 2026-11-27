---
date: 2026-11-27
status: active
superseded_by: null
related:
  - ../../tests/README.md#測試進程的-qapplication-所有權
  - ../../tests/_qt_process.py
  - ../../tests/test_pytest_qt.py
  - 2026-11-17-gui-teardown-visible-window-guard.md
  - 2026-10-16-agent-ui-e2e.md
basis:
  repo_commit: d5606b64599e1accd215af956436e2a7d9febb91
  delivery_commits:
    - ff2e93c1cada9ddc4c145b157af956c7e43f28e4
    - 1c86777ffcc2bb2be768e072ec169e14b629a0b5
  external_sources:
    - Qt 6 QApplication documentation
    - PyQt6 6.11.0 source
    - pytest-qt 4.5.0
    - napari 0.6.6
---

# 測試進程的 QApplication 所有權與 Qt 進程守衛

## 結論

2026-11-27，使用者選了單一 app 所有者加三項檢查的方案，由 pytest-qt 的 `qapp` 按需提供 app，持有到進程結束。巢狀 pytest session 沿用同一個 app。測試若要驗證 app 的建立、退出或析構，就在子進程做。pytest-qt 的例外捕獲保留預設開啟。本次不改 `qt_log_level_fail`。決策只約束測試，寫在 [tests README](../../tests/README.md#測試進程的-qapplication-所有權)，沒有另寫 ADR。

[Qt 進程守衛](../../tests/_qt_process.py)在 pytest 載入 plugin 時強制 `offscreen` 平台與 `generic` theme。它持有觀察到的 `QApplication`，即使是產品 runtime 先建立的 app。測試 teardown 後，守衛檢查 app 身份未變、沒有非 `QApplication` 的 app，以及 C++ 擁有的 child 被刪除後其 wrapper 仍會失效。有 app 時檢查 `QScrollArea` 的 viewport；沒有 app 時檢查 `QStringListModel` 建立並擁有的 MIME data，不需要 event dispatcher。後者能在第一個 Qt 測試已把 app 建立又析構的情況下報錯。

守衛把違規加在肇事測試的 teardown report，不從 report hook 拋例外。進程已有非 `QApplication` 的 app 時，守衛讓 `qapp` 在 fixture setup 失敗，避免測試用它建立 widget。同進程後續宣告 `qapp` 依賴的測試在 fixture 執行前收到 setup error，訊息列出原肇事測試的 nodeid 與違規。非 Qt 測試繼續執行。[回歸測試](../../tests/test_pytest_qt.py)在獨立 pytest 進程核對這些報告，也確認巢狀 GUI session 結束後 app 身份不變，wrapper 仍會失效。

## 問題

完整非模擬選集 `-n 4 --dist=worksteal -m "not sim"` 偶爾有一個 xdist worker 因 SIGSEGV 終止，沒有 Python traceback。崩潰點分散在 fluxdep fit stages 的 `setEnabled`、measure control identity 和 session inspect dialog 的 `findChild`。前兩處各有一條 backlog 回報。崩潰的測試並沒有建立或析構 app。

調查基準為 main `d5606b645`。當時 [`tests/test_gui_window_guard.py`](../../tests/test_gui_window_guard.py)透過 `pytester.runpytest_inprocess` 執行巢狀 pytest，並複製 GUI conftest 自行定義的 `qapp`。當 worker 還沒有 `QApplication`，巢狀 session 會建立它，並在 session 結束時析構它。Worksteal 當時把檔案排在最後一塊，該塊沒有 `tests/gui` 的案例。這個 worker 後來偷到 fluxdep UI 測試才崩潰。

PyQt6 6.11.0 的 `QApplication` 和 `QGuiApplication` 析構會呼叫 `pyqt6_cleanup_qobjects()`，將 `PyQtMonitor::enabled` 永久設成 `false`。裸 `QCoreApplication` 析構也有同樣效果，探針確認了這條路徑。此後 Qt 刪除 C++ 建立的物件時，不再把相應的 Python wrapper 標記為失效。若過期 wrapper 還活著，sip 遇到新物件重用同一個位址，或重用偏移 16 bytes 的 `QPaintDevice` 別名位址，就可能回傳舊 wrapper。觀察到的崩潰在 `objectName` 內的 `findChild` 或 `selector.quiesce` 內的 `setEnabled`，兩者都存取了已釋放的記憶體。

調查在 `d5606b645` 取得三項證據：

- gdb 讀取 4 份 SIGSEGV core，PID 為 2366360、2848150、106210、4109726。4 份的 `PyQtMonitor::enabled` 都是 `0`，對應 worker 都載入過 `test_gui_window_guard.py`。同輪中 monitor 仍工作的 worker 沒有崩潰。
- 在新進程先跑 `test_gui_window_guard.py` 再跑 GUI 測試，monitor 功能探針回傳 `False`。新進程只跑 GUI 測試時回傳 `True`。
- 完整非模擬選集加 monitor 探針，單輪耗時 438 s，17985 passed，1 個 worker 因 SIGSEGV 終止。該 core 的 monitor 同樣為 `0`。

產品的 standalone 入口在 `run_gui_runtime` 返回後結束進程，不會在同一個進程重建 app。本次沒有改產品 runtime。

## 考慮過的選項與比較

| 選項 | 行為與取捨 |
| --- | --- |
| A 完整版 | 用單一所有者維持 app 生命週期。守衛檢查 app 身份、非 `QApplication` 的 app 與 wrapper 失效機制。最後一項也能抓到沒有留下 app 的違規。採用。 |
| A 精簡版 | 保留單一所有者，只檢查 app 身份。若析構發生在守衛記下 app 身份之前，或析構的是另一種 Qt application，身份檢查不一定看得出 monitor 已停用。 |
| 自建所有者 | Repo 可以持有唯一 app，修正巢狀 session 的問題。不引入依賴，但 Qt 例外捕獲仍要自行維護。 |
| pytest-qt 擔任所有者 | `qapp` 用 session fixture 提供 app，模組全域持有建立的實例，session 結束不析構。例外捕獲預設開啟。與 A 完整版合併採用，repo 的 plugin 仍負責守衛與強制 headless。 |

使用者先對 A 方案回覆「好，看起来不错。」同日對 pytest-qt、例外捕獲與記錄位置回覆「好，我采用你的建议」。對後續的 setup 阻擋、無 app 探針、外部 app 接管、強制 headless 與保留產品鉤子還原，回覆「都采用建议。」三次回覆都在 2026-11-27。

### 先例與立場

- 遵循 [Qt 6 的 `QApplication` 文件](https://doc.qt.io/qt-6/qapplication.html)。使用 Qt widgets 的 GUI 應用程式恰有一個 `QApplication`，與視窗數無關。
- 遵循 [pytest-qt 4.5.0 的 `qapp`](https://pytest-qt.readthedocs.io/en/4.5.0/_modules/pytestqt/plugin.html) 與 [Qt 例外捕獲預設](https://pytest-qt.readthedocs.io/en/4.5.0/virtual_methods.html)。它把 app 放在模組全域，理由是同一進程不能析構後再建；Qt 虛擬方法的未處理例外由 pytest 回報。
- 遵循 [napari 0.6.6 的 `strict_qt`](https://napari.org/0.6.6/_modules/napari/utils/_testsupport.html) 把 Qt 清理問題算到當前測試的做法。napari 的 `strict_qt='raise'` 會在測試洩漏 top-level widget 時報錯。我們的可見視窗 guard 檢查視窗殘留，Qt 進程守衛則檢查 app 與 wrapper 失效機制。
- 遵循 [GUI 可見視窗 guard](2026-11-17-gui-teardown-visible-window-guard.md) 的報告方式，在 teardown report 回報違規，保留原有 teardown 錯誤。測試仍依 [Qt owner-loop 規則](../../tests/README.md#qt-owner-loop-等待)用 `qt_until` 等待，並以 `ComponentDriver` 操作元件。沒有換成 pytest-qt 的等待或輸入介面。
- 區別 [2026-10-16 的元件驅動 UI 討論](2026-10-16-agent-ui-e2e.md)。它寫「Repo 沒有 pytest-qt」，是當時的現況，沒有否決依賴。本次是為了 app 所有權與例外捕獲引入它。

### 例外捕獲試跑

在 `d5606b645` 加 pytest-qt 4.5.0 與 pytest 9.0.3，不改測試。完整非模擬選集 `-n 4 --dist=worksteal -m "not sim"` 分別關閉與開啟捕獲，各跑一輪，兩輪同時執行。排除偽造 app instance 的巢狀案例後，兩輪均為 17985 passed、19 skipped、8 errors。8 個 errors 來自同一個 writeback edit-dialog fixture。Dialog 在測試內排程刪除，pytest-qt 在 call 後處理事件，fixture teardown 又對已刪除的 dialog 呼叫 `close()`。捕獲開啟沒有增加失敗。未排除偽造 instance 的案例時，在相同 commit、版本與選集下也各跑一輪。pytest-qt hook 拋例外，破壞 pytest 的 setup 狀態。捕獲關閉時有 20377 份 error report，開啟時有 20463 份。計數包含 setup 與 teardown 報告，不是測試數。

提案曾把 9 個檔案裡的 `sys.excepthook` 還原誤稱為手動替換，並建議刪除。那些程式碼還原的是產品組裝經 [`install_global_exception_hook()`](../../lib/zcu_tools/gui/app/measure/utils/error_handler.py) 安裝的鉤子。產品鉤子會呼叫先前的鉤子，因此仍把例外交給 pytest-qt 捕獲。這些還原保留，避免測試把會顯示對話框的鉤子留給後續案例。

## 被否決的選項與理由

- 只用 A 精簡版。它無法用 app 身份查出 `QGuiApplication`／`QCoreApplication` 析構或其他路徑造成的 monitor 停用。
- 自建所有者。這也能修復本次崩潰，但 repo 仍要維護 Qt 例外捕獲等測試執行期行為。
- 在 worker 啟動時就建立 `QApplication`。Matplotlib 的 `_get_running_interactive_framework()` 會因此回傳 `"qt"`，`_exception_printer` 只列印 callback 例外，不再向 caller 拋出。這會改變還沒用到 Qt 的測試語意。
- 全域關閉 Qt 例外捕獲。PyQt6 在 `sys.excepthook` 仍是預設值時會對 slot 的未處理例外呼叫 `qFatal()`，worker 會 abort 而沒有 pytest traceback。
- 用 `setdefault` 設 headless，或提供 opt-out。調查腳本曾沿用使用者的 `QT_QPA_PLATFORM=wayland`，在桌面閃出視窗。
- 把守衛觀察到的外部 app 一律判成違規。辨識建立者需要讀 pytest-qt 的私有狀態。若守衛接管並持有 app，就不需要依建立者分流。
- 只讓肇事測試失敗、讓同 worker 的所有後續測試失敗，或退出 worker。第一種讓之後的 Qt 測試繼續用已破壞的進程；後兩種遮住了不依賴 Qt 的結果。採用按 `qapp` 依賴阻擋 setup。

## 留下的問題

- 循環垃圾會延長過期 wrapper 的留存。當時在 `d5606b645` 的調查中，Matplotlib mathtext 的 pyparsing 例外、traceback 與 frame 形成循環，留住一次 `allWidgets()` 快照的 978 個 wrapper。`ExpTabWidget._mount_figure_area` 的 lambda 循環也會留住 wrapper。Python 3.13 較少執行 full GC。本次未更改這些循環、`LiveWidgetSnapshot` 的留存或測試的 GC 策略。
- Python slot 若接收 `destroyed(QObject*)` 的參數，PyQt 會為正在析構的 widget 建立不會失效的 wrapper。探針在 slot 留住該 wrapper 時看到了問題；本次沒有處理這條路徑。
- `qt_log_level_fail` 未設定。本次只採用例外捕獲預設，Qt 訊息捕獲與失敗等級另案決定。
- `FigureCanvasQTAgg` 已刪除的 traceback 在引入 pytest-qt 前就出現，已另列 backlog。Matplotlib 的 `_draw_idle` 會列印例外。pytest-qt 在 pytest 輸出捕獲範圍外呼叫階段結束後的 `processEvents()`，讓同樣的 traceback 直接出現在終端機。本次未修正 Matplotlib callback 或 canvas 的生命週期。

## 依據

- 調查基準為 `d5606b645`。原始工作檔未入庫，包括 core dump、探針腳本與 log；必要的觀測結果記在本文。
- PyQt6 6.11.0 原始碼的 `qpy/QtCore/qpycore_public_api.cpp` 定義 `pyqt6_cleanup_qobjects()`；`sip/QtWidgets/qapplication.sip` 記載 `QApplication` 析構時呼叫它。外部做法見上面的 Qt 6、pytest-qt 4.5.0 與 napari 0.6.6 來源。
- `ff2e93c1c` 採用 pytest-qt 所有權後，完整非模擬選集 `-n 4 --dist=worksteal -m "not sim"` 單輪為 17986 passed、19 skipped，例外捕獲開啟。`1c86777ff` 加入守衛後，以同一選集再跑一輪，守衛與例外捕獲開啟，234.10 s，17997 passed、19 skipped。單輪結果不估算偶發崩潰率。
- 在 main `d5606b645` 跑完整非模擬選集 `-n 4 --dist=worksteal -m "not sim"`，有無 `-rP` 各一輪。不加 `-rP` 時，終端機未出現 `FigureCanvasQTAgg` 已刪除的 traceback，17986 passed。加 `-rP` 時出現 4 份，全在通過的 `test_search_button_commits_before_rendering[submit]` 和 `test_standalone_envelope_editor` 的捕獲輸出內。該輪的 `gw3` 在 `tests/gui/app/fluxdep/ui/test_fit_stages.py::test_holder_edit_opens_a_session_and_leaving_filter_keeps_its_draft` 崩潰，328.63 s，1 failed、17986 passed。
- 落地審查在候選 commit `aa5f767a1` 以同一選集跑一輪。守衛與例外捕獲開啟，409.46 s，17997 passed、19 skipped，沒有 worker 崩潰。
- 在 `1c86777ff` 以合成測試迴圈量守衛，有 app 時每次 13.31 µs，無 app 時 4.80 µs。兩個數字各為 5 輪平均值的中位數，每輪 20000 次。
