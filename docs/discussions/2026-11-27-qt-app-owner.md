---
date: 2026-11-27
status: active
superseded_by: null
related:
  - ../../tests/gui-lifecycle.md#測試進程的-qapplication-所有權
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

2026-11-27，使用者選擇每個測試進程由 pytest-qt 的 `qapp` 按需提供唯一的 `QApplication`，持有到進程結束，巢狀 pytest 也沿用它。要測 app 建立、退出或析構時用子進程。使用者同日選擇保留 pytest-qt 的預設例外捕獲，不設定 `qt_log_level_fail`，把裁定記在 [GUI 測試專題〈測試進程的 QApplication 所有權〉](../../tests/gui-lifecycle.md#測試進程的-qapplication-所有權)，不另寫 ADR 或改產品 runtime。

使用者也核准強制 headless、接管已存在的產品 app、在肇事測試的 teardown 回報並阻擋同進程後續宣告 `qapp` 的測試。守衛檢查 app 是否被換掉、是否出現非 `QApplication` 的 app，以及 C++ child 刪除後 Python wrapper 是否仍會失效。現行檢查、fixture setup 與報告規則見上面的測試契約。

## 為什麼巢狀 pytest 能弄壞後面的 GUI 測試

在 main `d5606b645`，完整非模擬選集 `-n 4 --dist=worksteal -m "not sim"` 偶爾有 worker 因 SIGSEGV 終止，沒有 Python traceback。崩潰點分布在 fluxdep fit stages 的 `setEnabled`、measure control identity 和 session inspect dialog 的 `findChild`。出事的測試自己沒有建立或析構 app。

當時 `tests/test_gui_window_guard.py` 透過 `pytester.runpytest_inprocess` 啟動巢狀 pytest，複製 GUI conftest 的自定 `qapp`，所述為調查版本，不是現行 pytest-qt fixture。Worksteal 把該檔排到沒有 `tests/gui` 案例的最後一塊。還沒有 app 的 worker 由內層 session 建立並析構 app，之後偷到 fluxdep UI 測試才崩潰。

PyQt6 6.11.0 的 `QApplication`、`QGuiApplication` 析構會呼叫 `pyqt6_cleanup_qobjects()`，永久停用 `PyQtMonitor::enabled`；探針也確認裸 `QCoreApplication` 的析構有同樣效果。這使 Qt 刪除由 C++ 建立的物件後，不再讓對應的 Python wrapper 失效。若舊 wrapper 仍活著，sip 遇到新物件重用該位址或偏移 16 bytes 的 `QPaintDevice` 別名位址，就可能給出舊 wrapper。觀察到的 `objectName` 內的 `findChild` 與 `selector.quiesce` 內的 `setEnabled` 都因存取已釋放的記憶體而崩潰。產品 standalone 入口當時在 `run_gui_runtime` 返回後就結束進程，不在同一進程重建 app。

調查在 `d5606b645` 用 gdb 查四份 core，monitor 全停用，而且各 worker 都載入過視窗 guard 的測試；同輪 monitor 仍正常的 worker 未崩潰。新進程先跑該測試再跑 GUI 測試，功能探針回 `False`；只跑 GUI 測試回 `True`。完整非模擬選集加探針的一輪實測為 438 s、17985 passed，另有一個 worker 因 SIGSEGV 終止，core 裡的 monitor 也是關的。

## 為什麼不只檢查 app 身份

析構可能早於守衛記下 app，也可能是另一種 Qt application。只有身份檢查會漏掉這些路徑。採用的 [Qt 進程守衛](../../tests/_qt_process.py)有 app 時用 `QScrollArea` viewport 驗 wrapper，沒有 app 時用 `QStringListModel` 擁有的 MIME data，不需 event dispatcher。後者能在肇事測試抓到第一個 Qt 測試就建立又析構 app 的情形，包含只跑該檔時；若有支援平台找不到可用的 QtCore 檢查，須回使用者裁定。

- 自建 app owner 也能解決巢狀問題，不需新依賴，但 repo 還得維護 Qt 例外捕獲。pytest-qt 4.5.0 的 [qapp 實作](https://pytest-qt.readthedocs.io/en/4.5.0/_modules/pytestqt/plugin.html)已在模組全域持有 app；[Qt 文件](https://doc.qt.io/qt-6/qapplication.html)也要求 widgets 應用程式只有一個 `QApplication`。
- Worker 啟動時就建 app，當時會讓 Matplotlib 更早走只列印 callback 例外的 Qt 分支，改變尚未用 Qt 的測試。Matplotlib 的列印問題[後來另案處理](2026-12-03-pytest-matplotlib-callbacks.md)。
- 不以建立者判外部 app 違規，那會依賴 pytest-qt 的私有狀態；接管並持有即可。也不讓 headless 用 `setdefault` 或設 opt-out，因為調查腳本曾沿用 `QT_QPA_PLATFORM=wayland` 在桌面閃出視窗。Plugin 載入時強制 `offscreen` 和 `generic`。
- 只讓肇事測試失敗，後面的 Qt 測試還會用到已破壞的進程。退出 worker 或讓所有後續測試失敗，又會遮住非 Qt 的結果。故按宣告的 `qapp` 依賴阻擋 setup 並列原肇事者；遇到非 `QApplication` 的 app，`qapp` 在 fixture setup 就失敗。落地審查時，使用者接受只攔直接或間接宣告依賴，不讀 pytest 私有狀態攔動態查找。守衛把違規加到 teardown report，不從 report hook 拋例外，也保留原有 teardown 錯誤。

報告方式沿用[可見視窗 guard](2026-11-17-gui-teardown-visible-window-guard.md)，與 [napari 0.6.6 的 strict_qt](https://napari.org/0.6.6/_modules/napari/utils/_testsupport.html)同樣把清理問題算給當前測試。守衛不取代視窗檢查，也沒改用 pytest-qt 的等待或輸入介面；繼續用 [Qt owner-loop 等待](../../tests/gui-lifecycle.md#qt-owner-loop-等待)的 `qt_until` 和 `ComponentDriver`。[較早的元件驅動討論](2026-10-16-agent-ui-e2e.md)說沒有 pytest-qt，只是記當時的現況。

## 為什麼保留例外捕獲

全域關閉捕獲時，PyQt6 在預設 `sys.excepthook` 下會對未處理的 slot 例外呼叫 `qFatal()`，worker abort 而無 pytest traceback。見 [pytest-qt 4.5.0 對 Qt 虛擬方法例外的說明](https://pytest-qt.readthedocs.io/en/4.5.0/virtual_methods.html)。

在 `d5606b645` 加 pytest-qt 4.5.0 與 pytest 9.0.3，不改測試。用同一非模擬選集同時跑開、關捕獲各一輪，排除偽造 app instance 的巢狀案例後，兩輪都是 17985 passed、19 skipped、8 errors。8 個錯誤都源自同一 writeback edit-dialog fixture：測試內排程刪除 dialog，pytest-qt 在 call 後處理事件，fixture teardown 卻又對已刪除的 dialog 呼叫 `close()`。未排除偽造 instance 時，開、關各跑一輪，hook 拋例外破壞 pytest setup；關閉得 20377、開啟得 20463 份 error report，包含 setup 與 teardown，並非測試數。

提案曾把 `sys.excepthook` 還原誤認為測試主動替換，因而建議移除還原。實際是還原產品組裝的 [install_global_exception_hook](../../lib/zcu_tools/gui/app/measure/utils/error_handler.py)；該鉤子會呼叫先前的鉤子，pytest-qt 仍可捕獲例外。使用者核准保留還原，避免把會開對話框的鉤子留給後續測試。見 [Measure 啟動測試支援](../../tests/gui/app/measure/_app_launch.py)的 `launched_measure_app` 收尾。

## 沒有隨這次修正的問題

循環垃圾仍可能留住舊 wrapper。調查在 `d5606b645` 看到 mathtext 的 pyparsing 例外、traceback 與 frame 循環留下 `allWidgets()` 快照，也觀察到 `ExpTabWidget._mount_figure_area` 的 lambda 循環。Python 3.13 較少做 full GC；未改這些循環、`LiveWidgetSnapshot` 或 GC 策略。Python slot 接收 `destroyed(QObject*)` 的參數時，PyQt 會為析構中的 widget 建立不會失效的 wrapper。探針留住該 wrapper 後觀察到這件事，本次未處理。

已刪除的 `FigureCanvasQTAgg` 仍有 pending idle draw，是既有問題，當時另列待辦。Matplotlib 的 `_draw_idle` 會印 traceback；pytest-qt 在階段尾端、輸出捕獲範圍外呼叫 `processEvents()`，使同類 traceback 直接出現在終端。引入前在 `d5606b645` 用同選集有、無 `-rP` 各跑一輪，四份 traceback 只在加 `-rP` 的那輪顯示，均來自通過案例的捕獲輸出；該輪另有 worker 崩潰。Qt 訊息捕獲與失敗等級另案決定。

## 依據

原始 core、探針和 log 未入庫。PyQt6 6.11.0 的 `qpy/QtCore/qpycore_public_api.cpp` 定義上述清理函式，`sip/QtWidgets/qapplication.sip` 記載 app 析構會呼叫它。[獨立 pytest 進程回歸](../../tests/test_pytest_qt.py)核對巢狀 session 的 app 身份、wrapper 失效和違規報告。

同一完整非模擬選集、例外捕獲開啟，各跑一輪：`ff2e93c1c` 採用 pytest-qt 後為 17986 passed、19 skipped；`1c86777ff` 加守衛後為 234.10 s、17997 passed、19 skipped；落地審查 `aa5f767a1` 為 409.46 s、17997 passed、19 skipped，沒有 worker 崩潰。這些單輪結果不能用來估計偶發崩潰率。另用 `1c86777ff` 的合成測試迴圈量守衛，五輪各 20000 次，取各輪平均值的中位數；有 app 每次 13.31 µs，無 app 4.80 µs。
