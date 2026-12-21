**讀者：** framework-dev、agent。選擇 Qt 等待方式，處理 callback、視窗與背景工作的清理。

# GUI 等待與清理

## Background work 的 teardown

Worker 完成後，queued signal 仍可能等待 owner thread 交付。等 worker 和交付都完成，再刪除 view 或釋放 runner，否則下一次事件泵可能 dispatch 到已釋放的 C++ 物件。持有 Measure `Controller` 呼叫公開 `close()`，不讀內部 runner；它停止 admission 並等交付，`TimeoutError` 不吞。直接持有 `BackgroundRunner` 則用 `quiesce()`，見 [device service fixture](gui/session/services/test_device_manager.py)。單次 `processEvents()` 只適合 flush 已排入的事件或 layout，不證明背景工作停下。

## GUI 可見視窗的 teardown guard

[GUI `conftest.py`](gui/conftest.py)在 fixture 清完後直接取樣，報失敗 nodeid 及殘留 top-level 視窗的 class、objectName、標題，保留原 teardown 錯誤。不先 GC、drain 或送 `DeferredDelete`，也不代關視窗。[可見視窗守衛的裁定](../docs/discussions/2026-11-17-gui-teardown-visible-window-guard.md)解釋取樣時機；app 和 wrapper 由[進程守衛](#測試進程的-qapplication-所有權)另查。

只關閉並釋放自己建立或明確登記的視窗，不以「新增 top-level」推定擁有。Widget 先 `close()` 再 `deleteLater()`；已安排自行刪除的對話框可能已由 pytest-qt 交付事件，teardown 不能假設還在。Measure `MainWindow.close()` 會進互動式非同步 shutdown；測試做完 owner shutdown、drain 與自己擁有的 callback／硬體清理，再呼叫公開 `dispose()`，不另 `deleteLater()`。Hidden widget 仍須由 owner 釋放，QObject filter 或 scheduler 不用 QWidget 的 close 模式。

## GUI plotting 狀態的 module guard

[Module guard](gui/conftest.py)比對前後 shutdown 旗標與 live container attachments。Setup 若見 shutdown 或 attachment，先派送 `DeferredDelete`、GC 再取基準；teardown 只有與基準不同才清理並重查。只剩弱引用的 figure 不算污染。持有 `FigureContainer` 先 `clear_dynamic_canvases()`，再關閉、釋放自己的 Qt stack。Pyplot Qt manager window 也由建立它的 fixture 關閉並釋放。

## 等待、時間與完成條件

先安排能保證到達的事件，再以 responder、受控 owner queue、release 與 join 建立先後。呼叫前 `attempted` 只證明準備呼叫，不證明已排隊、取得 admission 或進鎖競爭。不要以正向短時限、固定 sleep、秒數上界、retry 或 skip 驗成功。外層通常設 30 秒 watchdog，旁註為何等的事件必達；只防掛住，不驗效能或把收到 cancel 視為已停止。即使失敗也在 `finally` release blockers、join、傳回 worker 例外，再關 session 或釋放 Qt 物件。

驗 timeout 或 debounce 時控制外部 timer／虛擬時鐘，明確交付到期事件並驗返回值、副作用及後續仍可完成的行為。只有公開契約保證同分支才用零時限 poll；timeout 不代表 cancel 或證明 worker 已抵達。這個做法不取代物理 duration、production 計時或離線 benchmark。

要觀察 RPC／transport，可在公開方法委派前暫停、記錄或 set Event，原參數、回傳與例外照傳，不替換 admission、序列化、cancel、save，也不讀寫私有 lock 或狀態。Mathtext 鎖測試對第三方 `matplotlib._mathtext.Parser.parse` 的觀察只准用於這個協作者：從公開 parse 走真鎖，保留 install／prewarm、fresh expression、還原 patch、release／join。Matplotlib 升級核對該路徑，消失就失敗，不 skip 或 fallback。

## 負向敏感窗與事件終止取樣

只有缺少公開抵達點，且要驗證某事未發生，才用短負向窗。在案例旁寫缺哪個抵達點。時間只改變抓錯機率，不能讓正確實作因負載失敗；不宣稱競爭者已排隊，也不把敏感窗換成沒有同步的 `is_set`。互斥案例由 responder／recorder 記錄進出，holder 未 release 就進入要失敗，release 後 join 並驗完整順序與終局。Blocking waiter 的 pending poll 不證明下一次 blocking await 已抵達。

Finish-boundary hammer 由 leader 完成或 release 等事件終止，之後 join。不能要求 N 次短 wait 內看到某個交錯；仍驗 close-once、空 registry 或 before／after 等終局。若需新的 production 同步接縫，交任務決策者裁定，不以 backlog 代替修復。

## Qt owner-loop 等待

真實 Qt signal 與 owner 交付用共用 `qapp` 及 [`qt_until(completed, label=...)`](gui/_qt_waits.py)，不另寫 duration helper 或換 pytest-qt 等待 API。零間隔 QTimer 每個 owner-loop turn 取樣受控 Event 或公開終局，成立才成功。獨立 30 秒 watchdog 防掛住；取樣次數、時間與 queue arrival 不是成功條件。Helper 傳出 predicate 例外，不在 predicate 內重入阻塞 RPC。非 Qt 契約可用既有 manual owner scheduler。

Debounce 測試不使用 `QTest.qWait`、定時退出的 `QEventLoop` 或 stub 掩蓋未交付。等 async device connect 同時觀察成功與 `operation_failed`，等其中一項已交付才斷言，以免失敗路徑掛住。

## 測試進程的 QApplication 所有權

**規則。** 需要 Qt 的測試與 fixture 一律直接或間接宣告 pytest-qt `qapp`，不覆寫它，也不自行建立、替換或析構 app。每進程至多一個，按需取得並持有到進程退出；巢狀 pytest 沿用。驗 app 本身的生命週期才隔離至子進程，其他測試只清理各自擁有的 Qt 物件。Qt slot 與虛擬方法保留 pytest-qt 的預設例外捕獲；否則未處理例外可能在沒有 pytest traceback 的情況下中止 worker。

[Qt 進程守衛](_qt_process.py)也接管已存在的產品 `QApplication`。teardown 檢查它未被換掉或析構、進程未出現其他類別的 app、C++ child 刪除後 wrapper 仍失效；最後一項不需先有 app。違規列在肇事 nodeid 的 teardown；同進程後續宣告 `qapp` 的測試報原肇事者，其他測試繼續。動態 `getfixturevalue("qapp")` 不受提前阻擋，不用它代替宣告。若已有非 `QApplication` 的 app，`qapp` setup 直接失敗。

測試啟動時強制 Qt offscreen 與 generic theme。Linux 指定 Matplotlib 隨附的 DejaVu Sans 及 slight hinting，因文字寬度也受 hinting 影響；[bootstrap](_qt_process.py)管理每進程私有字型設定與 cache，非 Linux 不改字型設定。

**依據。** 使用者 2026-11-27 裁定。見[巢狀 pytest 為何會破壞 app 及其 wrapper](../docs/discussions/2026-11-27-qt-app-owner.md)。

## pytest 中的 Matplotlib callback

**規則。** [Matplotlib 測試 plugin](_matplotlib_callbacks.py)在外層 pytest 載入 conftest 前安裝，讓新建 `CallbackRegistry` 省略的例外處理器用 `None`，帶原 traceback 重拋。避免同一錯誤因前面的測試建過 app 就只印到 stderr 而漏報。明定的處理器、已建 registry、一般 stderr、產品 runtime 與 pytest-qt 的例外處理不變。巢狀 session 沿用，外層退出才還原預設。

**依據。** 使用者 2026-12-03 裁定。見 [Agg callback 的對照與取捨](../docs/discussions/2026-12-03-pytest-matplotlib-callbacks.md)。
