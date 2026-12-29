---
status: accepted
---

# 0088 — GUI State 的 owner 序列與資源版本

## OwnerScheduler port

**規則。** 每個 State 只有一個 owner loop。State 的語意寫入在該序列提交；worker 計算或等 I/O，將結果交給 owner，不直接寫 State。Qt-free [`OwnerThreadGuard`](../../lib/zcu_tools/gui/owner.py) 在 mutator 檢查 owner，違規拋 `RuntimeError`，不靠最佳化模式會略過的 `assert`。應用核心依賴這個序列，不依賴 Qt 主線本身。Session、Measure、Fluxdep 與 Dispersive 的 State 在建構時固定 owner 執行緒；使用 scheduler 的 runtime 須將 callback 投到該 owner。

[`OwnerScheduler`](../../lib/zcu_tools/gui/session/ports.py) 是 thread-safe 的投遞接縫。`post()` 排入 owner queue，不等待結果；`call()` 讓非 owner 呼叫者等待結果，在 owner 呼叫會拋 `RuntimeError`，避免等自己的 queue。`is_owner_thread()` 讓 runtime 判斷能不能阻塞等待 owner delivery。同一執行緒依序送出的 callback 保持投遞順序。

Executor 跑 work；domain owner 決定如何提交結果。[Qt 背景執行器](../../lib/zcu_tools/gui/session/adapters/qt_background.py)以 queued signal 交回 terminal callback。`OwnerScheduler` 的 Qt adapter 是 [`QtOwnerScheduler`](../../lib/zcu_tools/gui/session/adapters/qt_owner_scheduler.py)，沒有 Qt event loop 的 owner 用 [`ManualOwnerScheduler`](../../lib/zcu_tools/gui/session/adapters/manual_owner_scheduler.py)；如何選用及 drain，見 [GUI 的 owner-loop 接縫](../../lib/zcu_tools/gui/README.md#owner-loop-execution-sessionadapters)。只有單執行緒測試能 inline 投遞；搭配背景 worker 會讓 worker 代替 owner 執行終局。只有真正的 Web 或 headless consumer 需要 asyncio adapter 時才考慮新增。

`call()` 不設等待期限，不替代 RPC 的有界等待。RPC 回覆逾時不代表已回滾，重送規則見 [ADR-0068〈Method 與一致性〉](0068-remote-transport.md#method-與一致性)；一般 handler 的投遞與限時等待、`operation.await` 的例外，見 [Measure RPC〈Authority and dispatch〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。

**依據。** [退役 ADR-0053](retired/0053-owner-scheduler-and-gate-presence.md#0053--owner-scheduler-seam-與-hardware-gate-presence) 記錄 owner port 於 2026-07-12 凍結，也提供舊 Qt dispatcher、headless 驗證摘要與原版 Git 線索。使用者 2026-12-29 裁定移除沒有正式使用者的 headless 背景執行器；日後要做網頁或無視窗版本時，從 `e1e321b50` 的 `lib/zcu_tools/gui/session/adapters/thread_pool_background.py` 取回。

## 資源版本表

**規則。** GUI State 持有 `VersionTable`。每個資源用自己的整數計數器，不用牆鐘。計數保留期間單調遞增；刪除計數後不保證同 key 重建會延續版號。Owner service 在提交語意變動時推進相應版本；正常寫入走 mutator，背景工作的提交走回到 owner 的 terminal policy。版本隨提交，不隨 event origin、emit 或 lease release 推進。讀取只更新快取時，值有實際變化才推進版本並發資源變更通知；刪除資源的版本鍵時，不得影響同名前綴的其他資源。使用者 2026-12-15 裁定修正裝置移除時的邊界。裝置讀回核對與集合版本的時機見 [Session 的 Device 接縫](../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)。Driver 替換後的讀回處理見 [ADR-0076〈活動資訊與數值讀回〉](0076-device-activity-and-readback.md#活動資訊與數值讀回)。

各 app 定義資源 key。例如 `context`、`soc`、`device:<name>` 各自計數，`tab:<id>` 記該 tab 的存在，`tab:<id>:cfg` 和 `tab:<id>:result` 分開追蹤。共用的保留與刪除操作（不含各 app 的 key 選擇）見 [GUI 的 resource version lifecycle](../../lib/zcu_tools/gui/README.md#resource-version-lifecycle)。

版本可供來源核對、結果替換與 provenance，不用來等待 operation 或授權 RPC。Measure 的來源版本見 [`source_basis`](../../lib/zcu_tools/gui/app/measure/services/form_contracts.py)。何時換 capture 見 [ADR-0065〈固定來源與 Form library key〉](0065-cfg-editing.md#固定來源與-form-library-key)。結果版本、Run 來源與資料可用性見 [Measure RPC〈Run scope control〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#run-scope-control)。讀取不替遠端連線建立寫入基準；誰能寫見 [ADR-0070〈RPC 與 GUI 寫入〉](0070-control-identity.md#rpc-與-gui-寫入)，method 的一致性見 [ADR-0068〈Method 與一致性〉](0068-remote-transport.md#method-與一致性)。

**依據。** 原始討論未入庫。`3c2ce256e` 記錄資源版本表，`b85f54f6a` 記錄控制身份接替每條連線的 seen guard。
