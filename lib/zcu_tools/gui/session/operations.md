**讀者：** framework-dev。查 Session 操作的互斥、取消、接續與關閉順序。

# Session operation 生命週期

組裝 runner、gate 和 handles 時，先看 [Session 的關鍵設計](README.md#關鍵設計)。

## Operation 的 lease 與取消

[`RunBlocksHardwareGate`](hardware_gate.py) 的 app run kinds 互斥，且擋 SoC 與 device 操作。SoC 互斥但不擋 device；device 按 resource ID 互斥，請求未帶 ID 時任何 device lease 都會擋下。Gate snapshot 只列有效 leases 和 `active_for_seconds`。登記或釋放發布 `GateChangedPayload`。顯示時間與互斥的關係見 [ADR-0066〈Hardware gate presence〉](../../../../docs/adr/0066-operation-lifecycle.md#hardware-gate-presence)。

[`OperationRunner`](operation_runner.py) 依 `OperationSpec` 先做 admission，再建 handle、登記所需 lease、建 progress、submit。跨 callback 用 `open_lease`，同步 body 用 `inline`；執行 callback 時才進 captured origin。Terminal policy 拋出則記錄並 settle failed。Cleanup 按 progress、handle、exclusion 順序嘗試，任一步失敗仍做後續；二次 settle 記錯並跳過。

[`OperationHandles`](operation_handles.py) 為每個 operation 保存一個狀態，`settle` 讓它結束一次，之後不變。`outcome(token)` 不等待，還在跑回 `None`；`wait(token)` 等到結束，只給 worker 用，因為終局由 owner thread 設定。`cancel(token)` 只呼叫 cancel hook 請工作停下，已結束或不能取消時回 `False`；hook 拋錯只記 log。`active_operations()`、`live_count()` 和 `cancel_all()` 只看還在跑的 operation。`settle` 會放掉 cancel hook，結束的 operation 不再抓住工作的物件。結束的 operation 保留最近 32 筆，更早的 token 和不存在的 token 都拋 `KeyError`，只有 `elapsed_seconds(token)` 回 `None`。[ADR-0066〈取消與互動〉](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)說明取消與終局的分別。

[`ProgressService`](services/progress.py) 提供 operation 範圍的 progress factory 與訂閱。Worker 以 [`pbar_host.ProgressBar`](pbar_host.py) 更新，owner 由同模組的 `ProgressBarModel` 保管狀態。個別 listener 失敗則退訂，不影響其他 listener 或 cleanup。[`QtProgressTransport`](adapters/qt_progress_transport.py) 將 worker 進度交到 GUI thread，Figure 另由 [Plots](../../plotting/README.md#操作與呈現)持有。

## Analysis-only operations

不取硬體 lease 時，用 `OperationSpec(exclusion=None, ...)`。缺所需 gate 或 progress facet，`begin` 在建 handle 前拒絕。`on_opened` 在登記 lease、發 progress 和 submit 前交 token。帶 exclusion 的 hook 只改 owner state，不回呼 UI；無 exclusion 的分析 owner 可發活動。啟動失敗會清理並重拋；若已交 token，domain 可用該 token 報失敗。

## Same-operation continuation

Producer 交付後可用 `continue_operation` 繼續原 operation。重用 token、origin 和 settle closure，不新增 handle、lease 或 progress。Owner 保證 producer 互斥及 closure 歸屬。同步 submit 失敗仍由原 owner 重試或終結。 [Qt 與 headless 投遞](../README.md#owner-loop-execution-sessionadapters)說明 adapter 如何交回終局。

## Shutdown

[`ShutdownCoordinator`](services/shutdown.py) 只看開始關閉時在跑的 operations 是否都已結束，回 `WAITING`、`SETTLED` 或 `TIMED_OUT`。 [`QtShutdownDriver`](adapters/qt_shutdown_driver.py) 在 settled、逾時或輪詢拋錯時走 close callback。[ADR-0066〈Shutdown 與 device 資源〉](../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)說明宿主還須確認哪些工作，以及何時才可關硬體。
