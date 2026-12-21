**讀者：** framework-dev。查 Session 操作的互斥、取消、接續與關閉順序。

# Session operation 生命週期

組裝 runner、gate 和 handles 時，先看 [Session 的關鍵設計](README.md#關鍵設計)。

## Operation 的 lease 與取消

[`RunBlocksHardwareGate`](hardware_gate.py) 的 app run kinds 互斥，且擋 SoC 與 device 操作。SoC 互斥但不擋 device；device 按 resource ID 互斥，請求未帶 ID 時任何 device lease 都會擋下。Gate snapshot 只列有效 leases 和 `active_for_seconds`，不按經過時間放行，也不是 handle 清單。登記或釋放發布 `GateChangedPayload`。跨 owner 規則見 [ADR-0066〈Hardware gate presence〉](../../../../docs/adr/0066-operation-lifecycle.md#hardware-gate-presence)。

[`OperationRunner`](operation_runner.py) 依 `OperationSpec` 先做 admission，再建 handle、登記所需 lease、建 progress、submit。跨 callback 用 `open_lease`，同步 body 用 `inline`；執行 callback 時才進 captured origin。Terminal policy 拋出則記錄並 settle failed。Cleanup 按 progress、handle、exclusion 順序嘗試，任一步失敗仍做後續；二次 settle 記錯並跳過。

[`OperationHandles`](operation_handles.py) 的 `active_operations()` 和 `live_count()` 讀同一 live registry；`event_origin` 可從 live 或保留的 done record 投影 operation ID。`OperationChannel` 在呼叫 cancel hook 前先排 Stop，與 Settled 共用一個 FIFO。Cancel hook 拋錯只記 log；單一 consumer 按到達順序以換行合併理由，只有 cancelled 終局帶 `AwaitResult.feedback`。同一 channel 由一個 consumer 等待，不保證多個 awaiter 取得相同 feedback，也不消除 cancel hook 的競爭或規定 MCP 回覆形狀；[ADR-0066〈取消與互動〉](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)區分等待與操作終局。

[`ProgressService`](services/progress.py) 提供 operation 範圍的 progress factory 與訂閱。Worker 以 [`pbar_host.ProgressBar`](pbar_host.py) 更新，owner 由同模組的 `ProgressBarModel` 保管狀態。個別 listener 失敗則退訂，不影響其他 listener 或 cleanup。[`QtProgressTransport`](adapters/qt_progress_transport.py) 將 worker 進度交到 GUI thread，Figure 另由 [Plots](../../plotting/README.md#操作與呈現)持有。

## Analysis-only operations

不取硬體 lease 時，用 `OperationSpec(exclusion=None, ...)`。缺所需 gate 或 progress facet，`begin` 在建 handle 前拒絕。`on_opened` 在登記 lease、發 progress 和 submit 前交 token。帶 exclusion 的 hook 只改 owner state，不回呼 UI；無 exclusion 的分析 owner 可發活動。啟動失敗會清理並重拋；若已交 token，domain 可用該 token 報失敗。

## Same-operation continuation

Producer 交付後可用 `continue_operation` 繼續原 operation。重用 token、origin 和 settle closure，不新增 handle、lease 或 progress。Owner 保證 producer 互斥及 closure 歸屬。同步 submit 失敗仍由原 owner 重試或終結。 [Qt 與 headless 投遞](../README.md#owner-loop-execution-sessionadapters)說明 adapter 如何交回終局。

## Shutdown

[`ShutdownCoordinator`](services/shutdown.py) 只輪詢開始關閉時的 handles，回 `WAITING`、`SETTLED` 或 `TIMED_OUT`。 [`QtShutdownDriver`](adapters/qt_shutdown_driver.py) 在 settled、逾時或輪詢拋錯時走 close callback。[ADR-0066〈Shutdown 與 device 資源〉](../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)說明宿主還須確認哪些工作，以及何時才可關硬體。
