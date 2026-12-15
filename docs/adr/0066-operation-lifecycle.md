---
status: accepted
---

# 0066 — Operation 的放行、終局與關閉

## 問題與決策

**規則。** Admission 判斷請求現在能不能做；硬體 lease 排除同時衝突的操作；operation handle 讓呼叫者追蹤一次工作；settlement 記下該工作的終局。這四者各有 owner。Admission 不分配資源，handle 不代表有 lease，settlement 也不證明整個應用已停止或硬體已安全。互動分析可以有 handle 而不佔用硬體，也不一定有 worker。

Measure 的 `GuardService.admit` 合併領域前提與 tab busy，回傳第一個拒絕原因和訊息。View、application facet 與 remote 預檢用這份判斷，不各寫一套。命令在同一個 owner turn 先檢查，再交 tab ID 給 service。薄包裝、拒絕原因與訊息見 [Measure 的 Tab admission](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission)。真正的硬體競爭由 operation owner 在啟動時經 gate 檢查。只帶 tab ID 的 Permit 不能防止跳過檢查，因此不發 Permit，也不留相容別名。

Run 只有在 admission 放行後才呼叫 `accept()`；兩個階段的錯誤各由原 owner 回報。Run 必須通過目前 Form 的 Valid 檢查，不經一次性 resolution 放行 Invalid 表單。Run 採用哪份 cfg，見 [ADR-0065〈Measure tab 的 input 與使用〉](0065-cfg-editing.md#measure-tab-的-input-與使用)。`RunInputs` 是執行資料，不是放行憑證，也不需釋放。它固定 cfg、裝置觀察、參數、歷史來源和 storage。歷史 entry／point 取自原 storage，roles 取自同次參數。RunService 不用 live State 取代這些資料。硬體讀值如何成為歷史證據，見 [session 的 Run capture](../../lib/zcu_tools/gui/session/README.md#run-capture)。

Save 的前提由 `SaveService` 檢查，不經 tab guard。無 Run result 報 `no_run_result`（`No run result available to save.`）；缺可用的歷史 native metadata 報 `storage_unavailable`。歷史重存不要求 Run 捕捉的 storage；輸出用目前 roots 與檔內身分，見 [ADR-0063](0063-persistence-ownership.md) 的〈Run 輸出位置與 writer 權責〉。資料與 artifact batch 在 owner thread 同步保存，不開 handle 或硬體 lease。數秒的同步工作不值得另加 worker 投遞與回報接線；呼叫直接取得該次保存的回報。遠端 Save 也回當次同步報告，見 [ADR-0068](0068-remote-transport.md) 的〈Method 與一致性〉。

**依據。** 使用者 2026-10-28 裁定 admission 合併領域前提與 tab busy，硬體互斥仍由 gate 負責。同步保存的入口見 [`SaveService`](../../lib/zcu_tools/gui/app/measure/artifacts/save.py)。

### Runner 與工作 owner

**規則。** `OperationRunner` 管啟動檢查、handle、可選的 exclusion／progress 與終局清理。它在開 handle 前拒絕缺少的必要 facet；需要背景工作時才提交 executor。Domain owner 組裝 figure、progress 與 stop scope，決定 State commit、結果和終局。Runner 不讀寫 State，也不解讀 partial result、實驗停止、device rollback 或 figure policy。可選的 `on_opened` 先交付 token，讓 owner 能保留 admission，且啟動失敗仍能報同一個 token。局部掛接規則見 [session 的 operation 契約](../../lib/zcu_tools/gui/session/README.md#operation-的-lease-與取消)。

同步工作可用 lexical body，互動工作可保留 `OperationLease` 跨多個 callback。它追蹤這次工作的 handle、origin 與終局清理；只有 spec 要求 exclusion，才另持硬體 lease。Event origin 只在同步 body 或該次 callback 中生效，離開時回復原 scope，不留在下一輪 event loop。Domain owner 先做必要的提交，再 settle；runner 分別嘗試丟棄 progress、settle handle 和釋放 lease。清理失敗記錄後繼續，不當成跨 State、channel 和硬體的原子交易。

**依據。** 使用者 2026-10-28 裁定同步與互動 lease 共用 runner 的資源清理順序。純分析如何省略 gate，以及有 lease 時 `on_opened` 為何不得通知 listener，見 [session 的 Analysis-only operations](../../lib/zcu_tools/gui/session/README.md#analysis-only-operations)。Fluxdep 的輸入捕捉、版本比對和結果提交可核對 [Fluxdep search owner](../../lib/zcu_tools/gui/app/fluxdep/search.py)。

### Hardware gate presence

**規則。** Gate 在 lease 存續期間維護佔用資料，讓查詢端知道佔用來自哪類發起者、在做什麼、做了多久。Service 透過 `ExclusionRequest` 提供不可空白的人讀 `note`。Gate 記錄 `EventOrigin.kind`（`user`、`agent`、`system`）與單調開始時間。時間只供顯示，不參與互斥。

Register 或 release 後發布 `GateChangedPayload`，內容是一列列仍在進行的 `GatePresence`；不同裝置可同時有 lease。Gate 的唯讀 [`snapshot()`](../../lib/zcu_tools/gui/session/hardware_gate.py)按目前的單調時間算佔用時長，回 `GatePresence` 的 `kind`、`origin_kind`、`note`、`active_for_seconds`，不公開原始 clock epoch，也不因 lease 被擋。互斥矩陣見 [session 的 gate 接縫](../../lib/zcu_tools/gui/session/README.md#operation-的-lease-與取消)；Measure 的 in-process 查詢是 [`Controller.get_hardware_gate_presence`](../../lib/zcu_tools/gui/app/measure/controller.py)。Presence 不決定 event 如何投遞。通用的 fact 發布與訂閱分工見 [ADR-0067](0067-gui-application.md) 的〈Adapter capability 與事件〉。

**依據。** 2026-07-12 凍結的 gate 契約，裁定者未記錄。當時的背景摘要與 Git 查找線索見[退役 ADR-0053](retired/0053-owner-scheduler-and-gate-presence.md)。

## 取消與互動

**規則。** Cancel 是請求，不代表工作、rollback 或清理已完成。`OperationHandles` 發動 cancel hook，gate 不取消工作。Measure 的 `OperationControl` 檢查是否有 hook，沒有就回 `not_cancellable`；遠端與 agent 入口對未知或已淘汰的 token 報錯。Run 與 device setup 用合作式停止；沒有取消點的 connect 不會因此中斷。某個 handle 有 hook，不表示每個按 ID 取消的入口都已接上所有 domain cleanup。

Domain owner 不因 Stop 蓋掉實際的 worker failure。GUI 單次 Run 的 core 正常回傳時，發布結果並標 `finished`，不因 Stop 對象是 root 或子孫而改變。`stop_requested` 和存檔 completion `stopped` 記錄停止請求，不證明 core 提早返回。Core 回傳後仍可接受 Stop 並記下 `stop_requested`，不回改已固定的 acquisition completion。Core 拋錯就保留原錯、標 `failed`，不發布 record，即使先收到 Stop。Failed Run 仍記該次的來源身分與 Stop 請求。Executor 把 `Exception` 或 `KeyboardInterrupt` 原樣交回 owner，不把中斷自動改成 cancelled，也不攔下所有 `BaseException`。Workflow root Stop 則依 [ADR-0062](0062-experiment-workflow.md) 的〈一個 run 的 operation〉收尾。

**依據。** 使用者 2026-10-31 裁定 core 錯誤原樣傳出，收到 Stop 後 core 拋錯仍標 `failed`。使用者 2026-11-01 裁定 GUI 單次 Run 在 core 正常回傳時一律標 `finished`，不按 Stop 的 scope 分類。作者與前端怎麼解讀 partial result，見 [ADR-0069〈核心與前端〉](0069-experiment-core-and-frontends.md#核心與前端)。

**規則。** 每個 operation 的 `OperationChannel` 用同一個佇列送 `Stop(reason)` 和 `Settled`。先把 Stop 入列，再呼叫 hook，否則 hook 若立即 settle，等待者可能漏掉先到的原因。等待者依到達順序用換行合併多次理由，只在 cancelled outcome 交付 feedback。佇列只保證這個折疊順序，不替 hook 或多個 awaiter 消除競爭。

Handle 只回終局，不帶完整實驗結果；domain owner 保存結果，progress 另有查詢入口。等待逾時只結束這次等待。Owner loop 用通知或非阻塞 poll 推進，不阻塞等待需要自己交付的終局；owner 與背景交接見 [ADR-0088](0088-gui-state-owner-and-versions.md)。哪些 RPC 可以 off-main 等待，見 [Measure remote 的派送規則](../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)；RPC 等待與終局的 transport 分工見 [ADR-0068](0068-remote-transport.md) 的〈Method 與一致性〉及〈Workflow 使用同一 measure owner〉。本節的 `feedback` 指共用 handle 的 [`AwaitResult.feedback`](../../lib/zcu_tools/gui/session/operation_handles.py)，不是 MCP 回覆欄位的保證。斷線、holder 交接與取消權限見 [ADR-0070](0070-control-identity.md)。Measure 的 Stop 按鈕與 dialog 由 app owner 控制。

**依據。** 單一佇列取代分立停止回饋路徑的歷史理由，見[退役的互動通道決策](retired/0025-cross-thread-interaction-channel.md)與現行 [`OperationChannel`](../../lib/zcu_tools/gui/session/operation_handles.py)。

## Shutdown 與 device 資源

**規則。** Measure 在 `begin_shutdown` 停止接受新的 experiment entry。`ShutdownCoordinator` 請當時的 live handles 停止，再以非阻塞 poll 回報 `WAITING`、`SETTLED` 或 `TIMED_OUT`。Handle 清單不涵蓋沒有 handle 的工作。[Auto-align 的執行接縫](../../lib/zcu_tools/gui/interactive/flux_pick.py)只用背景執行策略，沒有獨立 handle；同步 Save 則沒有 worker 要等。共用 Qt driver 在 timeout 或 poll 拋錯時也交付 close callback；timeout 只表示期限已到，不表示已清理。共用 driver 的未實作方向見[共用 shutdown 逾時與 quiescence 草稿](draft/shutdown-quiescence.md)。

Measure 在釋放 View 前另做背景 drain。[`Controller.close(timeout_ms=5000)`](../../lib/zcu_tools/gui/app/measure/controller.py)先停止接受背景工作，再等 worker 和 owner delivery；逾時報 `TimeoutError`，保留已關閉的 admission 供重試。成功後可重複呼叫。視窗逾時時保留 View 與 remote，讓使用者再等或明示強制關閉；強制關閉可能讓晚到的 callback 碰到已釋放的 View。這不是其他 app 的共用保證。

正常 teardown 在必要工作 drain 後才關資源；啟動腳本的 callbacks 和資源交接見 [ADR-0064〈保存與關閉〉](0064-process-startup.md#保存與關閉)。Registry 不允許同一 driver 多名，見 [ADR-0076](0076-device-activity-and-readback.md) 的〈單名稱 registry〉。關閉時的 identity claim、部分失敗與 Notebook factory 關閉順序見 [DeviceManager 接縫](../../lib/zcu_tools/device/README.md#devicemanagermanagerpy14)。GUI 的未落實範圍見[裝置斷線與 factory 清理草稿](draft/gui-device-disconnect.md)。Disconnect 只處理連線，不隱含 RF off、歸零、reset 或自動重試；也不保證設備狀態不變或可安全重試。硬體安全狀態須由 app 或 experiment 明示操作並驗證。

**依據。** 使用者 2026-10-15 裁定 Measure 的背景 drain 逾時留窗，由使用者選擇等待或強制關閉。非阻塞等待見 [`ShutdownCoordinator`](../../lib/zcu_tools/gui/session/services/shutdown.py)，callback 條件見 [`QtShutdownDriver`](../../lib/zcu_tools/gui/session/adapters/qt_shutdown_driver.py)；視窗如何在 `_perform_close` 等待、在 `_on_drain_decision` 選擇重試或強關，見 [Measure 的 `MainWindow`](../../lib/zcu_tools/gui/app/measure/ui/main_window.py)。
