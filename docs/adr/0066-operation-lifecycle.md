---
status: accepted
---

# 0066 — Operation 的放行、終局與關閉

## 問題與決策

**規則。** View、application facet 與 remote 共用 Measure 的 `GuardService`，由它判斷領域前提與該 tab 是否忙碌。放行不分配資源，啟動時是否有硬體衝突仍由 gate 裁決。Operation handle 用於追蹤終局，不代表持有硬體 lease。終局只描述這次工作，不證明 app 已停止或硬體已安全。見 [Measure 的 Tab admission](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission) 的拒絕回報及 [service 命令的交接](../../lib/zcu_tools/gui/app/measure/services/README.md#操作-owners)。

Measure Run 先放行檢查，不做硬體 I/O。放行後，`RunService` 在取得硬體 lease 後才讀每台已連線裝置的 `get_info()`，再交給 adapter 量測。這樣硬體讀值和量測都在租約內。快照與量測的關係見 [Measure services〈Run 證據〉](../../lib/zcu_tools/gui/app/measure/services/README.md#run-證據)。`RunInputs` 是執行資料，不是放行憑證；欄位與來源見 [`RunInputs` 的契約](../../lib/zcu_tools/gui/app/measure/services/guard.py)，表單有效性見 [ADR-0065〈Measure tab 的 input 與使用〉](0065-cfg-editing.md#measure-tab-的-input-與使用)。

Save 由 [`SaveControlFacet`](../../lib/zcu_tools/gui/app/measure/artifacts/control.py) 放行，不經 tab guard。它在 owner thread 同步回報，不開 handle、worker 或硬體 lease。拒絕條件見 [Save 的放行](../../lib/zcu_tools/gui/app/measure/artifacts/README.md#save-的放行)，檔案位置見 [ADR-0063〈Run 輸出位置與 writer 權責〉](0063-persistence-ownership.md#run-輸出位置與-writer-權責)。

**依據。** 使用者 2026-10-28 裁定 admission 合併領域前提與 tab busy，硬體互斥仍由 gate 負責。使用者 2026-12-15 確認 Measure Run 在 lease 內讀裝置。

### Runner 與工作 owner

**規則。** `OperationRunner` 管 handle、選用的硬體互斥與 progress，以及終局清理。Domain owner 組裝 figure 和 stop scope，決定工作結果、State 提交與終局，並在 settle 前完成必要的提交。Runner 不讀寫 State，也不判斷停止、rollback 或 partial result 的領域語意。

分析可用 handle 而不佔用硬體，也不一定要有 worker。同步與跨 callback 的互動工作共用 runner 的清理機制；settle 不是跨 State、操作狀態與硬體的原子交易。工作入口、origin scope 與清理順序見 [session 的 operation 契約](../../lib/zcu_tools/gui/session/operations.md#operation-的-lease-與取消)；不持硬體 lease 的掛接方式見 [Analysis-only operations](../../lib/zcu_tools/gui/session/operations.md#analysis-only-operations)。

**依據。** 使用者 2026-10-28 裁定同步與互動 lease 共用 runner 的資源清理順序。

### Hardware gate presence

**規則。** 操作 owner 只宣告一次種類和描述，runner 將資料交給 handle，有 lease 時也交給 gate。Gate presence 只列硬體租約，不是所有進行中的操作。硬體租約不阻擋程序內已發布狀態的唯讀查詢。這不授權直接向裝置讀值。顯示用時間不參與互斥。Measure 程序內經 [`Controller.get_hardware_gate_presence`](../../lib/zcu_tools/gui/app/measure/controller.py) 查詢。互斥矩陣、欄位與變更事實見 [session 的 gate 接縫](../../lib/zcu_tools/gui/session/operations.md#operation-的-lease-與取消)。Gate 不決定訂閱端怎麼投遞；見 [ADR-0067 的事實發布與訂閱分工](0067-gui-application.md#adapter-capability-與事件)。

**依據。** Gate 契約在 2026-07-12 凍結，讓前端不只知道操作被擋，也能知道佔用的原因。裁定者本文沒有記；契約的 Git 線索見[退役 ADR-0053](retired/0053-owner-scheduler-and-gate-presence.md#0053--owner-scheduler-seam-與-hardware-gate-presence)。

### Agent 查詢現況

`OperationHandles` 是活躍操作的唯一清單，包含不持硬體租約的工作。Agent 接手或恢復上下文時，用 [Measure MCP 的全域 `status()`](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆) 查看 GUI 現況。`running` 列活躍操作的發起者類別、工作描述和經過時間。GUI 原始清單的欄位見 [Measure RPC〈Operation lifecycle〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#operation-lifecycle)。

## 取消與互動

**規則。** Cancel 只提出請求，不證明工作或清理已完成。`OperationHandles` 觸發取消，具體停止與 rollback 由工作 owner 處理，不由 gate 處理。工作 owner 不因 Stop 改寫實際的 worker failure。Measure 的一般 handle 取消如何派送與拒絕，見 [Measure services 的取消契約](../../lib/zcu_tools/gui/app/measure/services/README.md#取消)；指定單次 Run 的 scope 見 [Measure remote 的 Run scope 入口](../../lib/zcu_tools/gui/app/measure/remote/README.md#run-scope-control)。

Measure 單次 Run 要在 core 正常回傳、結果發布且必要的收尾步驟成功後才標 `finished`。收尾由 Run owner 納入這次終局的判斷；終局後的[背景裝置讀回](0076-device-activity-and-readback.md#活動資訊與數值讀回)不是收尾。Core 拋錯或結果無法發布時，這次 Run 標 `failed`，沒有新結果。若收尾畫圖或追加 `acquired` 失敗，但結果可以發布，仍標 `failed`，保留資料供 Analyze 或 Save，不必重量。Stop 的對象是 Run 根節點或子節點，都不改變終局判準。各項失敗的交付、何時不需寫 ledger，以及 Stop 如何記入量測資料，見 [Measure services〈Run 證據〉](../../lib/zcu_tools/gui/app/measure/services/README.md#run-證據)；workflow 的根 Stop 另見 [ADR-0062〈一個 run 的 operation〉](0062-experiment-workflow.md#一個-run-的-operation)。

**依據。** 使用者 2026-10-31 裁定保留 core 原錯的診斷，不因 Stop 改成取消；2026-11-01 裁定單次 Run 不因 Stop 的 scope 改寫正常完成的終局。使用者 2026-12-15 確認發布或 ledger 失敗仍算失敗，以免 operation 顯示成功卻缺少結果或量測紀錄。同日裁定收尾畫圖或寫 ledger 報錯時保留已量到的資料。使用者 2026-12-30 裁定檔名不合法時在按 Run 就拒絕，所以收尾只用按 Run 時固定的資訊組出路徑，不會再因檔名失敗。Log 已留下追加失敗的原因，ledger 不另補寫。

**規則。** Operation 是一個只會結束一次的狀態。終局設定後不再改變，任意多個執行緒可以讀它或等它，得到的答案相同。查不到或已淘汰的 handle 一律報錯，不當作成功。Handle 回終局，不帶完整實驗結果；結果與進度各有 owner。讀終局或停止等待都不取消 operation。[State owner loop](0088-gui-state-owner-and-versions.md#ownerscheduler-port) 不阻塞等自己要交付的終局。Cancel 不帶理由，終局也不回報理由。讀取與等待的入口見 [session 的 operation 契約](../../lib/zcu_tools/gui/session/operations.md#operation-的-lease-與取消)，RPC 由哪條執行緒讀取見 [Measure remote 的派送規則](../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。斷線與 holder 交接見 [ADR-0070〈連線與轉移〉](0070-control-identity.md#連線與轉移)；接手後能否取消或等待見[〈Cfg 與 operation〉](0070-control-identity.md#cfg-與-operation)。

**依據。** 使用者 2026-12-22 裁定改用狀態，取代依序傳遞停止與終局的事件佇列。佇列把終局只交給一個讀者：啟動腳本等連線時，agent 的查詢可能先取走終局，腳本就要多等一輪。佇列原本用來保住 Stop 理由的順序，但已沒有入口會給理由。原設計的背景見[退役 ADR-0025 的通道合併理由](retired/0025-cross-thread-interaction-channel.md#決策)。

## Shutdown 與 device 資源

**規則。** 本機關窗確認與遠端關閉都讀同一份 live handles。遠端 `app.shutdown` 遇到任何活躍操作就拒絕，不能以丟棄未保存資料繞過；關 tab 的忙碌檢查只看該 tab。使用者 2026-12-15 裁定以活躍操作作為通則，不逐種列舉，以免關閉中斷工作。拒絕、收據與啟動時序見 [Measure RPC](../../lib/zcu_tools/gui/app/measure/remote/README.md#shutdown-receipt)。

Measure 真正開始 shutdown 時先關閉 [`ExperimentAccess`](../../lib/zcu_tools/gui/app/measure/catalog.py)，拒絕新的 Run、Save 等須經它放行的命令。接著執行共用的 shutdown drain。這不涵蓋沒有 handle 的工作；例子見 [Measure 的關閉接縫](../../lib/zcu_tools/gui/app/measure/ui/README.md#關閉量測視窗)。宿主不能把逾時當作清理完成；共用 Qt driver 交付關閉回呼的條件見 [session 的 shutdown 接縫](../../lib/zcu_tools/gui/session/operations.md#shutdown)。

Measure 另外在釋放 View 前等背景 worker 與 owner delivery 結束。逾時保留 View 與 remote，讓使用者再等或明示強制關閉；強制關閉可能讓晚到的 callback 碰到已釋放的 View。這是 Measure 的保護，不是共用 driver 的保證。共用機制缺的條件見 [shutdown quiescence 草稿](draft/shutdown-quiescence.md#待實作邊界)。

正常 teardown 在背景工作 drain 後才釋放資源。啟動腳本的 callbacks 與資源交接見 [ADR-0064〈保存與關閉〉](0064-process-startup.md#保存與關閉)。Registry 管 driver 身分與斷線，見 [ADR-0076〈單名稱 registry〉](0076-device-activity-and-readback.md#單名稱-registry)；部分失敗與 factory 關閉順序見 [DeviceManager 契約](../../lib/zcu_tools/device/README.md#devicemanagermanagerpy14)。Disconnect 只關連線。不可用連線已關、handle 已終結或 shutdown 已逾時證明硬體安全；需要安全狀態時，由 app 或 experiment 明示操作並取得證據。GUI 未完成的資源清理見[連線失敗與 factory 清理草稿](draft/gui-device-disconnect.md#待實作邊界)。

**依據。** 使用者 2026-10-15 裁定 Measure 的背景 drain 逾時留窗，由使用者選擇等待或強制關閉。

### Fluxdep 關窗

**規則。** Fluxdep 先處理未存變更，確認要關窗後才停止接收新工作。使用者取消或存檔失敗時，原有的背景工作照常進行。等待背景工作逾時就留窗，由使用者選擇再等或強制關閉。強制關閉後，晚到的結果不寫 State，程序也不等剩下的工作跑完就結束；只藏起視窗的話，Qt 解構執行緒池時仍會等。Fluxdep 的 worker 不寫 State、不控制儀器，所以可以這樣結束。Measure 強制關閉後不提早結束程序。切頁只暫停預覽排程，不取消已接收的工作；保留的 editor 在關窗時一併釋放。等待期限與對話框行為見 [Fluxdep app〈關窗〉](../../lib/zcu_tools/gui/app/fluxdep/README.md#關窗)。

**依據。** 使用者 2026-12-15 裁定，因為計算可能跑很久，要讓使用者決定何時離開。因此不採用「工作未完成就拒絕關窗」，也不採用「留窗等到跑完才自動關」。
