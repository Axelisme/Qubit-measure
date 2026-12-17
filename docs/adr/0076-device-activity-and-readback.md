---
status: accepted
---

# 0076 — 裝置身分與觀察

## 結論

`device` 擁有 driver、registry 與裝置活動。Experiment、workflow、MCP 及 Device dialog 經同一公開 driver 介面操作；GUI 觀察活動與讀回結果，並不因此取得硬體放行權。Driver 不認 flux 或 RF 角色，也不依賴實驗或前端。這個方向由 [`.importlinter`](../../.importlinter) 的 C8 `layers` 和 C9 `top-level-acyclic` 保護；C2 `session-no-app` 讓共用 session 不依賴 app 的 Run 或呈現政策。

## Driver 狀態與 manager 快照

活動記在 driver，因為 experiment 可以直接操作儀器，不經 Device dialog。DeviceManager 按登記名提供固定大小快照，GUI 定時讀。不讀硬體，不推測設定值。活動記錄遵守 driver 的持鎖規則，不在鎖內呼叫外部 callback。快照只回答是否操作中和最後何時結束；GUI 不需要逐次活動歷史，因此不設 sink、事件流或 queue。既有 driver 互斥與 busy fail-fast 不變。欄位與時基見 [Device〈活動觀察〉](../../lib/zcu_tools/device/README.md#活動觀察)。

**依據。** 使用者 2026-10-18 採用快照，並限制在活動觀察，不增加控制或為未提出的需求預留機制。

## GUI 觀察與標記

活動標記只顯示快照。GUI 不從 cfg 猜會用哪台儀器，不把所有連線列標成操作中。硬體放行與終局仍走 [ADR-0066〈問題與決策〉](0066-operation-lifecycle.md#問題與決策)及[〈取消與互動〉](0066-operation-lifecycle.md#取消與互動)。標記的輪詢與保留時間見 [Session UI〈裝置活動標記〉](../../lib/zcu_tools/gui/session/ui/README.md#裝置活動標記)。

## 單名稱 registry

一個 DeviceManager 中，同一 driver 實例只能登記一個名字。這是 registry 身分，與工作文件的 alias 無關。Manager 擁有 driver 關閉權；用實例而不是名稱辨認關閉中的 driver，避免並行 close 或把替代者當成原 driver。`drop_device` 只移除登記，不斷線。Driver 自己保護 mutation 與單次 I/O。Notebook 要先成功關閉 device sessions，才由建立 ResourceManager 的 owner 關 factory。詳見 [DeviceManager 的 close 契約](../../lib/zcu_tools/device/README.md#devicemanagermanagerpy14)。

**依據。** 使用者 2026-10-18 裁定不支援同一 driver 多名。正在 close 的實例不得登記，是同日顧問依既有 claim 契約的細化。GUI teardown 的前提見 [ADR-0066〈Shutdown 與 device 資源〉](0066-operation-lifecycle.md#shutdown-與-device-資源)；GUI factory 清理另有[未實作草稿](draft/gui-device-disconnect.md#待實作邊界)。已交付的 GUI 資源由誰釋放見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](0064-process-startup.md#啟動腳本交付的資源歸-gui)。

### 未連線 device 改名

只有未連線、沒有進行中操作的 `MEMORY_ONLY` 列能改名。同名請求也先驗這些條件，通過後不修改。改名與註冊、寫入 flux frame 共用 [`DeviceName` 驗證](../../lib/zcu_tools/cfg_model/README.md#初值與提示)。改名拒絕撞名；底層 [DeviceManager 的登記契約](../../lib/zcu_tools/device/README.md#devicemanager-單名稱登記)不同。這不是 GUI Service 接管 live 同名 driver 的許可，該操作仍由 [DeviceService](../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉) 拒絕。

改名只改即時列，不改 aliases、已開 tab 的固定輸入或歷史證據。**依據。** 使用者 2026-10-19 裁定只改未連線列，不自動改 alias。使用者 2026-12-15 裁定改名沿用註冊與寫入 flux frame 的名稱限制；flux frame 的物理座標與寫入見 [ADR-0082](0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)。

## FakeDevice 的 address 身分

`FakeDevice` 的 address 決定取回哪一個 driver 實例。舊名仍連線時不能用新名再接同一 address；先斷線再用新名連線，仍取得同一實例。GUI 登記名不改模擬 source 的 address。使用者 2026-10-19 裁定以 address 識別實例。快取、上限與測試隔離見 [Device〈FakeDevice 的 address 身分〉](../../lib/zcu_tools/device/README.md#fakedevice-的-address-身分)。

## 活動資訊與數值讀回

Run 前 capture 固定這次 Run 的裝置證據，讀取失敗不以 GUI cache 補值。Measure 宿主在 experiment Run 或 workflow 交付終局後，另為符合讀取條件的已連線儀器排一次背景讀回，由 State owner 提交觀察快取。讀回失敗保留該儀器的舊值，不改終局。Workflow 的觸發條件與裁定見 [ADR-0062〈裝置讀回〉](0062-experiment-workflow.md#裝置讀回)。活動快照不把寫入目標當成實際值，也不為 setter 或 sweep 的每一步加讀取。讀回不改既有 Run 證據，不成為下次的控制命令。GUI cache 也不是 registry 身分。包含 capture 失敗時的觸發條件見 [Measure services〈Run 證據〉](../../lib/zcu_tools/gui/app/measure/services/README.md#run-證據)，使用者 2026-12-15 裁定背景讀回不得提交給同名的另一個 driver。身分核對、版本與通知見 [Session 的 Device 讀回契約](../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)。

**規則。** 明確的表單 Refresh 與 Defaults 在固定來源前向 Session 要求同步讀回。硬體被 Run、workflow 或裝置操作占用時不讀，以免取到操作中途的值。讀取失敗也不更新表單來源。已讀成功的裝置值仍屬有效觀察，不回滾。讀取契約見 [Session〈Device 的註冊、讀值與關閉〉](../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)，表單何時讀回見 [ADR-0065〈固定來源與 Form library key〉](0065-cfg-editing.md#固定來源與-form-library-key)。

**依據。** 使用者 2026-12-15、2026-12-17 裁定。

Capture 的呼叫時機與保存契約見 [ADR-0062〈裝置讀回〉](0062-experiment-workflow.md#裝置讀回)與 [ADR-0063](0063-persistence-ownership.md#設定快照與-acquired-事實) 的〈Run 輸出位置與 writer 權責〉；背景工作仍交回 [ADR-0088〈OwnerScheduler port〉](0088-gui-state-owner-and-versions.md#ownerscheduler-port)所述的 State owner。
