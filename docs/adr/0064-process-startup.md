---
status: accepted
---

# 0064 — GUI 啟動組裝與資源交接

## 結論

`apps.measure`、`apps.fluxdep`、`apps.dispersive` 是三個程序的組合根。Launcher 解析 CLI 並選擇要注入的宣告及選項；app 組裝自己的 controller、window、domain services 和 remote adapter；`gui.runtime` 按共同順序初始化 logging、Qt 與明確的 plot host，執行 app 的生命週期接點，啟動 remote adapter、在 Qt 的 `aboutToQuit` 停止它，並管理程序返回碼。App 的 dispose 在其他退出路徑也可停止自己的 adapter。Runtime 不接管 app state、remote method 或 operation 的終局。這讓三個 app 共用程序機制，不必共用業務流程或切換整個程序的 Matplotlib backend。

`scripts/app/` 只委派組合根的 `main(argv)`。Measure MCP 所用的 GUI module 名稱由其組合根注入，不直接匯入 GUI 組合根。依賴方向見 [ADR-0072〈Lab 定義與組合根〉](0072-module-boundaries.md#lab-定義與組合根)，遠端啟動見 [ADR-0068〈分層與連線〉](0068-remote-transport.md#分層與連線)。本篇規定 standalone 啟動，不承諾嵌入 Qt host 時的 event loop 所有權，或組裝到一半失敗時的完整清理。各 hook 與 logging 的入口見 [GUI runtime](../../lib/zcu_tools/gui/README.md#process-runtime-runtimepy)，視窗顯示、adapter 與 teardown 的實際次序見 [`gui.runtime`](../../lib/zcu_tools/gui/runtime.py)。

## Measure 啟動腳本

Measure 組合根在可信 Python 腳本中擇一：不帶選項就執行框架的 [`default_startup.py`](../../lib/zcu_tools/gui/app/measure/default_startup.py)，`--script` 只執行指定腳本，`--clean` 不執行任何腳本。兩個選項互斥。自訂腳本要沿用預設行為，就自行呼叫預設腳本；`zcu_lab/` 只放使用者腳本。遠端 `connect` 只有啟動新程序才選腳本；attach 的腳本選項與拒絕條件見 [Measure MCP〈Startup scripts〉](../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)。

App 顯示視窗後在背景執行 `startup(ctx)`。Startup 持有與單次 Run、workflow 互斥的 lease。腳本仍透過一般 owner 介面開 entry、建立 tab 或安裝資源，沿用相同的驗證與操作權限。共享 dialog 與 control port 不接收 app 的啟動階段；手動和腳本使用同一套能力。腳本選用實機或模擬，GUI 不探索環境，沒有專用的模擬啟動模式。使用者 2026-10-14 選擇用主機隔離，不新增依模擬身分拒絕實體資源的政策（Git `f81847e65`）。呼叫端仍須審閱並授權可能連硬體的腳本。放行與控制權見 [ADR-0066〈問題與決策〉](0066-operation-lifecycle.md#問題與決策)及 [ADR-0070〈RPC 與 GUI 寫入〉](0070-control-identity.md#rpc-與-gui-寫入)。已完成的命令不因腳本失敗而回滾，也不改跑其他腳本。背景執行、錯誤呈現與同步命令的限制見 [Measure 的組裝流程](../../lib/zcu_tools/gui/app/measure/README.md#composition-root)與 [`StartupContext`](../../lib/zcu_tools/gui/app/measure/startup_context.py)。

**依據。** 使用者 2026-10-19 裁定腳本是一般初始化入口，模擬只是用途之一。2026-10-20 裁定 `--clean` 連預設也略過，不能與 `--script` 同用。2026-10-21 裁定預設還原由框架交付，不由 lab 修改。

## 保存與關閉

框架的 Measure 偏好只保存 Qt 外觀。重開哪些 SoC、devices、entry、point 或 tabs，由腳本決定，避免框架決定哪些領域資料值得保存。預設腳本擁有自己的 session 檔，alias 仍在工作文件，不另存進 session 檔；模板綁定也不是 session 屬性。啟動略過 tab 的原因，以及 catalog 重載時何時顯示 Retry skipped tabs，見 [Measure〈Composition root〉](../../lib/zcu_tools/gui/app/measure/README.md#composition-root)。Catalog 與 app 的責任見 [ADR-0067〈Source catalog reload〉](0067-gui-application.md#source-catalog-reload)。工作文件與作用中位置見 [ADR-0081](0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)，模板值的作者入口見 [ADR-0073](0073-measure-form-derivation.md#持久範本目錄)。

本機關窗與遠端 `app.shutdown` 進入關閉的條件不同，見 [ADR-0066 的 live handle 判斷](0066-operation-lifecycle.md#shutdown-與-device-資源)。程序清理見 [GUI〈Process runtime〉](../../lib/zcu_tools/gui/README.md#process-runtime-runtimepy)。確認 drain 後，才在 owner thread 反序執行腳本登記的 `on_close` callbacks，各一次。接著卸載 SoC，呼叫其 release，再關閉 GUI 管理的 drivers。SoC 可能還在使用 driver，所以先卸載 SoC；資源釋放也要在 logging 結束前完成。Drain 逾時保留 callbacks 和硬體，可重試。個別 callback 或資源釋放失敗會記 log，不跳過後續清理。強制 kill 不保證執行 hooks。

**依據。** 使用者 2026-10-20 裁定由腳本決定領域 session 的保存，預設腳本不另行還原 aliases。自訂腳本仍可初始化工作文件的 alias。模板綁定由呼叫端明填。預設腳本的逐項還原是 agent 的選擇，使用者 2026-11-18 過目並說明只作建議。使用者 2026-10-25 核准在結束 logging 前釋放連線。SoC 先於 driver 的順序是 designer 代裁，使用者未覆核。

Drain 的責任見 [ADR-0066〈Shutdown 與 device 資源〉](0066-operation-lifecycle.md#shutdown-與-device-資源)，registry 關閉見 [ADR-0076〈單名稱 registry〉](0076-device-activity-and-readback.md#單名稱-registry)。

### 啟動腳本交付的資源歸 GUI

全部 startup 腳本都適用同一個規則：`startup(ctx)` 返回前，自己建立的資源要交給 GUI 或自行處置。GUI 活得比腳本久，因此成功交付當下便由 GUI 負責後續替換、卸載及關窗。成功 register 的 driver 和成功 install 的 SoC 都交出所有權；交付失敗則由呼叫者處置。SoC 不必實作通用 close；安裝者可交付 release，GUI 換成另一實例或卸載後在 owner thread 呼叫一次。使用者 2026-12-15 裁定，重新安裝同一 SoC 時，省略 `release` 不會解除 GUI 原有的釋放責任。如何換用新 callback，見 [Session〈SoC 配對與釋放〉](../../lib/zcu_tools/gui/session/README.md#soc-配對與釋放)。`on_close` 只做腳本自己的收尾，例如保存檔案，不代替 GUI 關硬體。

**依據。** 使用者 2026-12-10 裁定 SoC 與 device 的所有權一致，範圍是全部 startup 腳本。模擬環境如何移交個別 driver，以及無 GUI 時由誰清理，見 [ADR-0097〈獨立模擬的組裝與清理〉](0097-simulation-environment.md#獨立模擬的組裝與清理)與 [simulators〈Environment ownership〉](../../lib/zcu_tools/simulators/README.md#environment-ownership)。
