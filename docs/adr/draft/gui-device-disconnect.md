---
status: draft
---

# GUI 裝置斷線與 factory 清理

現行單名規則見 [ADR-0076〈單名稱 registry〉](../0076-device-activity-and-readback.md)。Registry claim、部分失敗及 notebook caller 的 factory 關閉順序見 [DeviceManager 契約](../../../lib/zcu_tools/device/README.md#devicemanagermanagerpy14)。[ADR-0066〈Shutdown 與 device 資源〉](../0066-operation-lifecycle.md#shutdown-與-device-資源)規範清理前須等哪些工作，及 disconnect 不能證明哪些硬體狀態。啟動腳本交給 GUI 的 driver 如何移交見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](../0064-process-startup.md#啟動腳本交付的資源歸-gui)；本稿只補 GUI teardown 的缺口。

## 待實作邊界

GUI 的正常關閉及失敗清理都須符合上列 `DeviceManager` 契約；GUI 建立的 `ResourceManager` 也須按同一先後順序關閉。關閉它與呼叫 driver 建構函式是兩件事。

GUI 尚未證明每條清理路徑皆由 registry 協調。例如 [`DeviceService._cleanup_failed_connection`](../../../lib/zcu_tools/gui/session/services/device.py) 會在建構或註冊後失敗時自行清理，也可能需要清理從未註冊的 driver。本文沒有記載 driver 建構函式未交出 driver 就拋錯時由哪一層清理已開 session，或關窗後誰能處置斷線失敗。[YOKO 的 GUI driver 建構入口](../../../lib/zcu_tools/gui/session/devices/yoko.py)與 [SGS100A 的 GUI driver 建構入口](../../../lib/zcu_tools/gui/session/devices/sgs100a.py) 會新建 `pyvisa.ResourceManager()`；目前沒有由 GUI 保證關閉這些 factory 的契約。

**依據。** 原核准的日期與使用者答覆未記錄；registry 部分以 [ADR-0076](../0076-device-activity-and-readback.md) 的單名稱規則為準。

## 轉正條件

- 核實正常 disconnect、整批關閉與失敗清理都維持 registry 的關閉契約。不能把已由 registry 管理的 driver 當成未登記資源直接清理。
- 釐清每個 GUI `ResourceManager` 的 owner。驗證 factory 在所管 sessions 關閉後才清理，且建構失敗時仍能獨立清理未註冊的 session。
- 清理不擴大 [disconnect 的副作用邊界](../0066-operation-lifecycle.md#shutdown-與-device-資源)。
