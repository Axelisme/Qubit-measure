---
status: draft
---

# GUI 裝置斷線與 factory 清理

本稿只處理連線失敗的清理與 GUI factory 的關閉。一般斷線與整批關閉不在本稿範圍，現行路徑見 [DeviceService 的關閉接縫](../../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)。

## 待實作邊界

連線失敗時，[`DeviceService._cleanup_failed_connection`](../../../lib/zcu_tools/gui/session/services/device.py)在本次登記成功時按名稱移除登記，再直接關閉拿到的 driver；登記未成功時不移除登記，也會直接關閉拿到的 driver。清理須依 driver 身分分辨三種情況：未登記的新 driver 由本次連線收尾；已成功登記的 driver 經 registry 關閉；因已有同一 driver 而登記被拒，不關 registry 原有的 driver。登記時如何核對身分，以及 factory 的關閉順序，見 [DeviceManager 契約](../../../lib/zcu_tools/device/README.md#devicemanagermanagerpy14)。本文沒有記哪一層清理建構途中尚未交付的 session。

[YOKO 的 GUI 連線 adapter](../../../lib/zcu_tools/gui/session/devices/yoko.py)與 [SGS100A 的 GUI 連線 adapter](../../../lib/zcu_tools/gui/session/devices/sgs100a.py)各自建立 `pyvisa.ResourceManager()`，目前沒有 GUI 關閉這些 factory 的保證。GUI factory 關閉須符合前述 DeviceManager 契約。

**依據。** 使用者 2026-12-15 裁定草稿只保留這兩個尚未完成的缺口。

## 轉正條件

- 驗證連線失敗只清理本次接管或新建的資源；建構未完成時，owner 不靠 registry 登記也能清理已開的 session。
- 確認 GUI 的 `ResourceManager` owner，驗證它遵守前述 factory 關閉順序。
- 清理不擴大 [DeviceService 的斷線副作用邊界](../../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)。
