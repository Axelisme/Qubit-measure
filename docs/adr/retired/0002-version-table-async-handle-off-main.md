---
status: retired
---

# 0002 — 並發感知：資源版本表與 off-main blocking handler

版本、RPC 等待與工作追蹤分別有自己的 owner。現行設計見下列入口。

- 資源版本的提交與用途：[ADR-0088〈資源版本表〉](../0088-gui-state-owner-and-versions.md#資源版本表)。
- RPC 逾時後的重送限制見 [ADR-0068〈Method 與一致性〉](../0068-remote-transport.md#method-與一致性)。已知 handle 時用 [Measure MCP〈Runtime 與回覆〉的 `wait(op=...)`](../../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)續等；[〈Device setup 的等待〉](../../../lib/zcu_tools/mcp/measure/operations.md#device-setup-的等待)只說明固定工具的逾時。要查哪些 handler 不在 owner thread 跑，見 [Measure RPC〈Authority and dispatch〉](../../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。
- Handle 與 lease 的現行分工：[ADR-0066〈問題與決策〉](../0066-operation-lifecycle.md#問題與決策)；要查工作終局與取消的分工，見[〈取消與互動〉](../0066-operation-lifecycle.md#取消與互動)。RPC 等待的逾時、終局與再次等待限制見 [Measure RPC〈Operation lifecycle〉](../../../lib/zcu_tools/gui/app/measure/remote/README.md#operation-lifecycle)。

## 2. Operation handle（歷史設計）

查 Handle 與排他租約的早期設計，見 [Operation handle 舊模型](operation-handle.md#2-operation-handle歷史設計)。

## 舊版查找

舊 `device.wait_setup` 與當時的 origin tracking 見 Git `1e91a3538`；[ADR-0068〈Method 與一致性〉](../0068-remote-transport.md#method-與一致性)說明為什麼等待要離開 owner loop。Git `3c2ce256e` 記錄以資源版本取代 origin／change-buffer；`572023951` 的 ADR-0002 記錄後來將 seen 檢查移到 GUI，按連線記錄。控制權接替 seen 檢查的線索見 [ADR-0088〈資源版本表〉](../0088-gui-state-owner-and-versions.md#資源版本表)。Agent 事件工具的移除見 `a42cb447b`。舊方案比較見 Git `dc74c1e08` 的 ADR-0002。原始討論未入庫。
