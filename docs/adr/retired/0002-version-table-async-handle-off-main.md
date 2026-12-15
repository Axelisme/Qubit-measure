---
status: retired
---

# 0002 — 並發感知：資源版本表與 off-main blocking handler

版本、RPC 等待與工作追蹤分別有自己的 owner。現行設計見下列入口。

- 資源版本的提交與用途：[ADR-0088〈資源版本表〉](../0088-gui-state-owner-and-versions.md#資源版本表)。
- RPC 逾時後的重送限制見 [ADR-0068〈Method 與一致性〉](../0068-remote-transport.md#method-與一致性)；已知 handle 時如何續等，見 [Measure MCP〈Device setup 的等待〉](../../../lib/zcu_tools/mcp/measure/README.md#device-setup-的等待)。要查哪些 handler 不在 owner thread 跑，見 [Measure RPC〈Authority and dispatch〉](../../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。
- Handle 與 lease 的現行分工：[ADR-0066〈問題與決策〉](../0066-operation-lifecycle.md#問題與決策)；只想查 handle 回什麼、逾時會不會取消，見[〈取消與互動〉](../0066-operation-lifecycle.md#取消與互動)。

## 2. Operation handle（歷史設計）

查 Handle 與排他租約的早期設計，見 [Operation handle 舊模型](operation-handle.md#2-operation-handle歷史設計)。

## 舊版查找

舊 `device.wait_setup` 與當時的 origin tracking 見 Git `1e91a3538`；[ADR-0068〈Method 與一致性〉](../0068-remote-transport.md#method-與一致性)說明為什麼等待要離開 owner loop。[ADR-0088〈資源版本表〉](../0088-gui-state-owner-and-versions.md#資源版本表)列版本表接替 origin guard 的 Git 線索。Agent 事件工具的移除見 `a42cb447b`；後來的 per-connection seen guard 見 `572023951`。舊方案比較見 Git `dc74c1e08` 的 ADR-0002。原始討論未入庫。
