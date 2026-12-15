---
status: retired
---

# 0002 — 並發感知：資源版本表與 off-main blocking handler

版本、RPC 等待與工作追蹤分別有自己的 owner。現行設計見下列入口。

- 資源版本的提交與用途：[ADR-0088〈資源版本表〉](../0088-gui-state-owner-and-versions.md#資源版本表)。
- RPC 逾時後的重送限制與可續等的例子，見 [ADR-0068〈Method 與一致性〉](../0068-remote-transport.md#method-與一致性)及[〈分層與連線〉](../0068-remote-transport.md#分層與連線)。要查哪些 handler 不在 owner thread 跑，見 [Measure RPC〈Authority and dispatch〉](../../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。
- Handle 與 lease 為何分開：[ADR-0066〈問題與決策〉](../0066-operation-lifecycle.md#問題與決策)；只想查 handle 回什麼、逾時會不會取消，見[〈取消與互動〉](../0066-operation-lifecycle.md#取消與互動)。

## 2. Operation handle（歷史設計）

[Operation handle 舊模型](operation-handle.md#2-operation-handle歷史設計)記錄早期 runner 如何分開建立 handle 與選用的排他租約。

## 舊版查找

舊 `device.wait_setup` 阻塞 Qt event loop，使完成 signal 無法送達。移出等待的修正與當時的 origin tracking 見 Git `1e91a3538`；版本表接替 origin guard 見 `3c2ce256e`。Agent 事件工具的移除見 `a42cb447b`；後來的 per-connection seen guard 見 `572023951`。舊方案比較見 Git `dc74c1e08` 的 ADR-0002。原始討論未入庫。
