---
date: 2026-07-12
status: retired
---

# 0053 — Owner scheduler seam 與 hardware gate presence

2026-07-12 凍結的契約以 `OwnerScheduler` 取代 `MainThreadDispatcher(QObject)`，把 Qt 投遞留在 runtime adapter。當時的 headless 驗證以子程序阻擋 Qt imports，不建 `QApplication`，走完成功與取消兩條執行路徑。當時的規則與驗證描述見 Git `65ce6a2f3`。Presence 則補足互斥拒絕以外的資訊。現行規則分別由下列 ADR 維護。

- State 的單一 owner、`OwnerScheduler` 與 executor 的投遞分界：[ADR-0088〈OwnerScheduler port〉](../0088-gui-state-owner-and-versions.md#ownerscheduler-port)。
- 互斥資料、發起者與佔用時間：[ADR-0066〈Hardware gate presence〉](../0066-operation-lifecycle.md#hardware-gate-presence)。
- Domain owner 定義 completion facts，app 組裝訂閱。程序內 fact 與 View reaction 如何分工，見 [ADR-0067](../0067-gui-application.md#adapter-capability-與事件) 的〈Adapter capability 與事件〉；要查 operation handle 的終局則見 [ADR-0066〈取消與互動〉](../0066-operation-lifecycle.md#取消與互動)。
