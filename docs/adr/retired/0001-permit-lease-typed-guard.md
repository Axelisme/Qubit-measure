---
status: retired
---

# 0001 — Domain guard 與 OperationLease 分離

## 現況

Permit 為何移除，以及 admission、RunInputs 與 lease 的現行分工，見 [ADR-0066〈問題與決策〉](../0066-operation-lifecycle.md#問題與決策)；[typed Permit 摘錄](typed-permit-proof.md#現況)記錄移除 Permit 與當時接替的檢查入口，包含已退役的 cfg revision 參數。

## 分界與取捨

最初要求受保護的 service 接受 Permit，不接受裸 tab ID；Permit 由 `GuardService` 檢查後發出，不必釋放。舊版有四個只帶 tab ID 的 frozen Permit，另有帶執行資料的 `RunPermit`。原設計見 Git `dc74c1e08`，改成直接檢查見 `266b3e314`。當時 Analyze／Post 的 capability 檢查尚未全部集中。
