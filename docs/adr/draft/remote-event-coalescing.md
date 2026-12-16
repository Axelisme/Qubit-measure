---
status: draft
---

# GUI 訂閱端的事件收合

## 現況

GUI 沒有依 payload type 和 tab 收合 reaction 的共用 coordinator。fact 與 UI reaction 的分工見 [ADR-0067〈Adapter capability 與事件〉](../0067-gui-application.md#adapter-capability-與事件)；bus 與遠端觀察的分工見 [ADR-0068〈事件與錯誤〉](../0068-remote-transport.md#事件與錯誤)。

## 待實作邊界

同一個 event-loop tick 內，GUI 訂閱端可依 payload type 與 tab 只做一次 reaction，減少重複重畫或同步 View。收合的是前端反應，不是 domain commit；必要提交仍按原順序完成。不在 Bus 加 timer，也不改變現有的同步投遞。這個功能不要求 transport 批次 flush，不核准 replay buffer、Web 事件服務或新的高頻 wire channel。原紀錄沒有寫哪些 payload 可合併、單次 reaction 用哪一份資料、沒有 tab 的事件如何處理，或 reaction 中再收到事件歸哪一批。

**依據。** 本稿接續[退役 ADR-0052〈Subscriber-side coalescing〉](../retired/0052-event-meta-and-frontend-attribution.md#subscriber-side-coalescing)中的 GUI coordinator 提議，同節的其他接線不在本稿範圍。使用者 2026-11-18 過目，確認這是 agent 的建議，只供參考，不是使用者裁定。

## 轉正條件

收合機制接入 GUI reaction 後，驗證同一 tick 內同型、同 tab 只反應一次，且必要 commit 的順序不變。驗證通過才把 GUI reaction 規則寫入 ADR-0067，不把前端去重搬進 transport。
