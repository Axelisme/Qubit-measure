---
status: draft
---

# GUI 訂閱端的事件收合

## 現況

GUI 沒有依 payload type 和 tab 收合 reaction 的共用 coordinator。fact 與 UI reaction 的分工見 [ADR-0067](../0067-gui-application.md) 的〈Adapter capability 與事件〉；bus 與遠端觀察的分工見 [ADR-0068〈事件與錯誤〉](../0068-remote-transport.md#事件與錯誤)。

以下是舊提案提到的局部接線，不是實作驗證：`CfgFormWidget` 收合同一 tick 內的整棵 snapshot，validity 仍逐次即時回饋；舊 remote 編碼和投遞只在有訂閱者時執行。兩者都不是 GUI 訂閱的通用 coordinator，不能用來推定目前的表單或遠端介面。

## 待實作邊界

同一個 event-loop tick 內，GUI 訂閱端可依 payload type 與 tab 只做一次 reaction，減少重複重畫或同步 View。收合的是前端反應，不是 domain commit；必要提交仍按原順序完成。Bus 保持同步，不加 timer。這個功能不要求 transport 批次 flush，不核准 replay buffer、Web 事件服務或新的高頻 wire channel。原紀錄沒有寫哪些 payload 可合併、單次 reaction 用哪一份資料、沒有 tab 的事件如何處理，或 reaction 中再收到事件歸哪一批。

**依據。** 原事件歸因決策留下 subscriber-side coalescing 目標，表單的改法與擬沿用的 remote 接線見[退役 ADR-0052〈Subscriber-side coalescing〉](../retired/0052-event-meta-and-frontend-attribution.md#subscriber-side-coalescing)。原確認日期未記錄。使用者 2026-11-18 過目，確認這是 agent 的建議，不是使用者裁定，只作為參考先例。

## 轉正條件

收合機制接入 GUI reaction 後，驗證同一 tick 內同型、同 tab 只反應一次，且必要 commit 的順序不變。驗證通過才把 GUI reaction 規則寫入 ADR-0067，不把前端去重搬進 transport。
