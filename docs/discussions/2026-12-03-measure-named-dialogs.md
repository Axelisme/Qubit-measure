---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../adr/0068-remote-transport.md#measure-具名視窗
  - ../adr/0070-control-identity.md#measure-predictor
basis:
  repo_commit: f800beb2d91800a8acdfc7064baabc1b916ddb5f
  external_sources: []
---

# Measure 具名視窗的遠端開啟與取圖

## 結論

使用者選擇讓全部具名視窗共用開啟與取圖介面。Predictor 在 Remote 時可開啟查看，本機不能改草稿或另存。介面與權限分別寫入 [ADR-0068](../adr/0068-remote-transport.md#measure-具名視窗) 及 [ADR-0070](../adr/0070-control-identity.md#measure-predictor)。

## 問題

Measure 有具名視窗 registry，但 agent 無法請 GUI 顯示其中的視窗，也無法把畫面帶回 MCP 回覆。最初的提案只處理 backlog 舉例的 Predictor 與 FAST-DRAG designer。使用者問：「1為什麼只要支援兩種，明明有那麼多種dialog，為什麼要設計行為不一致？」

## 選項與比較

- 個別公開兩種視窗。交付範圍較窄，但會留下第二份名單，無法以同一方式檢查 Entry、SoC 等視窗。
- 以 GUI 的 `DialogName` 公開七種。這些視窗已經共用 registry。開啟可沿用 `rpc_call`；取圖由專用工具附 PNG，避免 agent 從文字解碼。這遵循 ADR-0068 的 GUI catalog 與 MCP 回覆分工，也保留 ADR-0070 的 holder 檢查和主視窗唯讀投影。

## 未採用的選項

沒有採用兩視窗名單。原始兩種名稱是例子，同屬具名 registry，沒有不同的開啟或擷取契約。也沒有把範圍擴到任意 Qt 視窗，因為那些視窗沒有具名 registry 身份，modal prompt 仍由既有交互流程管理。

## 留下的問題

本次不增加遠端編輯 dialog 的介面，不變更 Predictor 的 live mode 或計算，也不觸及其他具名視窗的本機寫入條件。

## 依據

對照基準是 `f800beb2d91800a8acdfc7064baabc1b916ddb5f` 的 Measure registry 和控制權契約。修正提案問：「第 1 項若同意連 Predictor 的唯讀一起補，我就按這版規劃，不保留兩個視窗的特例。」使用者答：「第一項可以」。原始討論未入庫。

## 後記

2026-12-04，離線走查發現 Predictor 除了模型 Save as，圖表工具列也能另存圖片。兩者都會開本機儲存視窗。使用者回覆「可以」，同意 Remote 時一併停用圖片另存。縮放、切圖與 MCP 截圖不變。規則已補入 [ADR-0070](../adr/0070-control-identity.md#measure-predictor)。
