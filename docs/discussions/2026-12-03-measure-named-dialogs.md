---
date: 2026-12-03
status: active
superseded_by: null
related:
  - ../adr/0068-remote-transport.md
  - ../adr/0070-control-identity.md
basis:
  repo_commit: f800beb2d91800a8acdfc7064baabc1b916ddb5f
  external_sources: []
---

# Measure 具名視窗的遠端開啟與取圖

## 結論

2026-12-03，使用者選讓 measure 的全部七種具名視窗走同一個開啟及取圖介面。Predictor 在 Remote 模式可查看，本機不能改草稿或另存模型；圖表另存的限制是翌日補的。開啟與取圖見 [ADR-0068〈Measure 具名視窗〉](../adr/0068-remote-transport.md#measure-具名視窗)，Predictor 權限見 [ADR-0070〈Measure Predictor〉](../adr/0070-control-identity.md#measure-predictor)。

## 為什麼用 GUI 的名單

Measure 當時有具名視窗 registry，agent 卻不能請 GUI 顯示它們或把畫面帶回 MCP。最初只提工作清單舉例的 Predictor 和 FAST-DRAG designer。使用者問為什麼其餘視窗不同行為。兩種只是例子，與 Entry、SoC 等沒有不同的開啟或擷取契約；若只公開這兩種，就得維護第二份名單，其他視窗也不能用同一介面檢查。使用者最後選沿用 GUI registry 的 `DialogName`，開啟用既有 `rpc_call`，專用取圖工具附 PNG，不讓 agent 從文字解碼。這沿用 GUI catalog 與 MCP 回覆的分工，也保留 holder 檢查及主視窗的唯讀投影。七種名稱見 [GUI 的 DialogName 定義](../../lib/zcu_tools/gui/app/measure/remote/dialogs.py)；agent 如何查名、開窗和擷取見 [Measure MCP〈具名視窗〉](../../lib/zcu_tools/mcp/measure/README.md#具名視窗)，底層回覆及錯誤見 [Measure RPC〈Named dialogs〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#named-dialogs)。

選的是有 registry 身分的視窗，不是任意 Qt 視窗。Modal prompt 仍由原互動流程管理。沒有增設遠端編輯 dialog 的方法，也沒改 Predictor 的 live mode 或計算、其他具名視窗的本機寫入條件。至於具名視窗的明確開啟操作與一般操作是否應移動 GUI 焦點，分屬上列 ADR-0068 的具名介面和 [ADR-0075〈不遷就 GUI 的操作方式〉](../adr/0075-agent-interface-layers.md#不遷就-gui-的操作方式)的呈現規則，本次沒有改後者。

對照依據是 frontmatter 所列 commit 的 Measure registry 和控制身份契約，原始討論未入庫。

## 後記（2026-12-04）

離線走查發現 Predictor 的模型 Save as 和圖表工具列另存圖片都會開本機儲存視窗。使用者同意 Remote 模式也停用另存圖片；縮放、換圖和 MCP 截圖不變。權限隨即補入上述 ADR-0070。
