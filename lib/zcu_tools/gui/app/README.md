**讀者：** framework-dev、agent。查找 GUI app 的入口、組合根和共用接縫。

# GUI applications

## App owners

| 入口 | 這裡能查到什麼 |
| --- | --- |
| [Measure](measure/README.md) | 實驗與 workflow tabs 的執行、保存與寫回。 |
| [Fluxdep](fluxdep/README.md#quick-start) | 從光譜採點、擬合到匯出 predictor。 |
| [Dispersive](dispersive/README.md#quick-start) | 用光譜與 predictor 擬合 dispersive 參數。 |
| [Analysis project（共用模組）](analysis_project/README.md#fluxonium-元件與分析目標) | 選取既有 entry 與 fluxonium 元件；不是可啟動的 app。 |

在 repo 根的 [`apps/`](../../../../apps/README.md) 找 launcher 與 lab 定義的注入點。框架與 lab 的匯入方向見 [ADR-0072〈Lab 定義與組合根〉](../../../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

## 共用接縫

App 的 Controller 把前端命令交給 app owners，State 保存已提交結果。[ADR-0067〈Session、狀態與協作〉](../../../../docs/adr/0067-gui-application.md#session狀態與協作)說明命令與投影的分工。[ADR-0068〈問題與選擇〉](../../../../docs/adr/0068-remote-transport.md#問題與選擇)說明 Measure 為何不為 RPC 另存一份狀態。

查量測的 context、硬體和 operation 接縫，讀 [session 的組裝規則](../session/README.md#關鍵設計)。查分析 app 可以共用哪些 entry 操作、哪些留在 app，讀 [ADR-0072〈分析 app 的 entry/component owner〉](../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。
