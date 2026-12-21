**讀者：** lab-author、agent。依序擴充元件、entry、實驗、recipe 與 workflow。

# zcu_lab 擴充教學

教學假設你會 Python 和 Pydantic。開始前讀 [Lab POLICY](../POLICY.md)，完成前一篇的註冊與資料準備後再往下做。

1. [新增 component](01-components.md)：註冊 kind，讓表單用 `$role.field` 讀取元件參數。
2. [用 startup 建立 entry 與 aliases](02-startup-and-entry.md)：選擇腳本與 entry template，建立 point，核對重開時保留的資料。
3. [新增實驗與 GUI 表單](03-experiment.md)：從實驗範例開始改 core、Form 和 adapter，在 New Tab 找到新入口。
4. [加入 MCP recipe](04-recipe.md)：為新 adapter 串接 Run 與保存，再[離線驗證](04-recipe.md#5-離線驗證-recipe-流程)。
5. [撰寫逐點 workflow](05-workflow.md)：用顯式 Scope 執行步驟，同步提交已取得的 point record。

## 查既有契約

- 查元件名稱和接線，讀 [Components](../components/README.md)。查實驗註冊，直接看 [definitions.py 與 New Tab](03-experiment.md#6-在-definitionspy-註冊再從-new-tab-開啟)。
- 找共用表單初值或寫回工具，從 [v2 作者入口](../v2/README.md#reading-routes) 選 Measure support。
- 查 [Lab Recipe 慣例](../recipes/README.md)或[框架的 Recipe 作者 API](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#作者-api)。逐點保存則看 [Workflow 作者入口](../workflows/README.md#撰寫-async-workflow)。

框架與 Lab 的依賴方向見 [ADR-0072〈Lab 定義與組合根〉](../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)，啟動腳本與資源交接見 [ADR-0064](../../docs/adr/0064-process-startup.md)，流程的 await 與取消規則見 [ADR-0095](../../docs/adr/0095-workflow-recipe-cooperation.md)。
