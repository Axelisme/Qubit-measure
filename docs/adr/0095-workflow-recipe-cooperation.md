---
status: accepted
---

# 0095 — Workflow 與 recipe 的協作與取消

Workflow 與 recipe 共用作者協作介面，不共用業務 owner。Agent 的入口與介入點見 [ADR-0075〈四層〉](0075-agent-interface-layers.md#四層)，Engine、journal 與 iteration 保存見 [ADR-0062](0062-experiment-workflow.md#iteration-目錄與保存責任)。Workflow 根 Stop 的寫入順序見 [ADR-0062〈一個 run 的 operation〉](0062-experiment-workflow.md#一個-run-的-operation)。

## Async 協作與控制命令

**規則。** 作者用原生 `async def`／`await`。`experiment.script_host.ScriptHost` 在 caller 的 worker 執行同一條作者 coroutine，不在 RPC 或 Qt owner thread 執行；作者的 `finally` 與 executor drain 完成才交終局。框架提供等一般工作的 `call` 與等答覆的 `ask`。`run_core` 組合能力、轉接 core；作者決定流程與要記錄的 completion。Host 不接管 GUI scheduler、operation owner 或 lease。見 [`ScriptHost` 的根 Scope 與同步記錄 hook](../../lib/zcu_tools/experiment/script_host.py)、[ScriptHost 的 call、控制 callback 與收尾契約](../../lib/zcu_tools/experiment/README.md#shared-async-script-host)與 [lab 的 await 靜態限制，含並行等待](../../tools/README.md#lab-script-await-guardrail)。

`ask` 留在原 coroutine 等對應 request 的有效答覆；錯答不消耗問題，無人答不套預設。Workflow 作者可在自己編排的步驟間用 [`await env.ask(...)`](../../lib/zcu_tools/experiment/workflows/README.md#ask-與顯示) 提問，即使這些步驟同屬一個實驗。GUI 與 MCP 讀[同一個 pending question](../../lib/zcu_tools/gui/app/measure/remote/README.md#workflow-namespace)；recipe 的 Ask 由 MCP 交付。根 Stop 可中斷等待。MCP 回答、確認、等待與續等的分工另見 [ADR-0075〈Recipe 等到下一個交接〉](0075-agent-interface-layers.md#recipe-等到下一個交接)。外部可主動請求停止，或調整 workflow tunables；回答與互動分析的 `done` 則回應作者已提出的交接。Tunables 在作者下次讀 `tun.current` 時生效，不改進行中的 operation 的科學參數。

分析的錯誤要交給作者，而不是由 frontend 判別意味。GUI 把 `core.analyze` 的例外交成 failed outcome，MCP 將原錯誤文字包在 `GuiRpcError` 交給 recipe，不重建原例外型別。由作者決定能否保存、跳過或重試。框架不加 `failure_kind` 或替失敗填預設訊息。只有把例外轉成 failed outcome 時取 `repr(error)`；已有理由字串則保留原字串。這不規定 event、UI 狀態或 log 的文字。數值層的具名例外見 [`AnalysisFailed`](../../lib/zcu_tools/analysis/failure.py)。[Experiment 的公開入口](../../lib/zcu_tools/experiment/__init__.py)不重新匯出它，fitting 也不反向依賴 Experiment。見 [Measure RPC 在 Run scope 節末的 Analyze 終局](../../lib/zcu_tools/gui/app/measure/remote/README.md#run-scope-control)、[OperationOutcome 的錯誤轉換](../../lib/zcu_tools/gui/session/operation_handles.py)、[recipe 收到的錯誤](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#取消與錯誤)與 [fitter 在同程序拋出的例外](../../lib/zcu_tools/analysis/fitting/README.md#fitting-helpers)。

**依據。** 使用者 2026-10-31 裁定框架不辨認分析例外的原因，2026-11-01 裁定顯示原例外的 `repr`（Git `43813fba3`、`c6a685be5`）。使用者 2026-10-12 裁定[無人回答就等待](../discussions/2026-10-12-agent-interface-layers.md#討論中使用者的判斷與修正)。使用者 2026-10-22 選擇[原生 async](../discussions/2026-10-22-workflow-single-generator.md#後記2026-10-22)，因使用者預期作者較熟悉 Python 語法，較易上手。使用者 2026-11-01 裁定框架、helper 與作者的分工，並去掉 Pause／Resume，讓 `waiting` 只表示等答案，不表示可恢復暫停。

## 顯式 Scope 與取消出口

**規則。** `experiment.Scope` 以顯式 parent 劃分活躍工作，作者用 `with` 或迭代管理壽命，不能依靠隱含的 current scope。底層 driver 和 clock 的合作停止介面只用 `scope.stop` 提供的停止能力，不接收整個 Scope 或解讀腳本控制樹。取數 runtime 將停止查詢交給 acquire，不交給 `TimelineBuilder`，見 [Experiment runtime〈Stop 與 Retry〉](../../lib/zcu_tools/experiment/v2/runtime/README.md#stop-與-retry)。停止是讓目標儘快合法結束，不再為它排工作；只傳遞 reason，不靠 reason 選擇流程。停止訊號向下，不由子孫反推父層資料是否完整。

根取消在 call 或 Ask 的邊界交付普通 `ScriptCancelled`，不 cancel 作者 task。已開始的 call 先合作 drain 並交付完成事實，讓作者能在同一 worker 收尾保存；真實工作、記錄或清理錯誤不因根取消而吞掉。終態由各業務 owner 交付；Host 的取消狀態不是 workflow 或 recipe 的終局。根以下的停止只影響目標工作：正常回傳照交付，例外原樣傳出，作者決定保存、跳過或重試。確認停止請求不等於完成清理。GUI 單次 Run 的 Stop 與終局是另一項契約，見 [ADR-0066〈取消與互動〉](0066-operation-lifecycle.md#取消與互動)。請求事實由入口 owner 記錄，Host 不追蹤個別 operation 的 `stop_requested`。具體 scope 型別與停止範圍見 [`Scope.cancel` 的匹配與鎖](../../lib/zcu_tools/experiment/scope.py)及 [ScriptHost 與 Scope](../../lib/zcu_tools/experiment/README.md#shared-async-script-host)，recipe 取消時哪些資料留在 tab、哪些已進保存收尾，見 [Measure MCP〈取消與缺參〉](../../lib/zcu_tools/mcp/measure/execution.md#取消與缺參)。

**依據。** 使用者 2026-10-22 裁定[採用顯式 Scope 與結構化壽命的理由](../discussions/2026-10-22-explicit-scope-contract.md#為什麼改邊界)。使用者 2026-10-31 確認停止原因只轉交、一般工作例外原樣傳出，2026-11-01 把停止定為儘快合法結束該 Scope。

## 路徑、選擇器與跨 process 投影

**規則。** 路徑由活躍 scope 的父子鏈產生。同 parent 的序號只在當前樹有意義。選擇器在存活子樹找唯一匹配，不猜最新；多筆匹配時回候選，不替 caller 選；只有葉節點能用完整路徑精確指定，不能把每個候選路徑直接貼回。目前位置只用 `live_paths` 一個欄位表示，每個存活的葉各一條完整路徑。取消回條說明有沒有接受與原因，不帶位置。路徑語法與讀取方式見 [Scope 的讀取與選擇器](../../lib/zcu_tools/experiment/README.md#shared-async-script-host)。

Recipe 和 GUI Run 各擁有自己的樹。MCP 把當前 GUI Run 的尾段接到本地 operation 路徑，選到 GUI 尾段才用當前 Run handle 轉交 GUI owner，recipe 的本地節點由自己的 host 處理。兩邊各自核對，不承諾跨程序原子性。要精確取消先前看到的 Run，用該 op handle；不能用 execution 內的序號跨 Run 識別，舊 handle 不會命中下一個 Run。見 [Measure MCP 的取消選擇器](../../lib/zcu_tools/mcp/measure/execution.md#取消與缺參)、[MCP 的 GUI 尾段投影](../../lib/zcu_tools/mcp/measure/execution.md#跨程序投影)及 [Measure RPC〈Run scope control〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#run-scope-control)。

**依據。** 路徑沿用使用者 2026-10-22 的[顯式 Scope 決策](../discussions/2026-10-22-explicit-scope-contract.md#當時的路徑與目錄)。跨程序各由資源 owner 核對，避免讓 recipe 的局部序號取消另一場 Run。使用者 2026-12-20 裁定位置只留 `live_paths`。另一個只報到第一個分岔的字串欄位，在沒有並行時內容相同，有並行時又可由 `live_paths` 算出，讀者卻得先分清兩者。

## 通用契約只有 ask 與正常結束

**規則。** 腳本對 agent 的通用協作契約只需要 `ask` 與正常結束。寫回題、輸入題及互動流程的便利操作留給 helper；helper 不好用就修 helper，不限制整條流程依序提問的次數、順序或題型。這是 Host 的協作契約。寫回題的作者入口見 [Recipe〈作者可呼叫的操作〉](../../zcu_lab/recipes/README.md#作者可呼叫的操作)；缺參的終局見 [Measure MCP〈取消與缺參〉](../../lib/zcu_tools/mcp/measure/execution.md#取消與缺參)。`ScriptHost` 同時只保留一個待答問題。等待一般工作不是提問，停止與取消則是 host 控制。需要新的協作原語，例如讓 agent 主動通知腳本，才由使用者重新裁定。

**依據。** 使用者 2026-11-19 就 recipe 裁定保留單一 `ask`，決定修 helper 而非改原語，見 [寫回 helper 分開出題的案例](../discussions/2026-11-19-recipe-ask-helpers.md)。Recipe 與 workflow 共用同一協作介面，不把寫回語義放入 ScriptHost。
