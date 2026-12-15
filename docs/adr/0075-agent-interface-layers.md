---
status: accepted
---

# 0075 — Agent 介面分層

使用者於 2026-10-16 以「都採用建議」確認歸檔。本篇記錄入口分層、recipe 與 workflow 的共用 async host、Ask 及取消契約。不新增工具、不改 method policy，也不授權硬體操作。

**關聯：** [[0068]] 的 remote 與 measure 固定工具、[[0062]] 的 workflow run、[[0063]] 的保存權威、[[0069]] 的核心與前端；控制權見 [[0070]]。

## 問題

Agent 用 Measure MCP 做量測，用腳本分析已保存的資料。Agent 需要知道從哪一層開始、在哪裡介入，以及後續步驟該去哪裡取資料。新增工具時也要知道誰負責執行與保存。

## 決策

### 四層

**規則。** 入口按執行責任與 agent 的控制粒度分四層。

| 層 | 執行責任與入口 | Agent 的控制粒度 |
| --- | --- | --- |
| L0 實驗環境與硬體 | SoC、儀器 driver、program 執行，只經 L1 的 owner 操作 | 無直接入口，使用者也不直接控制 |
| L1 GUI／Notebook | 儀器、實驗、完整 cfg、實驗參數、單次分析與保存。Agent 用 [Measure 固定工具與 RPC](../../lib/zcu_tools/mcp/measure/README.md#固定工具與-rpc) | 實驗是多步流程，agent 可在任兩步間介入 |
| L2 Recipe | [Measure recipe 工具](../../lib/zcu_tools/mcp/measure/README.md#recipe-與-execution)操作 GUI tab，可串多個 tab 與實驗 | Agent 控制輸入、接受輸出，中途只在 recipe 明確交接時協作 |
| L3 Workflow | [Measure workflow 工具](../../lib/zcu_tools/mcp/measure/README.md#workflow-tools)一次設定跨多組實驗；measure-gui 承載，步驟不經 measure tab | 作者決定 Ask 的位置，agent 也可用 Stop 與 tunables |
| [L3 跨實驗整合分析](#l3-跨實驗整合分析) | Agent 寫腳本呼叫 lib 的分析工具，不經 MCP。Fluxdep 與 Dispersive GUI 是使用者的工具 | Agent 判讀證據、選擇分析步驟；計算由分析工具執行 |

**例子。** Overnight 或 T1 over flux 用 L3 workflow；聯合擬合多次量測的資料用同層的分析腳本。

**邊界。** Notebook 是使用者的 L1 入口，agent 目前不經 Notebook。Recipe 透過 L1 owner 操作 GUI；workflow 走實驗 runtime、自行保存。Measure-gui 與 workflow 共用程序、session、RUN lease 和 MCP server，承載細節見 [Measure GUI README](../../lib/zcu_tools/gui/app/measure/README.md#workflow-hosting)。

**依據。** 使用者 2026-10-12 裁定分層及 L0 的存取邊界。見[分層討論](../discussions/2026-10-12-agent-interface-layers.md)。Recipe 依是否編排 GUI 操作來定義，不以參數少或單次實驗來定義；協作改用 async，見下文。使用者 2026-10-21 裁定由 measure-gui 承載 workflow。見 [Workflow 定位與承載](../discussions/2026-10-21-workflow-positioning-and-hosting.md)。

### L3 跨實驗整合分析

**規則。** Agent 寫腳本，直接呼叫 lib 的分析工具，不經 MCP。Fluxdep 與 Dispersive GUI 供使用者本機操作。GUI 只在進程握有 agent 無法另外取得的資源時才開遠端控制，例如硬體連線或量測 session。

**例子。** Fluxdep 與 Dispersive 讀寫的是檔案。Agent 可讀取同一批量測資料與 predictor，寫出分析結果，不必控制 GUI。Measure GUI 持有硬體連線與量測 session，agent 經 Measure MCP 操作，硬體操作仍須當次授權。

**邊界。** 這是本 repo 的長期規則，新 GUI 也用同一準則。若分析 GUI 開始持有腳本拿不到的資源，例如為 live plot 持有硬體連線，才重新評估遠端控制。若人與 agent 需要頻繁交接且檔案傳遞跟不上，重新評估檔案是否仍足以交接，再決定是否調整規則。

**否決的選項。** 保留分析 GUI 的 MCP。不需要第二個寫入者，便不需要為共用記憶體狀態維護控制身份、寫入保護、畫面跟隨及 owner 排程。以移除前的 main `480c1e279` 量測，只計 Git 追蹤的 `.py` 檔。`lib/zcu_tools/gui/app/fluxdep` 本體（不含 `remote`）有 10,037 行。`lib/zcu_tools/gui/app/fluxdep/remote` 與 `lib/zcu_tools/mcp/fluxdep` 合計 3,572 行，不含測試。從 2026-09-01 起分別按 GUI 本體與遠端層的路徑計算 commit。遠端層計數也納入 `tests/mcp/fluxdep` 與 `tests/gui/app/fluxdep/remote`。兩組 commit 去重後共 335 個，其中 213 個修改遠端層。遠端介面也不增加分析的可測性。分析邏輯在 lib 以純函式測試，GUI 只負責操作與呈現。

**依據。** 使用者 2026-12-12 裁定。原始討論未入庫。

### Agent 介入點

**規則。** L1 由 agent 選擇何時停下、讀取或修改。L2 與 L3 workflow 由腳本作者決定在哪裡交接。Recipe 與 workflow 自行推導其餘參數，只在需要判斷時以 Ask 交付問題與 answer schema。Recipe 操作 GUI tab；workflow 由 Engine 承載並持有自己的流程迴圈。兩者以 pydantic `FormModel` 宣告輸入。Recipe inputs 驗證 pydantic 與 MCP JSON schema，不渲染 GUI Form；workflow 表單由宿主提供。

**例子。** `await tab.run()` 及 `await tab.analyze(stage, result=T)` 是等工作，不是問答。互動分析以 `interactive=True` 交接 GUI tab，由 agent 用 `tab_interact` 完成選取。`await tab.ask_writeback()` 才是提問；回答不會寫入，作者接受時另呼叫同步 `tab.accept_writeback(items)`。Recipe 也可以在輸入端詢問缺少的參數。Workflow 中 `await scope.call(fn)` 等一般工作，`await env.ask(question)` 才交給 agent；交接可在實驗之間或之內。

**邊界。** 需要在 recipe 未交接的位置調整步驟時，改用 L1。跨實驗分析不由 workflow 決定介入點：程式管前置條件、計算與發布；agent 判讀證據、選下一步，可重做。Measure 的人與 agent 共駕同一份 application state，由 [[0070]] 的 holder 寫入。Recipe 的 `target`、`reuse_tab_id`、`overrides` 是各腳本按需宣告的慣例，不是基底欄位；framework 不從 inputs 讀取開 tab 或 Reset 的兩個慣例欄位。輸入型別、`open_tab` 的角色對照、`KEEP` 與依序套用 override 的失敗契約見 [Measure recipe 輸入](../../lib/zcu_tools/mcp/measure/README.md#共用輸入與自訂步驟)。

**依據。**
- 2026-10-12，使用者區分 L1 與 L2：「L1中，每個實驗更像是一組多部流程，agent可以在中間介入。L2中實驗就是一個整體，agent只能控制輸入與接受輸出。」隨後補充：「L2不是完全無法介入中間，而是中間明確需要agent時使用yield來與agent協作。」同日指出「L3的workflow也是yield來協作。」見[分層討論](../discussions/2026-10-12-agent-interface-layers.md)。
- 2026-10-21，使用者說「recipe是一組操作gui的定位，其實不只能跑一次實驗，是可以做到類似workflow的行為的」、「該統一的是使用者與作者的認知與慣例」。執行機制與實驗語義分開；使用者當時說：「recipe執行要分兩層，一層是驅動引擎，與實驗語義解耦，只負責處理yield的流程。另外一層利用前者，提供run/analysis/ask_writeback等便利語法」。輸入由作者定義：「overrides不該出現在base class中，超過負責的範疇了」。見 [Recipe 接口重設計](../discussions/2026-10-21-recipe-interface-redesign.md)。當時的 `Wait`／`Ask`／`Signal` 與原話見[三角色協定](../discussions/2026-10-21-three-role-protocol.md)，現行等待與提問改用下一節的 async 契約。
- 2026-11-19，使用者問：「為什麼overrides不能作為慣例存在？不作為base class屬性，但幾乎每個recipe都會宣告他，這樣不就沒問題了嗎？」2026-11-20 以「好，我沒問題了，全部採用建議」採用各 recipe 自行宣告、lib 提供型別。見 [logical cfg 路徑與 recipe overrides](../discussions/2026-11-20-logical-cfg-paths-and-overrides.md)。
- 2026-11-20，使用者同意 recipe 自行宣告 `target`，並追問基底：「1B 2A 3A,目前共通RecipeInputs到底有什麼？ 4A」。確認原有兩個欄位後裁決：「那reused也從基底移除好了」。見 [Two-qubit MCP recipes 的首版範圍與輸入](../discussions/2026-11-20-two-qubit-recipes.md)。

### Async 協作與控制命令

**規則。** Recipe 與 workflow 的作者使用 `async def`／`await`，共用 `experiment.script_host.ScriptHost`。Caller 以 catalog 實名建立根 Scope；`host.root` 就是該物件。Host 在 caller 指定的 worker 執行作者 coroutine 一次，完成 `finally` 與 executor drain 才返回或拋錯，不 cancel 作者 task。它不改 GUI scheduler、operation owner、RUN lease 或 drain 邊界。Workflow 框架提供 `Scope.call`、`CallContext`，lib 的 `run_core` 組合資源並轉接 core，作者使用兩者且明選保存的 completion。Device snapshot 存在 `RunRecord.metadata`，不進 operation facts，見 [[0062]]、[[0063]]。

**例子。** Workflow 自行實作同步 `acquire(cfg, *, context)`，再 `await run_core(scope, acquire, cfg)`。一般工作用 `call`，每次只執行 `fn` 一次，不自動重試。`on_completed` 在作者 worker、operation 尚存活時同步記錄完成資料，再查根取消；hook 不 await、不重入，`fn` 或 hook 的原錯誤照樣傳出。[共用 ScriptHost](../../lib/zcu_tools/experiment/README.md#shared-async-script-host)與 [workflow 的 operation 契約](../../lib/zcu_tools/experiment/workflows/README.md#operation-與控制)說明結果、資源與關閉。

**邊界。** `ask` 回具名 Answer；GUI 和 MCP 投影同一個 pending question，`request_id` 對應同一 worker 上的等待。錯誤、遲到或重複答案不消耗問題。無人回答時維持 `waiting`，不套預設、不逾時或跳過；Answer 只讓同一 coroutine 繼續一次，根 Stop 可中斷等待。Journal 記 `QuestionAnswered`，不新增 `QuestionAsked`，也不記 Pause／Resume 事件。主動命令限控制命令與步驟邊界的 tunables，不支援 Run 中改科學參數或同時等待多來源。`control(fn)` 與 cancel／answer 共用 loop 控制序列，callback 只做數微秒、記憶體內的操作，不 await、不阻塞、不做 I/O。Lab 所有 `async def` 都受 [await AST 檢查](../../tools/README.md#lab-script-await-guardrail)，它不是完整型別檢查；唯一允許從 lib await 的 helper 是 `zcu_tools.experiment.run_core.run_core`。

**依據。**
- 2026-10-12，使用者對無人回答裁決：「就卡住，有需求再加設計。」見[分層討論](../discussions/2026-10-12-agent-interface-layers.md#討論中使用者的判斷與修正)。
- 2026-10-22，使用者裁定作者改用原生 async：「我之所以多次嘗試將generator換成async/await，是因為我認為作者應該比較熟悉原生python語法，而不是框架自己定義的語法，前者上手應該會比較容易」。見 [Workflow 協作設計的後記](../discussions/2026-10-22-workflow-single-generator.md#後記2026-10-22)。
- 2026-11-01，使用者定下框架、helper、workflow 的分工：「框架提供“能力“接口，搭配helper來組合能力與轉接core介面，再來是workflow內使用以上兩者」，以「1a 2a 3我記得record不是有meta屬性欄位？ 4可以」確認具體分工。這取代 `env.run` 與 ScriptHost 單次停止追蹤。使用者也以「5a」裁定 Ask 的 journal 行為。原裁決未附入庫討論，分別見 Git `8cde241c2`、`2a710ae44`。

#### 顯式 Scope 與取消出口

**規則。** Experiment 擁有包裝 `StopSignal` 的 Scope，底層 driver、clock、program builder 只收 `scope.stop`。作者以顯式 parent 決定工作歸屬，沒有隱式 current scope。取消表示盡快合法結束目標 Scope，不再為它排新工作。Root Stop 結束腳本；下一個 call 或 ask 拋普通 `ScriptCancelled`，不是 `asyncio.CancelledError`。進行中的 call 先合作 drain、記完成事實再拋出；`fn`、recording hook 或 cleanup 的真錯誤優先。根以下停的是這次等待的工作，正常回傳照常交付，拋錯原樣傳出，由作者選擇攔錯、保存、跳過或重試。

**例子。** Workflow 用 `with env.scope(label) as scope` 或 `for item, iteration in zip(items, env.iterations())` 管 scope 壽命。Acquire 只停一次取得，schedule 停該段後續取得，iteration 跳過目前 point。作者在主迴圈 `continue`、在 point helper `return`。Point 用 `try/finally` 同步 commit 一次，不在 `finally` await，也不吞根 `ScriptCancelled`。Commit 寫 snapshot，不啟動硬體、不換 iteration。Recipe 的 `save_on_exit()` 留在原 worker，同步保存進入區塊時固定的 Run。根取消時 `report=None`，runtime 回 cancelled 與帶 `run_id`、`stop_requested`、Save 收據的 runs；`ScriptCancelled` 不記入 Host.error 或 recipe error。

**邊界。**
- 根限 workflow／recipe／run；框架與作者分別用 `branch` 和 `child` 建子層。With 或 release 收尾，release 只 detach，之後不能再建 child。Iteration generator 的 next／close 釋放前一趟／最後一趟。Recipe 無作者 iteration。Workflow 的根與 child 能力見 [workflow Scope 契約](../../lib/zcu_tools/experiment/workflows/README.md#顯式-scope-與生命週期)。Scope 不提供 run。
- `StopSignal.set` 只影響自己和子孫，reason 只保存與轉交。出生時繼承已停止的祖先，不繼承已釋放 sibling 的停止。`CallResult.stopped` 與 `Completed.facts.stopped` 只讀 operation 自己的 token，不由子孫反推停止或資料完整度。`Scope.cancel` 在自己的鎖內核對並設 token，只回 `CancelResult`，沒有 callback；ScriptHost 不追蹤單次 `stop_requested`。GUI／recipe 前端在自己的取消入口記錄該事實；workflow 由作者明填 completion。
- Workflow 根取消且 `expected=None` 時，Stop owner 先在自己的鎖內寫 `StopRequested`／manifest 並 latch，才通知 host 設 token；持久化不進 loop callback。Owner 還沒 finalization 時，即使 host 已退出，接受 Stop 仍可使終態 cancelled。其他 selector 交 host 核對，不寫 Stop 意圖。終態 workflow 對合法請求回 typed refusal，壞語法仍 fail fast；持久化失敗保留 failed 與原 cause。Host 首次根取消在自己的鎖內設 bit 並記 ack，不等 loop，重複請求回同一 ack；ack 不是已 drain。見 [workflow 控制契約](../../lib/zcu_tools/experiment/workflows/README.md#operation-與控制)。
- `run` 是 operation 的別名。Recipe 以同一 loop 回合核對並停止目前的 `tab.run`；分析、Ask 或閒置時回 `cancelled=False`、`reason="no run in progress"`，不停止下一個 operation。本地分析可選 operation；無結果的合作取消不是根取消，見[分析黑箱](#analyze-黑箱與作者的例外處理)。
- GUI Run 的 core 正常回傳就發布結果，不論停止目標。收尾畫圖、排存檔路徑或寫入 acquired 失敗時，Run 標 failed 但保留結果。Core 拋錯則 failed 且不發布 record。GUI Stop、MCP 不帶 scope 的 cancel 與 `cancel_scope("run")` 記 `stop_requested`，不以它、`cancel_requested` 或 `on_cancel` 決定 terminal。存檔的 completion stopped 另記提早結束。Failed pane 的 `source_operation_id` 與 `stop_requested` 只屬此次請求，不代表有 record。Recipe 只查同一 handle，將 GUI 的錯誤訊息原樣交給作者，不自動 Save。Notebook 計時器與作者對 partial 的責任見 [[0069]]。沒有 Pause gate、epoch 或丟棄重跑。

**依據。**
- 2026-10-22，使用者：「signal scope應該搭配有作用域保證的with以及for來規範scope範圍」「你認為signal是不是應該是顯式的？」「可以考慮讓scope成為zcu_lib/core的契約」「it.commit_dir可以對應到scope的層級與深度」。見[顯式 Scope 討論](../discussions/2026-10-22-explicit-scope-contract.md)；現行正常回傳與例外規則以後續裁決為準。
- 2026-10-31，使用者對停止通道、欄位改名與 `env.call` 例外直接傳出答「Signal可以有reason欄位可以填，但不解析，1同意 2你怎麼做？這能做到？  3可以 4a」。原裁決未附入庫討論，見 Git `76422a1cb`。當時 advisor 代裁的 ScriptHost 單次追蹤已被 2026-11-01 的三層分工取代；舊授權與設計見同一 Git 記錄，不影響前端的停止事實。
- 2026-11-01，使用者將停止定為「1是，具體來說是，盡快合法結束這個scope，2B，這算是緊急操作？所以要快 3我考慮移除這功能，太難實作了」，再以「6b 其餘採用建議」移除 Pause／Resume 並確定停止請求不決定 GUI Run 終局。原裁決未附入庫討論，見 Git `2a710ae44`。

#### 路徑、選擇器與跨 process 投影

**規則。** Scope 由父子鏈產生路徑，按同 parent 的 kind 從 1 編號；根無序號。Workflow／recipe 的根是 `workflow:<name>`／`recipe:<name>`，GUI 根是 `run`。Child 用 `kind:name#N`，無 name 省略冒號與 name，作者 label 用 `label#N`。非 `None` 的 name 不得為空或含 `#`、`/`、`:`；作者 label 不用分隔符或保留 kind。Workflow／recipe 以 catalog 實名注入根的 name，不做 fallback；operation 名由 caller 提供，不反射 callable。`active_path` 到第一個 fork 為止，沒有 fork 就是唯一葉路徑。`live_paths` 是葉路徑的 `list[str]`，不是逗號字串；GUI workflow pane 顯示兩個原生投影。

**例子。** Recipe 在 MCP process 有自己的樹，GUI Run 是另一棵樹。Recipe 在本地 `recipe:<name>/operation#N` 後接 `operation.status_scope` 讀到的 GUI 尾段，不重列 GUI 的 `run` 根。針對 schedule、acquire 或 composite 完整路徑取消時，以當前 `tab.run` handle 代理 `operation.cancel_scope`。取消回覆的 `active_path` 與 `candidates` 使用同一投影，GUI 的 `cancelled` 與 `reason` 原樣保留。

**邊界。** Cancel 搜整棵存活子樹，只接受唯一匹配，不選最新 child。Kind 可選非葉 root，未具名 GUI 的 `run` 按 kind 解析；具名 root 的完整路徑仍受葉路徑規則限制。同層同名 operation 要加 `#N`，跨 parent 仍匹配多筆就回 `ambiguous` 與候選。`expected` 須為正整數，不收 bool，和 `#N` 同填須一致；不存活或序號不符均不設 token。選擇器與拒絕理由見 [Measure MCP 取消契約](../../lib/zcu_tools/mcp/measure/README.md#取消與缺參)。兩邊各在自己的控制序列或樹鎖核對，不宣稱跨 process 原子。Execution 的 `expected` 只核對目前 GUI 根，下一 Run 可重用序號；跨 Run 精確取消要用觀察到的 op handle，舊 op 回 `scope not active`，不打到新 Run。Ack 只證明已處理命令，不證明工作或清理已 drain。

**依據。** Scope 路徑與顯式邊界源於 2026-10-22 的[顯式 Scope 討論](../discussions/2026-10-22-explicit-scope-contract.md)，使用者原話見[上一節](#顯式-scope-與取消出口)。現行跨 process 投影與 handle 核對見 [Measure runtime](../../lib/zcu_tools/mcp/measure/README.md#runtime-與回覆)。

#### Analyze 黑箱與作者的例外處理

**規則。** `core.analyze` 正常回傳就發布，拋錯就把 operation 標為 failed 並將原錯誤交回呼叫者。前端不按型別或原因分類，outcome 與 wire 不帶 `failure_kind`。成功 summary 照作者型別驗證，缺欄位不補值。分析失敗經 `OperationOutcome.from_exception` 用 `repr(error)` 轉成訊息；失敗結果拒絕缺少或空的訊息，GUI wire、MCP recipe 與 setup 不補預設。

**例子。** Fitting owner 的 `fit_func` 以 `AnalysisFailed` 回報 optimizer 不收斂或已知自由參數數目時的資料不足，不回初猜加 warning。Model callback 自己的錯原樣傳播。作者可直接從 Qt-free 的 `zcu_tools.analysis.failure` import 這個型別，決定捕捉後保存、跳過、重試或停止；未捕捉則 recipe failed。像 `ValueError()` 或 `ValueError('fit did not converge')`，顯示原 `repr`，不靠文字或型別挑選流程。

**邊界。** 子層分析合作取消且沒有結果時可回 `AnalysisResult(result=None, status="failed", reason=...)`；這不是 fitting 例外，根取消仍拋 `ScriptCancelled`。以字串原因建立的失敗保留原字串；event、UI 狀態與 log 的文字不受此規則影響。Experiment 不 re-export `AnalysisFailed`，fitting 不反向 import experiment。其他 backend 的有效性和 fallback 契約不因此全改，見 [fitting README](../../lib/zcu_tools/analysis/fitting/README.md#fitting-helpers)。

**依據。** 2026-10-31，使用者：「我可以接受analyze遇到問題就raise，但我不能接受框架識別raise的原因」。2026-11-01，使用者：「9我其實只要呈現error本身就好，比如就顯示ValueError()」，在 `repr(error)` 與「型別: 訊息」兩案選「9a」。原裁決未附入庫討論，見 Git `43813fba3`、`c6a685be5`。

#### 通用契約只有 ask 與正常結束

**規則。** Recipe 與 workflow 腳本對 agent 的通用契約只有 `ask` 與正常結束。`tab.ask_writeback`、`WritebackQuestion` 都是 helper，不限制提問的次數、順序或種類。Helper 不好用就修 helper，不擴充原語。

**例子。** Mux GE 的 Primary 與 Post 都有整筆替換同一個 mux readout module 的候選。舊 helper 把它們併入同一題，只以 name 判重，擋下合法選擇。修正是依 stage 出題，每次分析後各問一次，不改 `ask`。

**邊界。** 根停止與取消是 host 的控制命令，不是協作原語。需求不能用 `ask` 加 helper 表達時，例如需要 agent 主動通知腳本，才由使用者裁定原語設計。

**依據。** 2026-11-19，使用者：「我记得 recipe 不管是 ask 什么，底层都是基于同一个 ask。我自己认为 recipe 的通用契约就只有 ask，还有正常结束。这是一种协作式的原语，在之上架的工具都属于 helper 的范围。那现在很明显就是你这个 helper 不好用。本来 recipe 可以问任意的东西，回答任意的结果，没有什么次数或者是种类限制。」見 [Recipe 的寫回 helper 與 ask 原語](../discussions/2026-11-19-recipe-ask-helpers.md)。

### 層與層之間以共享狀態交接

**規則。** 下層寫入共享狀態，上層讀同一份狀態。Writeback 更新工作點參數與 module library；Ledger 與 Experiment Data File 的保存權威見 [[0063]]。

**例子。** [Fluxdep](../../lib/zcu_tools/gui/app/fluxdep/README.md#entry-and-export) 匯出時，符合條件才寫 predictor JSON。Fluxdep 透過 `entry.parameters()` 更新全域擬合參數。[Dispersive](../../lib/zcu_tools/gui/app/dispersive/README.md#entry-and-predictor) 從同一 entry 載入操作者選定的 predictor，使用檔內的能量與 flux frame。兩個 app 共用 [entry 選取與路徑規則](../../lib/zcu_tools/gui/app/analysis_project/README.md)，不讀 `params.json`。

**邊界。** Agent 可以讀資料做判斷，但後續實驗應取用共享狀態，不從對話帶入記住的數值。寫回需要明確接受與 provenance。

**依據。** 分層與交接的推導見[分層討論](../discussions/2026-10-12-agent-interface-layers.md)，使用者 2026-10-16 以「都採用建議」確認歸檔。

### Agent 編輯規則

**規則。** Agent 改作用中的 `parameters.yaml`、`library.yaml`、`aliases.yaml` 這三份持久文件時，直接編輯檔案，再呼叫 `context.reload(path, expected_revision)`。作用中的三份文件由 GUI 目前開啟的 entry 決定。Entry 是用 `entry.new` 或 `entry.open` 開啟的工作區，有一組 global 檔案，也可以有多個工作點（point）。未選 point 時用 global 檔案，選了 point 之後整組換成該 point 的檔案。`expected_revision` 是編輯前已安裝的 revision，可以從 `entry.info` 或 `status` 讀到。Reload 會改變 GUI 已安裝的內容，所以 agent 必須是 holder，即目前持有 GUI 控制權的一方，見 [[0070]]。RPC 沒有這三份文件的寫入方法。檔案裡引用既有條目時寫 library key 字串，用 inline 時寫 Spec 內容本身，不寫 GUI 表單的選項或包裝層。

新建 library 條目時，agent 先用 `context.ml_list_roles` 選範本，再呼叫唯讀的 `context.ml_render_role(role_id)`。回覆包含存檔形狀的內容、條目該放的分組（`pulses`、`readout`、`reset`、`gates` 或 `waveforms`），以及還缺的欄位。Agent 補齊欄位，把內容寫進 `library.yaml`，再 reload。

Agent 傳給 API 的路徑參數一律寫成陣列。字串段是欄位名或 mapping key，字串裡的點不拆開；整數段是清單索引。回覆與錯誤裡的路徑也是陣列，可以直接貼回請求。

**例子。** 要把 Q1 的 `pi_amp` 改成長度 5.0 的 const 波形，agent 在 `library.yaml` 的 `components.Q1.pulses.pi_amp` 下寫 `waveform: {style: const, length: 5.0}`，再 reload。改用既有波形時寫 `waveform: Q1.waveforms.base`。讀 metadata 裡名為 `fit.r2` 的 key 時寫 `context.snapshot(path=["library", …, "metadata", "fit.r2"])`，`"fit.r2"` 是一整段。Recipe override 是 agent 啟動 recipe 時一併傳入的欄位修改，寫成 `{"path": ["tones", 2, "drive", "waveform"], "select": "Inline: cosine"}`。

**邊界。** 範圍是全 repo 的 agent 入口，效期是長期規則。
- 下列路徑維持點字串：值裡的表達式與 alias 連結，例如 `{"expr": "$qubit.freq"}` 與 `$alias.field`；`tab.parameter_read` 的 `paths` 與 `module_refs`，它們和表達式用同一套參數查詢語法；lab-author（擴充 `zcu_lab/` 的人）用的 Python API，即 RecipeTab 的 `set`／`select`／`command`／`read`、`read_parameter` 與 `Template.set`／`Slot.set`。
- 本節只管 agent 的入口。使用者在 GUI 裡的操作，即 Inspect 修改 library 條目、New 新建條目與寫回 Apply，以及 recipe 程式內部的寫入，仍經 GUI 內負責該文件的 owner 程式寫入，不經 agent 的檔案編輯。
- GUI 草稿（tab cfg、workflow plan 與 tunables、寫回項目）不是持久文件，不寫成檔案，改用[〈Agent 草稿工具〉](#agent-草稿工具)的三個工具。
- `context.ml_render_role` 回覆裡的分組可能改變。使用者 2026-12-05 表示分組機制礙事、預計日後移除，沒有說明具體原因；這是預期，不是裁定，也還沒排定時間。移除時回覆跟著改。
- Reload 的驗證、revision 與 holder 規則見 [[0081]]；操作步驟見 [Point 檔案讀寫](../../lib/zcu_tools/mcp/measure/README.md#point-檔案讀寫)與 [Library template RPC](../../lib/zcu_tools/mcp/measure/README.md#library-template-rpc)。

**否決的選項。**
- 保留各組寫入 RPC，只統一路徑與操作：持久文件仍有檔案與 RPC 兩條寫入路，三個 RPC 也要各自維護 value、select、command。
- `context.ml_create_from_role` 保留建立並寫入：library 會留下檔案以外的第二條寫入路。
- 路徑統一成點字串，並規定名字不得含 `.`：module metadata 這類自由 mapping 的 key 要受限，回覆路徑也要全部改成字串。
- `tab.parameter_read` 的路徑改成陣列，例如 `["$qubit", "freq"]`：同一個引用在表達式裡寫點字串，在這裡寫陣列。
- `context.ml_render_role` 只回合法 Spec，不完整就報錯：agent 用空白範本時拿不到任何內容，只能從錯誤訊息拼出整個條目。
- 回覆不帶分組，改在文件列出每種 module 該放的分組：agent 要自己推分組，推錯時 reload 回 `Wrong module family for partition`，也就是 module 種類與分組不符，多跑一輪。

**依據。** 使用者 2026-12-05 盤點 agent 入口時，要求把同類機制放在一起檢討一致性。使用者並以 pi 為例，問 agent 介面能否同樣精簡；pi 是一個 coding agent 框架，只用讀檔、寫檔、改檔與執行指令四個工具涵蓋所有用途。同日使用者裁定本節規則。見 [Agent 編輯規則討論](../discussions/2026-12-05-agent-edit-contract.md)。

### Agent 草稿工具

**規則。** Agent 讀寫 GUI 草稿只用三個工具。草稿指 measure tab 的 cfg、workflow 的 plan 或 tunables，以及寫回 pane 的單一項目。`draft_read(target, path)` 回傳該子樹的 `input`、普通葉值與錯誤，tab 另附整表的逐 tone diagnostics。`draft_describe(target, path)` 回傳該欄位與直接子欄位的選項、指令與唯讀標記。`draft_edit(target, ops)` 依序套用編輯。

`target` 是帶 `kind` 的物件：`{"kind":"tab","tab_id":…}`、`{"kind":"workflow","tab_id":…,"form":"plan"|"tunables"}` 或 `{"kind":"writeback","tab_id":…,"pane":"analysis"|"post_analysis","id":…}`。

路徑是草稿自己保存的資料的路徑，不含表單生成的包裝層。Tab 與 workflow 保存表單輸入，路徑是去掉包裝層的 logical 路徑。寫回的 module 項目保存 Spec，路徑就是 Spec 路徑；參數項目只有一個值，路徑是 `[]`。含包裝層的 canonical 路徑只留在 GUI 內部。回覆的 `input` 也不含包裝層。引用寫成 library key 字串，inline 寫成 Spec 內容本身，表達式保留 `{"expr": …}`。因此讀到的 tab input 與 library snapshot、`library.yaml` 是同一種形狀。

每筆編輯是 `{path, value}`、`{path, select}` 或 `{path, command}`，草稿沒有對應機制就拒絕該筆。Form 生成的 module 選擇欄位（ref／inline 與可清空的 module）只能用 select 或 command 切換，整筆寫入的子樹含這類欄位時也一樣。其他 union，例如 sweep 的 Range／Center，可以整筆寫值。`select` 以 GUI 選項文字或 library key 識別選項，例如 `"Inline: const"`、`"Q1.waveforms.base"`。值可以是 JSON、`{"expr": text}` 或 `__complex__`；草稿保留表達式原文，到 preview、Run 或 Apply 才求值。

Reset、Refresh、workflow Start、tunables Apply 與寫回 Accept 是動作，各留自己的入口，帶的編輯用同一套 ops。

**例子。** 把 tab `t3` 第三個 tone 的 drive gain 改成 0.3，寫 `draft_edit(target={"kind":"tab","tab_id":"t3"}, ops=[{"path":["tones",2,"drive","gain"],"value":0.3}])`。Readout 引用 library 時，`input` 裡是 `"readout": "R1.readout.mux"`。要改它的頻率，先送 `{"path":["readout"],"command":"to_inline"}`，再寫 `["readout","freq"]`。寫回項目 `ml-1` 的 pulse 長度寫 `{"path":["waveform","length"],"value":5.0}`，和 `library.yaml` 的寫法相同。

**邊界。** 範圍是全 repo 的 agent 草稿入口，效期是長期規則。
- 持久文件改檔案，見[〈Agent 編輯規則〉](#agent-編輯規則)。寫回接受的 `edits` 見[〈Captured writeback acceptance〉](#captured-writeback-acceptance)。
- 寫回的目的地參照與 `tab.parameter_read` 的參照是 library key 或參數參照，維持點字串。
- GUI 的 Form editor、workflow pane、寫回 dialog 與 lab-author 的 RecipeTab API 不受影響。
- Select 改用資料 tag 尚未決定，決定前維持選項文字。
- 工具參數、錯誤碼與 guard 見 [Tab cfg 協定](../../lib/zcu_tools/mcp/measure/README.md#tab-cfg-協定)與 [ADR-0068〈Method 與一致性〉](0068-remote-transport.md#method-與一致性)。

**否決的選項。**
- 草稿也寫成檔案：要新做檔案生命週期、revision 與人機同時編輯的衝突處理；agent 編輯草稿的次數很少，recipe overrides 仍需要 ops。
- 保留 tab、workflow、寫回各自的讀寫介面：三組做同一件事的介面並存，路徑寫法各不相同。
- 分支選擇欄位也可直接寫存檔形狀的值：選 library key 會有兩種寫法。
- 只用 Spec 路徑加 value，不提供 select 與 command：agent 用不到 `to_inline`，各草稿的操作分成兩套。
- Select 改用資料 tag，例如 `{"inline": "const"}`：要改 recipe guide、README 與多個測試，目前沒有具體失敗。
- 回覆的 `input` 維持表單內部編碼：路徑寫 `["drive","freq"]`，`input` 裡卻在 `drive.module.freq`。
- 大批讀取不附 `input`，改成逐欄讀原文：看不到整份表達式原文。
- `target` 攤平成 `tab_id`、`form`、`pane`、`id` 參數：多填或少填一個參數就變成另一種草稿。
- `target` 用字串定位，例如 `"writeback/t3/analysis/ml-1"`：要解析字串，和陣列路徑的方向相反。

**依據。** 使用者 2026-12-05 裁定工具、路徑、操作、select 識別與 `input` 形狀，2026-12-15 裁定 `target` 的形狀。見 [Agent 讀寫 GUI 草稿共用三個工具](../discussions/2026-12-15-agent-draft-tools.md)。

### Captured writeback acceptance

**規則。** Recipe 問答捕捉候選，接受時把所選 IDs 及可選的覆寫一次交給 GUI owner 的 `tab.writeback_accept`。Module 覆寫用有序的 `value`、`select` 或 `command` ops，路徑是 Spec 欄位，不含包裝層。問答期間 holder 編輯或替換 draft 是有效意圖。Owner 在第一筆目的地寫入前核對 Primary／Post IDs 並驗證草稿編輯，通過後按 Primary、Post 和各 pane 的候選順序寫入當下草稿的值與目的地。首錯停止，保留成功前綴與診斷。

**例子。** 答寫回題時寫 `{"id":"ml-1","edits":[{"path":["waveform","length"],"value":5.0}]}`，就在同一題選擇 `ml-1` 並覆寫 pulse 長度。同步寫入前先向 owner 取得一次性 `submission_id`，再帶同一 ID 提交；begin 不表示已寫入，重複提交會拒絕。若 10 秒 handler 逾時，拿回 ID 先查唯讀收據，再決定是否重送。收據只活在 GUI 記憶體，記當次成功 ID、實際值與固定目的地，不重讀當前 draft 或目的地。後續父／子路徑寫入可能改變先寫的值，不能在整批之後 readback；讀取失敗也不能抹去成功前綴。Wire 細節見 [Measure remote 收據契約](../../lib/zcu_tools/gui/app/measure/remote/README.md#captured-writeback)，具名結果與單一 accepted event 見 [ADR-0063](0063-persistence-ownership.md#失敗路徑與遷移邊界)。

**邊界。** `WritebackReceipt.items` 按成功 ID 關聯原捕捉候選，不比較 authored alias 與 concrete target，也不是實際值的快照；每筆實際值由寫入 owner 回傳，由 executor 保存，GUI 關聯 ID、pane 與固定目的地。作者處理 failed receipt，或用 `raise_for_error()` 保留診斷並終止，離開 `save_on_exit()` 區塊時仍保存。Report 不以 `answer.accepted` 宣稱已寫入；full execution details 保留每次接受收據。單 pane L1 `writeback_write` 仍編輯並寫入當前 draft。Preview 不回 revision，accept 不帶 `expected_revision`；workflow tunables 的 revision 是另一機制，見 [[0062]]。

**否決的選項。**
- 移除 `tab.writeback_write`、`tab.writeback_accept` 與寫回題答案的 `edits`，agent 先用 `draft_edit` 改寫回項目再答 ID：module 欄位的覆寫會移出答案，參數值與 module 欄位的覆寫方式也變得不對稱。

**依據。** 使用者 2026-10-23 裁定問答期間的草稿編輯是有效意圖：「目前gui/mcp是所有權模型，如果中途改了writeback那就是agent有意的」。原始討論未入庫，見 Git `acab11b8e`。一次性 ID 與逾時收據見 Git `6b571aa5a`、`927b14e7a`。使用者 2026-12-03 裁定同一題可以逐筆選擇與覆寫，見 [Recipe 寫回題的分析證據與選擇](../discussions/2026-12-03-recipe-writeback-review.md)。使用者 2026-12-15 裁定覆寫保留在 `edits`，格式改成 ops，見 [Agent 讀寫 GUI 草稿共用三個工具](../discussions/2026-12-15-agent-draft-tools.md)。

### Recipe 寫回審查圖

**規則。** 有候選且分析產圖時，GUI 從已提交的分析 operation 按名稱回傳 PNG。MCP 把 PNG 存到該 execution 的暫存目錄，在寫回題首次交付附圖及絕對路徑。暫存圖活到 MCP 服務關閉。取圖或寫檔錯誤沿 execution 傳出。

**例子。** T1 在 `with tab.save_on_exit():` 內分析並發出寫回題，提供當次分析曲線。離開區塊時保存進入時固定的 Run，逐檔結果進對應的 `runs[].saves`。

**邊界。** 每題的路徑指向當次審查 PNG。`save_on_exit()` 與 `tab.save()` 都由 GUI owner 核對 Run 來源並保存正式產物。收尾 Save 拋出的例外記入固定 Run 的 `save_errors`。如果區塊也傳出一般例外，原例外繼續傳播，failed 回覆保留原階段與兩項診斷。缺參終態同樣保留已發生的 Run 與保存結果。存檔時機與回覆契約見 [Measure MCP](../../lib/zcu_tools/mcp/measure/README.md#recipe-與-execution)。

**依據。** 2026-12-04，使用者：「這樣有點複雜了，我傾向給agent看的圖與之後實際存的圖分開儲存」；對暫存圖保留到 MCP 服務結束回覆「可以」。見 [Recipe 審查圖與正式存檔](../discussions/2026-12-04-recipe-review-figures.md)。
同日確認固定 Run 的收尾與收據歸屬，見 [Recipe 固定 Run 的收尾與保存收據](../discussions/2026-12-04-recipe-run-save-scope.md)。

### 自動推導的 owner

**規則。** Recipe 與 workflow 在內部推導流程需要的參數。GUI adapter 在建立實驗時產生初始參數。推導留在各 owner，不抽成與前端無關的共用規則；同一個量可按各流程需要推導。

**例子。** GUI adapter 從工作點或 module library 取預設值。Recipe 只曝露入口需要 agent 決定的參數；曝露多少、如何對到 aliases 或 cfg 由作者決定。

**邊界。** Recipe framework 只提供通用 cfg 操作，不知道 calibration、實驗欄位或取值退回順序，也不產生一份通用實驗參數面。實驗 helper 留在 `zcu_lab`，用通用操作組成流程。推導若需對齊，由各 owner 負責。

**依據。** 2026-10-12，使用者：「自動推導規則會由workflow/recipe內部，或是gui adapter的初始參數生成負責。」見[分層討論](../discussions/2026-10-12-agent-interface-layers.md)。使用者另裁定「框架應該連calibration這個概念都不該知道」、「recipe的參數應該是這個實驗入口需要agent需要agent決定的參數，其他都隱藏起來，所以要曝露多少是這個recipe的設計決定。」後兩句的原裁決日期未記錄，未附入庫討論；使用者於 2026-10-16 以「都採用建議」確認沿用，見 Git `854f4198b`。

### 選層

**規則。** 先找符合目標的 L3 workflow 或跨實驗分析，再找 L2 recipe，最後才用 L1。降層時說明上層缺少什麼；同一原因反覆出現就補進上層。

**例子。** Recipe 不提供某個細部設定，或需要排查、修正中間步驟時，用 L1 RPC，不長期在 L1 手動重組同一流程。

**邊界。** 這是指引，不是權限模式。各層公開入口可以直接呼叫，與 [[0068]] 一致；L0 沒有直接入口。

**依據。** 見[分層討論](../discussions/2026-10-12-agent-interface-layers.md)。使用者 2026-10-16 以「都採用建議」確認歸檔。L0 的強制邊界另見[現況與後續](#現況與後續)。

## MCP 設計原則

這些原則適用於 GUI app 的 agent MCP，不要求 MCP 完整覆蓋 GUI 或 RPC。

### RPC 是控制接口，MCP 面向 agent

**規則。** RPC 提供簡單、基礎、通用的控制並回完整資料；MCP 組裝 RPC、分派階段、摘要回覆並選擇出圖時機。GUI 是唯一的業務真相，MCP 不另存業務狀態或驗證規則。

**例子。** Measure GUI 另提供分析圖的 RPC；recipe 要求確認寫回時，MCP 才取圖附在問題上。

**邊界。** 傳輸與控制身份分別見 [[0068]]、[[0070]]；MCP 到 GUI remote 的依賴受 C13 約束。

**否決的選項。** 在 GUI 的 RPC 層裁剪回覆並決定何時附圖。這會把 agent 的顯示需求放進通用控制介面。

**依據。** 使用者 2026-10-12 裁定。見 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 從決策點列能力

**規則。** 先列 agent 必須判斷的事與需要的證據，再列完成判斷所需的工具。

**例子。** Measure recipe 自行推導預設值。需要 agent 判斷是否接受分析產生的寫回候選時，才用 Ask 交付問題與證據。

**邊界。** 其餘遠端能力留在 RPC。

**否決的選項。** 讓 MCP 涵蓋每一步 GUI 操作。這會為不需要 agent 判斷的操作建立額外工具。

**依據。** 使用者 2026-10-12 裁定。見 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 在決策點回證據圖

**規則。** 程式不能代判斷的事回證據圖，機械命令回數字摘要。各工具決定何時預設附圖、何時由 agent 要求。GUI 與 MCP 共用 renderer 和資料。

**例子。** Measure 的 T1 recipe 在寫回題附分析曲線，讓 agent 判斷是否接受擬合值。

**邊界。** 審查圖是該次分析的證據，不替代正式存檔。兩者的保存契約見[本篇的寫回審查圖](#recipe-寫回審查圖)。

**否決的選項。** 每次命令都附圖。只需確認狀態或數字的命令不必渲染、傳送或判讀圖。

**依據。** 使用者 2026-10-12 裁定。見 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### Recipe 等到下一個交接

**規則。** 啟動、`answer_and_wait` 與互動分析的 `done` 在命令確認後等到下一個需要 agent 介入的問題、互動分析或 recipe 終態。Caller 設定等待預算，期滿後用同一 execution ID 接續觀察。

**例子。** 長掃描用 `timeout=0` 在啟動確認後取得 execution ID，再用 `wait` 接續。送出寫回答覆後，可以在同一呼叫等到下一題或終態。

**邊界。** 等待時間只限制 MCP 回覆等待下一次交接的時間。Recipe 本身持續執行，已交付的題目仍等原請求的有效回答。公開的回答入口是 `answer_and_wait`。

**依據。** 2026-12-03，使用者要求釐清 agent 何時需要等待，並確認用單一工具表達答覆與後續等待。[Recipe 交接的等待預算](../discussions/2026-12-03-recipe-handoff-wait.md)

### 命令直接表達動作

**規則。** 模式是命令參數，不設隱藏模式。能由其他命令表達的操作不另設命令。

**例子。** Measure 的 `tab_analyze` 以 `stage` 參數選 Primary 或 Post，不用另一條命令切換分析階段。

**邊界。** `tab_interact` 只操作已開始的互動分析，不替 agent 啟動另一輪分析。

**否決的選項。** 用獨立命令預先切換模式。相同的操作會隨先前設定改變意思，caller 必須知道隱藏狀態才能正確下命令。

**依據。** 使用者 2026-10-12 裁定。見 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 不遷就 GUI 的操作方式

**規則。** MCP 直接用 RPC 讀寫保存 owner，不經 dialog。Agent 操作不開 dialog，也不切換 dialog 分頁或焦點。

**例子。** Entry、Device、Inspect 的參數、modules 或 aliases 直接交 owner，不為此開設定視窗。`dialog.screenshot` 只擷取使用者已開 dialog 的目前頁，不改畫面。

**邊界。** 這條限制只管 dialog，agent 操作主視窗分頁時的 GUI 跟隨規則不變。

**依據。** 2026-10-14，使用者：「mcp不要遷就gui的操作方式，能夠直接設定setup/device/inspect/...就不用打開dialog，也不要設定dialog focus自動跟隨」。同日確認：「tab跟隨我保留」。見[主視窗跟隨的先例整理](../discussions/2026-11-20-fluxdep-gui-follows-agent.md)，原裁決未附入庫討論。

### 只回判斷所需的摘要

**規則。** 詳細資料留在 RPC 與匯出檔，MCP 回覆只包含判斷所需的狀態、計數、範圍或變更。

**例子。** Measure recipe 的 `status` 預設回執行摘要。需要檢查完整報告與寫回收據時才要求 `detail="full"`。

**邊界。** 參數 schema、範圍與領域詞彙放工具描述，回覆不重複。

**否決的選項。** 預設回完整逐點資料。判斷只需摘要時，完整陣列增加傳輸量與閱讀負擔；需要精確值時另讀 RPC 或匯出檔。

**依據。** 使用者 2026-10-12 裁定。見 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 長操作看 agent 中途能否影響結果

**規則。** Agent 在操作中能判斷且能影響結果時，回 token 並提供進度與提早停止。不能時，MCP 輪詢 RPC 到結束，不設整體上限，也不交 token 給 agent。

**例子。** Measure Run 回 operation handle，agent 可查進度、決定是否提早停止。

**邊界。** 等待期間同一 stdio server 不處理其他呼叫；只因操作久，不另加 token。

**依據。** 2026-10-12，使用者修正長操作一律回 token 的做法：「範式7不一定，重點是看agent在過程中能否發揮判斷的影響力，比如measure-gui的run就會回token，過程中可以檢測進度並early_stop。」見 [Fluxdep MCP 討論](../discussions/2026-10-12-fluxdep-mcp-design.md#討論中使用者的判斷與修正)。

### 人與 agent 共駕

**規則。** Measure 的 GUI 和 agent 共用 application state，同一時刻只有 holder 能寫入，見 [[0070]]。

**例子。** MCP 回覆的狀態、圖與失效標示都由同一 owner 提供，可以在 GUI 核對。

**邊界。** 轉移控制不取消已接受的工作；遇拒絕先讀現況再決定，不重送或回滾。本篇不把 holder enforcement 延伸到其他 app。

**否決的選項。** 讓 agent 單獨主導，不提供人接手的途徑。使用者必須能看懂 agent 的操作，並在需要時接手。

**依據。** 使用者 2026-10-12 裁定。見 [MCP 設計範式](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 先做簡單設計，再按需加法

**規則。** 第一版只做能力清單所需的命令與回覆。覆寫、選項與細部欄位有具體需求才加；便利的小功能等同一問題多次出現，第一次先靠文件或既有操作處理。

**例子。** 2026-11-19 的 FTF 任務只遇到一次 reload 後 tab 沿用舊 capture，不加「來源已變更」標記。要取新值，用既有的 Refresh 或 Reset。

**邊界。** 會給錯誤結果、遺失資料或擋住流程的問題，第一次遇到就修。同一任務中的 heralded density 失敗與 RPC 參數錯誤訊息屬這類。

**依據。** 2026-11-19，使用者：「我遇到很多這種小功能，單個看沒什麼問題，但累計起來維護很困難，我沒有多次遇到問題不太想加，讓程式儘可能簡單好維護。」見 [Point 與 library 資料流的摩擦](../discussions/2026-11-19-point-library-frictions.md)及 2026-10-12 的 [Fluxdep MCP 設計](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。

### 判讀依據放知識庫

**規則。** Skill 寫流程、完成條件和各決策點的最小判準，並指向知識庫入口。完整判讀依據、反例與圖例放 `measure_knowledge`，供 GUI、MCP 與 Notebook 的 skill 共用。實驗 guide 寫給懂物理、沒看過實作的讀者，說明量什麼、怎麼操作、初值怎麼來、結果怎麼讀。板子限制與 QICK、program build、upload 的底層報錯不放 guide，沒有數字的中性說法也不放。知識庫的症狀表收錯誤訊息，judge 條目收判讀、單位換算與改法。

**例子。** [Single-shot Length Rabi guide](../../zcu_lab/v2/singleshot/len_rabi/guide.md)寫掃描上限初值是 4 × x180 長度，不寫 drive generator 的 envelope 容量。遇到 `generator 2: buffer length must be 8192 samples or less.`，讀者從知識庫症狀表找 judge 條目，查 samples 如何換成 µs、如何調整 `Length → Stop`、改用 `flat_top` 前要確認什麼。

**邊界。** 表單或結果中直接看到的行為仍寫進 guide，即使來自固定上限。例如 [reset_check guide](../../zcu_lab/v2/singleshot/reset_check/guide.md) 說 Gain Stop 初值取 4 × x180 gain 與 1.0 中較小者；[CPMG guide](../../zcu_lab/v2/twotone/time_domain/cpmg/guide.md) 說明 Minimum time 的公式及何時留空。Skill 不必有知識庫也能依最小判準運作；guide 不連到獨立、未被本 repo 追蹤的知識庫檔案。

**依據。** Skill 與知識庫的分工見 2026-10-12 的 [Fluxdep MCP 設計](../discussions/2026-10-12-fluxdep-mcp-design.md#mcp-設計範式)。2026-11-21，使用者先要求：「然後guide請不要包含取決於板子資訊的內容，其應該是中性的說明，要提供錯誤解析，應該放知識沉澱的疑難排解」。同日再定 guide 的讀者與範圍：「Guide的定位是給只有物理知識，完全沒看過實作的使用者角度看的，寫太多實作細節沒有意義，所以板子限制不要放guide，guide是介紹這個實驗，與其行為描述的說明，底層qick抱錯屬於疑難雜症，進知識沉澱的judge」。規則取自使用者裁決，guide／知識庫分工的條文由 designer 代寫，使用者 2026-11-21 覆核措辭，定為慣例（原話見 [ADR-0073〈自動推導點到為止〉](0073-measure-form-derivation.md#自動推導點到為止)）。見[表單預設超過板子限制，錯誤解析放知識庫](../discussions/2026-11-21-form-board-limits.md)。

## 現況與後續

- 無人回答時，[Ask](#async-協作與控制命令)留在等待狀態。因此無人值守的 overnight 流程靠宣告的接受度減少提問。中途接續用新 run 與 saved_run reader，見 [[0062]]。
- L0 靠 MEASUREMENT 角色政策維持「不以分析腳本旁路控制硬體」，不是執行期強制。有 shell 的 agent 在技術上仍能繞過 MCP。出現具體失敗類別才升級成權限設定或執行期強制，見[分層討論](../discussions/2026-10-12-agent-interface-layers.md#留下的問題)。

## 取捨

Recipe 與 workflow 把步驟寫在程式裡，省下 agent 的推理和工具往返。每個流程要有作者，自動推導要正確；沒涵蓋的異常可能較晚被 agent 看見。保留 L1 讓少見情況仍有入口，代價是工具較多，agent 也可能過早降層。

推導留在各 owner，修改一個流程不必改別的流程，但不同流程的參數推導可能重複或不一致。共享狀態讓 GUI、Notebook、agent 用同一份校準結果，workflow 也能無人值守地取用參數。被否決的選項比較見[分層討論](../discussions/2026-10-12-agent-interface-layers.md#考慮過的選項與比較)。

本篇不新增 package 依賴方向。MCP 經 GUI remote 沿 [[0068]] 與 C13；framework 不反向 import 使用者定義沿 [[0072]] 與 C16；workflow Engine 不依賴前端沿 [[0062]] 與 C18。不放寬既有 `.importlinter` contracts。

## 相關文件

- [measure MCP README](../../lib/zcu_tools/mcp/measure/README.md)：固定工具、recipe 與 execution 的使用契約。
- [Fluxdep 分析工具](../../lib/zcu_tools/analysis/fluxdep/README.md)：分析腳本可直接呼叫的通量頻譜工具。
- [zcu_lab workflows README](../../zcu_lab/workflows/README.md)：具體 workflow 的校準、接受度與保存。
- [run-measure-gui skill](../../.agents/skills/run-measure-gui/SKILL.md)：agent 量測時的操作規則。
- [討論紀錄](../discussions/2026-10-12-agent-interface-layers.md)：本篇的推導過程與被否決的選項。
- [Agent 編輯規則討論](../discussions/2026-12-05-agent-edit-contract.md)：持久文件只用檔案、路徑參數用陣列的選項比較。
- [Agent 讀寫 GUI 草稿共用三個工具](../discussions/2026-12-15-agent-draft-tools.md)：草稿工具、路徑、`input` 形狀、`target` 與寫回 `edits` 的選項比較。
