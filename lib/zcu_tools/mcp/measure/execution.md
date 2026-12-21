**讀者：** operator、agent、lab-author、framework-dev。查 Recipe 輸入、execution 進度、取消和結果。

# Recipe 與 execution

## Timeouts and reconnection

A timeout ends the wait, not the work. Do not resend the original command. Choose the [wait target](#runtime-與回覆) you received:

- Local execution: in the same MCP session, call `status(execution=...)` or resume with `wait(execution=...)`. A new MCP session cannot look up the old execution ID.
- GUI operation: while the connection is intact, resume with `wait(op=...)`. After a disconnect, [reconnect and check the GUI](operations.md#連線與觀察). Find the matching live operation in `status().running` and use its new handle. The old handle is invalid.

If the operation is no longer listed, check the relevant tab, device or SoC snapshot. For Run or Analyze, compare [result provenance](../../gui/app/measure/remote/README.md#completion-and-provenance) in `tab.snapshot` with the original request. An MCP handle is not a native ID. Check [Save receipts](#保存收據) for individual files and [writeback receipts](operations.md#分析互動與寫回) for submitted changes.

Report the outcome as unknown if the evidence cannot be tied to the original operation. Neither absence from `running` nor an accepted [cancellation request](#取消與缺參) proves that cleanup finished.

## 執行 recipe 檔

`recipe_run(path, inputs={}, timeout=300)` 執行一個 recipe 檔。`path` 是絕對路徑，或相對於 MCP server 所在的 repo 根目錄。`inputs` 是該檔 Inputs class 的欄位。等待秒數放在頂層 `timeout`。共用的 recipe 在 [zcu_lab/recipes](../../../../zcu_lab/recipes/README.md)。選用前先讀檔：第一行是用途，Inputs 列欄位、單位和預設，async 函式是操作順序。

每次執行都從磁碟上的原始碼載入，不用 bytecode cache：

| 改了什麼 | 何時生效 |
| --- | --- |
| Recipe 檔，或它在檔案頂層 import 的任何 lab 模組 | 下一次 `recipe_run`；執行中的 recipe 不變 |
| 只在函式內 import、還沒載入過的 lab 模組 | 執行到那一行時，包含執行中的 recipe；所以 lab import 寫在檔案頂層 |
| GUI 裡的實驗定義 | 在 GUI 按 Reload；GUI 是另一個 process |
| `lib/` | 重啟 MCP server |

同時只執行一個 recipe。失敗時都還沒有送出 GUI 請求：

| 情況 | 回覆 |
| --- | --- |
| 已有 recipe 在執行 | 工具錯誤 `recipe_busy`，帶它的 execution ID；不讀檔 |
| 不是既有的 `.py` 檔 | 工具錯誤 `recipe_not_found`，帶解析後的路徑 |
| 語法錯誤、import 失敗，或 `DEFINITION` 不是 `@recipe` 宣告 | 工具錯誤 `recipe_load_failed`，帶原因與檔案；由某一行引發時帶行號 |
| `inputs` 不合 Inputs | Execution 以 `failed` 結束，附 `input_schema` |

前三種不建立 execution。檔案以可信的 Python 在 MCP process 執行，不是 sandbox。Recipe 的 `print` 寫到 server 的 stderr，不會出現在回覆；要給 agent 看的內容放進 Report。為何用路徑而不註冊工具，見 [ADR-0075〈用路徑執行 recipe〉](../../../../docs/adr/0075-agent-interface-layers.md#用路徑執行-recipe)。載入由 [`recipe_loader.load_recipe`](recipe_loader.py) 負責。

## 共用輸入與自訂步驟

`RecipeInputs` 不宣告欄位。它在開 tab 前拒絕未知欄位、NaN 與 infinity。
實驗輸入使用 `T | None | Keep = KEEP` 宣告可省略欄位。JSON schema 不列 Keep 或 KEEP default。
省略保留 Form 值，null 清空或關閉可為空的欄位。

接受 Open／Reset 控制的 recipe 自己宣告 `target` 與 `reuse_tab_id`。這兩個欄位不編輯 Form。
單目標可用 `target: SingleTarget`。多角色 recipe 可定義自己的 target model，再把角色對照表交給 `open_tab`。
省略或 null 的角色沿用全域 alias。`reuse_tab_id: ReuseTabId` 指定同 adapter 的 idle tab；省略或 null 開新 tab。

需要最終編輯的 recipe 可宣告 `overrides: Overrides`。省略時是空列表，不接受 null。
每筆 `FieldEdit` 填非空的 logical `path` 陣列，例如 `["tones",2,"drive","waveform"]`。字串段寫欄位名，含點的名稱不拆開。整數段是完整清單的原始索引，從 0 起算。輸入驗證拒絕點字串路徑、空陣列、空白名稱、bool 與負索引。
另填下列其中一項操作。零項或多項在輸入驗證時拒絕。

- `value` 原樣交給 `tab.set`。可填原生 Form JSON，expression 用 `{"expr": "2 + 3"}`。Value 不選來源或轉換選項。
- `select` 交給 `tab.select`。可填精確選項標籤或 captured library key，null 清空可為空的 selector。
- `command` 交給 `tab.command`。填該欄位宣告的名稱，例如 `to_inline` 或 sweep 的轉換指令。

`apply_overrides` 從頭依序送出每筆操作，不去重。Owner 拒絕時，錯誤指出從 0 起算的序號與路徑陣列，例如 `overrides[1] (["drive", "gain"])`。
已完成的操作留在 tab，後續操作不執行。自訂步驟見[作者範例](recipe-authoring.md#自訂步驟)。

## Runtime 與回覆

`recipe_run`、`answer_and_wait` 與 recipe 的 `tab_interact` 的 `done` 都接受頂層
`timeout`，單位為秒，範圍為 0 至 300，預設 300。
工具先確認啟動、答覆送達或 GUI 接受 `done`，再等下個問題、互動分析或終態。
`timeout=0` 在確認後立即回當前狀態。等待期滿時保留同一 execution，背景流程繼續。
用 `wait(execution=...)` 接續觀察，下次呼叫的等待時間可另外設定。
Client deadline 需涵蓋命令確認、等待及傳輸回覆。等待期間可送其他呼叫。

`answer_and_wait(execution, request_id, answer, timeout=300)` 必須帶目前問題的 request id，
answer 符合 pending question 的 Answer schema 與 evidence 規則。
錯誤、遲到、重複答案回 accepted／reason／pending_request_id，
不消耗問題、不記 answered。
問題沒有自動預設回答或 timeout。等答覆時 status 是 waiting。
Answer 後同一作者 coroutine 繼續一次，根 Stop 可中斷等待。

Recipe 的進度與終態回覆都有 `recipe`（`@recipe` 的 name）與 `path`（執行檔的絕對路徑）；取消回條不帶這兩欄，只用 execution ID 指出對象。Terminal recipe summary 另回 execution／status／report／runs。Status 另帶 live_paths。
Failed 摘要另帶 `failure: {phase, reason}`。Full detail 改看 `error`，它有 `phase`、`message` 與例外 `type`。Full detail 的 `outcome` 在完成、取消或失敗後是 `{report, runs}`，其他狀態為 null；狀態只看頂層 `status`。
Phase 在失敗動作處記錄：作者／Run／開 tab 為 operation，分析結果讀取與解碼為 result_read，
Save 為 image_save，preview 為 figure_read，writeback 候選讀取為 writeback_read。
Post 的 `result_read` 失敗另附 `recovery`，保留 owner 的唯讀 RPC、原生參數、stage 與當時 MCP `op`。
先用 `tab.snapshot` 核對 `post_analysis_state.source_operation_id` 與 `recovery.params.operation_id`。
相符後以 `rpc_call(method=recovery.rpc, params=recovery.params)` 讀回，不重跑分析。
不相符表示結果已被替換，回報 superseded，不取用新結果代替舊結果。
即使 snapshot 後發生替換，source-bound RPC 仍以 `result_superseded` 拒絕。
Reason 取自例外訊息。Recipe 的 Run 等待收到 `failed` 時，以 `operation_failed` 傳出 GUI 的訊息，不因資料保留就自動 Save。作者顯式呼叫 Save 或使用 `save_on_exit()` 是另一件事。若一般例外離開 `save_on_exit()` 區塊且收尾 Save 也拋錯，
原例外繼續傳出，failed 回覆保留原 phase 並列出兩項診斷。
根取消時若收尾 Save 拋錯，從摘要的 `runs[].save_errors` 或完整 `status` 的 `outcome.runs[].save_errors` 查詢。
完整 `status` 的 `error` 保留主錯誤。當收尾 Save 例外成為主錯誤時，`error.phase` 為 `image_save`。
Report 由作者定義，runs 記每次 Run 的 tab、adapter、run_id、operation status、
stop_requested、Save 收據與收尾錯誤。`stop_requested` 記錄停止請求，資料完整性以實際結果為準。
非終態另帶 execution 與明確的 pending question／analysis。
`status(execution, detail="full")` 保留 Run 前的 `conditions`（`draft_describe(target, [])` 的回覆，`input` 無生成包裝層）、
各 stage 的 owner-native summary／invalid、最後明確捕捉的 writeback proposal、各次 writeback_receipts 與 error。
Scalar、uncertainty、unit 與元素 identity 都沿 owner summary，不重算或套 reporting 宣告。
Status 的 live_paths 會讀 GUI 當前 scope，其餘 captured detail 不重讀 GUI，也不自動存檔。

全域 status 的 entry 是 null 或 GUI entry.info 的 name、result_path、database_path，
只讀 metadata，不建立 context observation。
`status()` 的 `soc` 只回 `{connected: bool}`，不呼叫 `soc.info`。
需要板子描述或 QICK cfg 時，用 `rpc_call` 呼叫 [`soc.info`](../../gui/app/measure/remote/README.md#soc-replies)。
`ready.can_run` 只表示環境 readiness。它檢查 entry、active context、SoC 與至少一張 tab 是否存在，缺項列在 `ready.missing`。未 open entry 時 missing 包含 `entry`。它不驗證任何 tab 的表單，也不保證 holder、busy 或硬體 guard 會允許 Run。

即使 `ready.can_run=true` 且 `ready.missing=[]`，表單仍可能缺必填值。Run 前用 `draft_read(target)` 讀完整錯誤，再用 `draft_describe` 查欄位能力。環境 readiness 不能代替表單驗證。
整表與逐 tone 診斷見 [Tab cfg 協定](operations.md#tab-cfg-協定)。

全域 [`status()`](tools_operation.py) 的 `running` 列 GUI registry 的全部 live operations，沿用 [`operation.active` 的欄位](../../gui/app/measure/remote/README.md#operation-lifecycle)，只將 `op` 映射成 MCP handle。`tabs` 列 tab、adapter 名及是否正在 Run；`executions` 只列本 MCP session 的非終態 execution，包含 recipe 和 standalone analysis，不列其他 MCP session 的 recipe。
`terminal_count` 計算所有本地終態 execution，包含 standalone analysis。
`recent_terminal_executions` 只列最近 10 筆終態 recipe，依 finished_at 新至舊排列。
每筆含 execution、recipe、status、finished_at；finished_at 是發布終態的 UTC ISO-8601 時間，
包含 completed、failed、cancelled 與 needs_parameters。索引不含 standalone analysis。
超出最近 10 筆的 recipe 仍可用 `status(execution, detail="full")` 按 ID 查詢。
[Standalone analysis 摘要](execution_reply.py)的 `steps`、`analysis` 與 `writeback.stages` 只列當次執行的 stage。`run_id` 取當次捕捉的 Save report；沒有 report 時為 null，不能用它判斷是否發布分析或保存成功。
以 `wait(op=...)` 等待已知的 GUI operation handle。可從 `running` 取得 handle；操作結束後，只有原連線的 handle 映射仍有效且 GUI 保留終局時，才能用該 handle 查結果。`wait(execution=...)` 等本地後續處理與當次 image 交付。活著的 GUI operation 沒有取消 hook 時，`cancel(op=...)` 回 `not_cancellable`。
Recipe 正在 Run 取數時，`status(execution)` 讀取 GUI 的 `progress` bars，`wait(execution)` 使用同一 Run 最近一次由 status 取得的進度。
若有 ETA，`eta_s` 取各 bar 的最大秒數。當前 Run 尚無進度快照或取數已結束時，省略兩欄。
`wait.timeout` 單位為秒，範圍 0–300，預設 60。逾時回目前狀態，不取消工作。

會等待的工具是 `wait`、`recipe_run`、`answer_and_wait`、`tab_analyze`、`tab_interact` 的 `done` 和 `device_setup`。
Server 依收到的順序做完每個呼叫的動作，等待的部分不擋住後面的呼叫，所以回覆可能不照送出順序。
平行送出的呼叫不等前一個結束，例如和 `wait` 一起送的 `tab_analyze` 會在 Run 結束前送達而被拒絕。後一步需要前一步的結果時，收到回覆後再送。
Client 關閉 stdin 時，server 先關閉 session，還在等的呼叫隨即回 `session_closed` 或取消結果，不等到期限。
等待不佔 GUI 連線的理由見 [ADR-0068〈Method 與一致性〉](../../../../docs/adr/0068-remote-transport.md#method-與一致性)。

Execution ID 是 session-local，不是持久恢復機制；query 不建立新的寫回授權。

## 寫回題與審查圖

哪些階段會合併提問，見[寫回決定](recipe-authoring.md#寫回決定)。回答不寫入。同名的 Primary 與 Post 候選使用不同 ID。
題目給每個候選一個 ID。`answer_and_wait` 的 `answer.selections` 只列要採用的候選。
每筆填 `{id}` 沿用草稿、`{id,value}` 覆寫參數，或 `{id,edits}` 編輯 module。操作入口的挑選見 [run-measure-gui〈選擇 MCP 入口與 Tab〉](../../../../.agents/skills/run-measure-gui/SKILL.md#2-選擇-mcp-入口與-tab)。
`edits` 使用 `draft_edit` 的有序 ops 格式，路徑是 Spec 欄位，例如 `{"path":["waveform","length"],"value":0.25}`。
省略整筆候選可略過，整題略過用 `{accepted:false,selections:[]}`。明填 `value:null` 交 owner 驗證。
拒絕卻選了候選、重複 ID 或未知 ID 時，helper 拋出 `InvalidWritebackSelectionError`。
MCP `answer_and_wait` 回 `reason="invalid_input"`、`message` 與原 `pending_request_id`，caller 可用同一 request ID 重答。
這兩個錯誤由 [MCP 的 recipe writeback helper](recipe_writeback.py) 宣告。MCP 只使用 GUI remote 契約，不可匯入 `gui.expected_error`；producer 分工見 [ADR-0068〈事件與錯誤〉](../../../../docs/adr/0068-remote-transport.md#事件與錯誤)。

`question.evidence` 附 tab、Run ID、指定階段的 adapter 分析 `summary`、`invalid`、`presentation` 與 PNG 路徑。
Helper 提問前以分析 operation 及圖名向 GUI [取圖](../../gui/app/measure/remote/README.md#completion-and-provenance)，將 PNG 寫入該 execution 的暫存目錄。
首次交付同一題時附上 PNG，包含由 `status` 或 `connect` 帶出的題目。
後續查詢在等待期間仍回題目與路徑。Recipe 完成後仍可讀圖，MCP 關閉時清除。無圖時 `figures` 為空；取圖或寫暫存圖失敗走 [execution 的錯誤回覆](#runtime-與回覆)。
審查圖與正式保存的分界見 [ADR-0075〈Recipe 寫回審查圖〉](../../../../docs/adr/0075-agent-interface-layers.md#recipe-寫回審查圖)。

## 保存收據

保存來源與 `result_superseded` 見[保存 Run](recipe-authoring.md#保存-run)。雙重失敗的診斷見 [Runtime 與回覆](#runtime-與回覆)。

**規則。** 每次 Save 在對應 Run 的 `runs[].saves` 留一筆收據。收據的 `outputs` 依 owner report 的順序列出每個檔案，不另附依產物分組的 owner report。重複 Save 各留一筆。

**依據。** 使用者 2026-12-20 裁定，同一次 Save 的逐檔結果只用一種表示。Owner report 列的是同一批檔案，只多出分組標籤。收據歸屬見 [2026-12-04 的裁定](../../../../docs/discussions/2026-12-04-recipe-run-save-scope.md)。

`save_on_exit()` 收尾 Save 拋出的例外記入同一 Run 的 `save_errors`，即使作者接住區塊例外後照常回傳，仍可查到保存診斷。
Save 收據各自保留當次逐檔結果。
每個 output 的 status／error 才是保存結果，不能只看 run_id。重存與收據見[分析、互動與寫回](operations.md#分析互動與寫回)。

## 取消與缺參

要查缺少哪些欄位，直接讀[缺參回覆](#缺參回覆)。

`cancel(op=...|execution=...|run_id=..., scope=..., expected=None)` 恰填一個 target。
Execution 指本地 recipe 或 standalone analysis，run_id 指 native workflow，op 指 GUI operation handle。
省略 scope 停整個目標，recipe／workflow 根分別可明填 recipe／workflow。細層選擇器用於 recipe、workflow 或仍在執行的 GUI Run handle。

| Scope | 效果 |
| --- | --- |
| acquire | 只停一次取得，交付 partial，同 Schedule 的下一次 acquire 正常。 |
| schedule | 停該 Schedule 及其後續 acquire，下一個 operation 正常。 |
| iteration | 跳過目前這一點。作者釋放本趟後，下一趟 iteration 正常。 |
| run | 停 operation。Recipe 限進行中的 tab.run，workflow 可停任何 operation。 |
| operation | 選本地 operation，包括 recipe analysis，不取消父 scope。 |

Recipe 的 run／schedule／acquire 在沒有進行中 tab.run 時回
`accepted=False, reason="no run in progress"`。Ask 不會被細層取消回答或關閉。
Iteration.cancelled 只退出目前 point，主 for 用 continue，point helper 用 return。
Point 在 try/finally 以同步 commit 保存一次 record，不在 finally await；根 ScriptCancelled 繼續向上傳播。

Status 的 live_paths 是所有存活葉的完整路徑 list[str]，說明目前跑到哪一步。
平常只有一項；同時有多個分支時，每個分支各一條，例如：

```json
{
  "live_paths": [
    "recipe:calibrate/operation#1/schedule#1/acquire#1",
    "recipe:calibrate/operation#1/schedule#2/acquire#1"
  ]
}
```

Selector 搜整棵存活子樹，支援 kind、kind#N、operation:<name> 與 live_paths 的完整路徑精確比對。
多筆命中回 accepted=False、reason="ambiguous"，candidates 列完整候選路徑。
同 parent 的同名 operation 用 operation:<name>#N 解歧。不同 parent 各有 acquire#1 時，
acquire#1 仍 ambiguous，改用完整路徑。不以最新 child 或 callable 反射選對象。
Name 由 caller 提供，非 None 時必須非空且不含 #、/、:。

`scope="acquire#3"` 與 `scope="acquire", expected=3` 等價，兩者同填須一致。
序號必須為正整數，bool 不算整數。Root 沒有序號。合法但未存活回 scope not active，
序號不符回 sequence mismatch，均不設 token；壞語法回 invalid_params。

GUI root 的序號可在下一 Run 重用。跨 Run 精確取消要用
`cancel(op=17, scope="acquire", expected=3)`，op 必須來自觀察到的 Run。
細層 op target 必須仍是目前 tab.run handle，舊 op 回 scope not active，不改打新 Run。
Generic cancel(op=17) 維持整個 script Stop 語意。

Ack 另帶 accepted、reason 與 candidates，不另報位置；要看位置就查 status。Workflow 的 ack 附整份 native status，所以仍有其中的 live_paths。
Accepted=True 表示 owner 已接受命令，不證明 operation 或 cleanup 已 drain，終局仍讀 wait/status。
GUI 單次 Run 的 `wait(op)` 回 [ADR-0066 定義的 Run 終局](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)，不因 Stop scope 改變。若收尾畫圖、輸出規劃或寫 acquired ledger 失敗但資料已發布，`wait(op)` 回 `failed`，附與 GUI 相同的首因和 Save 提示。用 `tab.snapshot.result_state.available` 查資料，不用 `failed` 或 `stop_requested` 推斷；core 拋錯或真正的發布失敗不產生新結果。停止旗標與存檔的 `completion` 見 [Run 證據](../../gui/app/measure/services/README.md#run-證據)。
Workflow 與 recipe 根停止仍交付 cancelled，不套用 GUI 單次 Run 的 terminal 規則。
Workflow 根取消且 expected=None 時，Stop owner lock 先寫 StopRequested／manifest 並 latch，再由 host.cancel 原子設 root，持久化不進 control callback。
這個分支的 accepted ack 表示 owner 已接受並記錄 Stop；host 若仍活則同時設 token。
Host 已退出但 owner 尚未 finalization 時，接受 Stop 仍可使終態為 cancelled。
其他 selector 直接由 host 核對。Terminal workflow 對合法 scope 回 scope not active，錯誤語法仍回 invalid_params。

若根取消發生在 Run await，已取得的資料留在 tab，由 agent 決定是否另存。
Recipe 終態為 `RecipeOutcome(status="cancelled", report=None, runs=[...])`。
ScriptCancelled 不記入 error，真實 owner、作者或 cleanup 例外仍保留診斷。
Standalone analysis 取消會停止後續接續；未登記的 cancel(op) 仍走直接 GUI operation hook。
取消不重寫已發布的終態 execution 結果。
Completed 不代表所有輸出已保存。

### 缺參回覆

`RecipeNeedsParameters` 使 execution 終態為 `needs_parameters` 並釋放 admission。
摘要與完整 `status` 都回 `execution`、具名 `missing` 路徑和當時的 `runs`；完整 `status` 的 `outcome` 為 null。
如果下一次 Run 缺參，先前 Run 的保存收據和收尾錯誤仍在各自的 Run 下。
Cfg preflight 額外回 `parameter_errors: [{path, message}]`，保留 owner 的全部 typed paths 與理由，包含未參與的 tone。
有作者說明的必填空白 errors message 包含欄位與父欄位的 label、unit 及 description。
回覆時分開報告 readout slot found 與 form valid：slot lookup 只證明來源存在，`status.ready.can_run` 只檢查環境就緒；目標表單是否有效要另讀 `draft_read` 根回覆的 `errors`，recipe preflight 則讀 `parameter_errors`，不新增重複的 readiness 欄位。
Missing 的可讀路徑如 `tones[5].sweep.stop`，parameter_errors 的同一路徑為 `["tones", 5, "sweep", "stop"]`。
`await tab.run()` 也先讀完整 Form errors，有錯就回 needs_parameters，不送 run_start。
RecipeOutcome 仍只有 completed／failed／cancelled，不把缺參包成失敗。

作者如何處理取消與例外，見[取消與錯誤](recipe-authoring.md#取消與錯誤)。

## 跨程序投影

`script_recipe_execution.py` 使用 production `experiment.script_host.ScriptHost`。
Recipe 的本地樹與 GUI Run 樹分屬兩個 process。Schedule／acquire 經
`operation.cancel_scope` 以目前 tab.run 的 operation handle 代理，GUI 原子核對自己的樹。
Status 每次用 `operation.status_scope` 取得尾段，接在本地 path 後，不重列 GUI run root。
拒絕回覆的 accepted/reason 保留 GUI 事實。Status 的 live_paths 與拒絕回覆的 candidates 使用相同合成規則。
這不是跨 process 原子快照，晚到請求靠 handle 與序號拒絕，不取消下一個 Run。
GUI `result_state.stop_requested` 表示前端在這次 Run 發出過 Stop 或成功的 selector cancel。
只取消 acquire 子層也記 true，core 自己設 stop 不記。這一欄不判定資料是否完整。
Recipe RunResult 與 RecipeRun 交付同名欄位，即使沒有 native metadata 也保留。
GUI 依 [ADR-0066 的 Run 終局](../../../../docs/adr/0066-operation-lifecycle.md#取消與互動)發布結果並回報；Stop 後 core 拋錯仍為 `failed`，保留原錯。
握手的版本規則見 [Measure RPC〈Wire contract〉](../../gui/app/measure/remote/README.md#wire-contract)。
`recipe_runtime.py` 擁有 GUI binding、wire 解碼、合作取消與 operation source；
Run 失敗時，runtime 補查與當次原生 operation ID 相符的 tab snapshot；補查失敗仍以原取數錯誤為準。
`recipe_host.py` 組合 scheduler、runtime 與 author session。
`recipe_execution.py` 管理 recipe 檔的載入時機、單一 recipe admission 與 execution 查詢。
Recipe 不建隱式 iteration，路徑直接由 recipe:<name> 掛 operation#N。

Host 控制序列、合作 drain、顯式 Scope 和 `control(fn)` callback 契約見 [experiment〈Shared async script host〉](../../experiment/README.md#shared-async-script-host)和 [ADR-0095〈Async 協作與控制命令〉](../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。Acknowledgement 不是 operation drain 的證明。

GUI Run／Analyze 失敗如何傳給作者，見[取消與錯誤](recipe-authoring.md#取消與錯誤)。
