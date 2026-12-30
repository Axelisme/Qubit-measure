**讀者：** framework-dev、lab-author。宣告具名 workflow、控制單次執行，或讀取已提交的 records。

# `zcu_tools.experiment.workflows`

Engine 執行作者的 async 腳本，保管控制狀態、manifest、journal 和逐 scope record。Lab 決定實驗順序、分析及原始檔的內容與名字。整次 run 的宿主責任見 [ADR-0062](../../../../docs/adr/0062-experiment-workflow.md)；共用 async 與停止契約見 [ADR-0095](../../../../docs/adr/0095-workflow-recipe-cooperation.md)。[Workflow 教學](../../../../zcu_lab/tutorial/05-workflow.md) 示範從宣告到逐點提交。

只讀已提交的資料，直接看[離線讀取 records](#離線讀取-records)。查提交順序與副本失敗，見 [Record 與目錄](#record-與目錄)。

## 宣告與 live tunables

[`@workflow(name, description)`](declaration.py) 宣告 async 入口。簽名有 `WorkflowEnv[C]`、Plan model、`Live[Tunables]` 和 return annotation；Plan 要 frozen／extra-forbid，Tunables 要 extra-forbid 並符合 decorator 的 schema 條件。Return 必須是 `BaseModel` 或 `None`，完成時才驗回傳值。宿主明建 `WorkflowRegistry`，重載 catalog 換新 instance。

`tun.current` 每次讀最新 revision 的完整 detached model。要固定某次操作的值，可先保留該份 capture。每個 commit 記自上次提交後實際讀過的 revisions，依讀取順序去重，不只記最大值。

[`Engine.update_tunables`](engine.py) 接完整 model、`expected_revision` 及 `actor`。Journal 追加成功才發布，值相同仍升 revision。Validation 或 revision 衝突不改 run；I/O 失敗停止 run，保留原 cause 並等 drain。事件 `TunablesChanged` 保存前後 revision、更新者與整份新值，不存 expression 或逐欄差異。表單何時送 model 見 [ADR-0062〈表單 input 與 Engine 普通值〉](../../../../docs/adr/0062-experiment-workflow.md#表單-input-與-engine-普通值)。

## 顯式 Scope 與生命週期

`WorkflowEnv` 本身就是 workflow 根，`env.host.root is env`。用 `with env.scope("calibration") as scope` 圈定作者 child；逐點用 `env.iterations()`，例如與 points 做 `zip`。Next 釋放上一趟，close 釋放最後一趟。若提早離開仍持有 generator，就由 caller close。Commit 不換 token。已釋放的 scope 不能再生 child。

Child 繼承根提供的 capabilities，可用 `call`、`setup_device`、`wait_until`、`get_device_cfg`、`identity`、`dir` 及 `commit`。缺能力時在使用處拋 `MissingCapability`。`identity` 回 detached startup identity。Helper 需要 workflow 圖時明收 `Plots`，不靠 ambient scope。Operation `name` 是 caller 明給的標籤，不由 callable 反射；路徑例為 `workflow:<catalog名>/iteration#1/operation:T1#1`。Selector 和 `live_paths` 見 [Experiment〈Shared async script host〉](../README.md#shared-async-script-host)。

## Operation 與控制

[`EnginePorts`](ports.py) 注入 devices、clock、context、WorkflowPlots 和 progress factory。宿主持有連線、worker 與 lease；[`Engine.start`](engine.py) 驗證並保存啟動資料，不執行作者。宿主在 worker 呼叫一次 `Engine.execute`，等作者 `finally`、executor drain 和進度條清理才交終局。宿主怎麼保護硬體與替換 Start 見 [ADR-0062〈一個 run 的 operation〉](../../../../docs/adr/0062-experiment-workflow.md#一個-run-的-operation)。

| 作者要做的事 | 入口 |
| --- | --- |
| 執行 blocking callable | `await scope.call(fn, name=...)` 在 executor 接 `CallContext`，其中有 scope、soc、soccfg、connected devices 與獨立 operation plots。未供應為 `None`，`devices={}` 是已供應但無裝置。結果為 `Completed[T]`，有原值和 immutable facts，程式錯誤由 await 原樣拋出。 |
| 執行 core | 從 [`zcu_tools.experiment.run_core`](../run_core.py) 匯入 `run_core`。`await run_core(scope, fn, cfg, name=...)` 用隔離 cfg 跑 `fn(cfg, *, context: RunContext)`，回 `Completed[RunRecord]`，不保存。缺任一必要資源不執行。 |
| 讀或改裝置 | `scope.get_device_cfg(name)` live-read detached 完整設定；`await scope.setup_device(name, cfg)` 以所選 driver 的 `info_model` 重驗完整設定，交本 operation 的 stop event。Journal 記名稱與 cfg。Driver 的限制、驗證或 I/O 例外照傳，不保證固定查詢或 settling 時間。 |
| 等明確時間 | `await scope.wait_until(target)` 接帶時區絕對 deadline，呼叫 clock 一次。 |

`run_core` 把[呼叫 core 前擷取的裝置設定](../README.md#擷取-run-證據)放在 `record.metadata["device_snapshot"]`。直接 `scope.call`、setup 或 wait 不強制 capture。前置讀回與宿主的終局讀回分開，見 [ADR-0062〈裝置讀回〉](../../../../docs/adr/0062-experiment-workflow.md#裝置讀回)。

每個 operation 只呼叫一次，不丟棄合作停止的返回值，也不自動重跑外部效果。取消 acquire 只停一次取數，取消 schedule 停該段，取消 iteration 跳過目前點；`run` 是 operation 的別名。只停子 scope 時，core 正常回傳就交 `Completed`，作者可用 `iteration.cancelled` 決定下一步。operation 自己的 stop 才進 `facts.stopped`，不等於資料是否完整。取數內的 retry 與 data stop 見 [Runtime〈Stop 與 Retry〉](../v2/runtime/README.md#stop-與-retry)。

`Engine.cancel(run_id, selector, expected=None)` 回 `CancelResult`，ack 不等待 cleanup。根的 birth sequence 是 0，不會匹配正序號。顯式 Stop 與根 selector 的分流、先寫意圖再通知 Host 的順序見 [ADR-0062〈一個 run 的 operation〉](../../../../docs/adr/0062-experiment-workflow.md#一個-run-的-operation)。即使 Host 已 drain，只要 Engine 未定終局，Stop 仍可生效。根停止讓下一個 async operation 或 Ask 拋 `ScriptCancelled`；已開始的 call 先 drain 及記 facts，原例外優先。作者可在 `finally` 同步提交已有成果。`Engine.stop()` 回 `RunStatus`；已終結 run 的合法 cancel 請求回 scope-not-active，語法不合仍報錯。失敗的控制 I/O 或 cleanup 留原 cause，不以取消掩蓋。

## Record 與目錄

`metadata_root` 放 manifest、journal、summary；`data_root` 放原始檔與逐 scope `record.json`。`scope.dir` 按需建目錄：root 是 data_root，iteration 用 `iteration-000001/`，其它 child 用 `<kind或label>-<seq:06d>`。Operation name 留在路徑標籤與記錄，不進資料夾名。用 [`workflow_roots`](../../resources/entry/save_layout.py) 算兩個 root，不手接中繼 `iter/` 目錄。

`scope.commit(record)` 同步提交 BaseModel 快照，每個 scope 只一次，第二次報 `ValueError`。可在每輪的 `finally` 提交已有欄位，未採集留 `None`；後續改 model 不影響提交。Engine 先追加並 flush `record_committed`，再發布記憶體 records 並以 temporary/replace 寫 `record.json`。副本失敗只記 log，不撤回已 flush 的 journal。[`RecordEnvelope` 與 `RunManifest`](artifacts.py) 說明 scope、commit_seq、revisions、operations 和資訊用 schema；schema 不用於 runtime 驗證。[Encoder](encoding.py) 將非有限值轉 null，只有作者 record 或 summary 允許降級 repr。I/O failure 和必要 metadata 不降級。

Author return 為非 None 的 BaseModel 且成功時才寫 `summary.json`，不算一次 commit。`RunEnded.summary` 只記是否寫過；摘要先於終局 journal／manifest，單靠檔案存在不能判定成功。讀摘要用 `saved_run.read_summary`。

額外的量測或圖形子目錄由作者建立，原始檔與圖由作者的 saver 寫。失敗沿作者例外路徑傳出；Stop 不回滾或刪除這些檔。Lab 怎麼從 `Completed` 組 native metadata、決定 completion、用完整 Run ID 命名，見 [Lab〈Native、裝置與前端邊界〉](../../../../zcu_lab/workflows/definitions.md#native裝置與前端邊界)。[`record_with_metadata`](run_metadata.py) 合併明示 identity、snapshot、tag 和 completion，保留已有 device snapshot 與作者欄位。

獨立 Labber 匯出用 [`export.load_trace` 和 `write_outputs`](export.py)。Trace 預設只讀 complete，明傳 `allow_stopped=True` 才收 stopped；不收 partial 或 unknown，與是否有開始時間分開。只讀 Native major 4。使用實驗的 [Labber 宣告](../README.md#讀寫明確路徑)，須選出或推導出單一通道。`write_outputs` 只寫 Labber，caller 在前面完成科學處理和目的地預檢。[預設 stem 及 callback 的輸入](../../resources/entry/README.md#default_save_stem)與單次 Run 共用；檔案放在 run 開始那天的資料夾，重新匯出會覆寫同一份，見 [SaveLayout](../../resources/entry/README.md#savelayout)。

## Facts 與讀取

每個 executor attempt 追加 `operation_finished`。[`OperationFacts`](../operations.py) 定義 kind、iteration、attempt、時間、outcome、reason、stopped 與 name。現行 kind 是 `call`、`setup_device`、`wait_until`，`run` 只供讀取歷史。Iteration 取最近一層 iteration 的 birth sequence，未在迭代內為 0。Attempt 在同一 iteration 逐 operation 遞增，不因 commit 歸零。Commit 保存該 scope 及 children 當時的 attempts，尚未提交或之後才出現的事實仍在 journal。Facts 不推斷取數 retry、data stop 或裝置讀值；歷史 `acquisitions` 也不轉換或寫回。

### 離線讀取 records

[`saved_run.read_records`](saved_run.py) 從 exact **metadata** run 目錄開啟，走 nested 資料樹，依 `commit_seq` 回傳 `SavedRecord` tuple。傳 `Model` 或 `TypeAdapter(Model)`；異質內容用 `read_records_raw`。錯誤指名來源，不讀 journal 或從 leftover native 檔補 records。若 `record.json` 副本未寫成，離線 reader 看不到那筆，不能區分未提交與副本失敗。`read_summary` 缺檔回 `None`。

## Ask 與顯示

`await env.ask(question)` 以 `request_id` 等一題一個 `Answer`，不回 Optional。等待時是 waiting，成功後同一 coroutine 繼續一次。`Engine.parse_answer` 先對 ID 再驗 schema，不合的回覆不消耗問題。`QuestionMismatch` 帶目前的 pending request ID；提出問題不寫 `QuestionAsked`，只有成功回答寫 `QuestionAnswered`。根 Stop 可打斷等待，不在 control callback 內寫 journal。對話與無答覆的共用契約見 [ADR-0095〈Async 協作與控制命令〉](../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。

`env.plots` 持續保留趨勢圖。Operation 獨立用同 presentation host 的 Plots，回傳或失敗先 `finish`，若再開下一次 operation，開始時會釋放舊圖。若 core 和圖的清理都失敗，保留 core cause 並加 note。`WorkflowPlots.figures` 將目前 operation 圖放在 `operation/<name>` 路徑；workflow 圖不得用此保留前綴。保存圖時從結果重畫，不取 live 圖所在位置。[Measure〈Workflow hosting〉](../../gui/app/measure/README.md#workflow-hosting)說明前端怎麼顯示兩組圖和處理終局。
