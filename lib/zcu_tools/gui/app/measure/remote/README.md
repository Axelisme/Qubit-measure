**讀者：** framework-dev。查找 Measure GUI 程序內的 RPC 方法、wire 欄位和重查條件。

# `gui.app.measure.remote`

本模組將本機 NDJSON RPC 交給作用中的 Measure Controller 或 view。它不宣告 MCP tools，不擁有 stdio。分層見 [ADR-0068〈分層與連線〉](../../../../../../docs/adr/0068-remote-transport.md#分層與連線)；agent 入口見 [Measure MCP](../../../../mcp/measure/README.md)。

## Owners

| 入口 | 查什麼 |
| --- | --- |
| [`method_entries`](method_entries/) | 方法名、handler ref、參數、逾時、readonly、operation policy 及 agent exposure。`rpc.catalog` 由同一份宣告投影。 |
| [`method_specs.py`](method_specs.py) | 不載入 Qt 的 method schema 與期限。 |
| [`dispatch.py`](dispatch.py) | `METHOD_REGISTRY` 公開匯入入口，將宣告綁上實際 handler。 |
| [`handlers`](handlers/) | 回覆欄位及 owner 錯誤的 wire 轉譯。 |
| [`service.py`](service.py) | `RemoteControlAdapter` 注入 Measure 的 control identity、writeback key aliases 與診斷。 |
| [`form_observation.py`](form_observation.py)、[`form_description.py`](form_description.py)、[`form_errors.py`](form_errors.py) | Form 全表／單層觀察、路徑陣列解碼，以及 `CfgPreconditionError` 的轉譯。 |

NDJSON frame、共用 queue、response delivery 與編碼失敗見 [Shared GUI〈Remote response delivery〉](../../../README.md#remote-response-delivery-remote)。共用 envelope 在 [`gui.remote.wire`](../../../remote/wire.py)。

## Wire contract

先用 `wire.version` 核對 [`WIRE_VERSION`](wire_version.py)，不同版本不 attach。`GUI_VERSION` 是 app revision，不代替 wire 檢查。一條連線最多一筆 in-flight RPC，request／response root 都是 JSON object。`value.read` 的未知 key 回 `invalid_params/unregistered_source` 並附 `data.path`。

### SoC replies

MCP 全域狀態與 `soc.info` 的分工見 [Runtime 與回覆](../../../../mcp/measure/execution.md#runtime-與回覆)。

`soc.connect(kind="remote", ip, port)` 在 board 安裝後回 `{soc: {description}}`；失敗不卸載原 board。`soc.info` 回 `description`、`address` 和 `port`；直接安裝的 board 後兩者為 null。`include_cfg=true` 另回完整 QICK `cfg`。沒有 SoC 回 `precondition_failed`。裝置與 SoC 的 owner 契約見 [Session〈SoC 配對與釋放〉](../../../session/README.md#soc-配對與釋放)。

## Authority and dispatch

MCP 如何查控制權與接手連線，見[連線與觀察](../../../../mcp/measure/operations.md#連線與觀察)。

握手及需要的 `auth` 後，用 `control.connect` 設定 socket 的 `label`（預設 `agent`）和 `mode`（預設 `owner`）。未設定前可讀 readonly methods、`rpc.catalog` 和 `control.status`，寫入回 `not_holder`、acquire／release 回 `readonly_connection`。同設定重複 connect 無作用；換 label 或 mode 會回 `invalid_params`，須重連。Label 不是 credential。

新程序從未鎖定的 Local 開始。Control 方法回 `{holder, locked, online, me}`。`holder` 是 `gui` 或 `rpc:<label>`。Local 永遠 online；Remote 有同 label 的已初始化連線便 online，包括 readonly 連線。`me` 須為與 holder 相符的 owner socket。Control refusal 附 `holder`、`locked`、`online`。明示 acquire 遇鎖定回 `control_locked`、另有 online holder 回 `control_held`。試圖從有 modal 的 unlocked Local 取得權限，無論自動或明示 acquire，都回 `local_busy`（「Local 使用中」）。選擇與規則見 [ADR-0070〈連線與轉移〉](../../../../../../docs/adr/0070-control-identity.md#連線與轉移)。同 label owner acquire 可重複；holder release 回 unlocked Local，其他 owner release 回 `not_holder`。

未標 readonly 的方法在執行時核對 holder；`operation.await` 是唯讀詢問，問的人不必是 holder；之後的 holder 可請求取消。一般 handler 用 `OwnerScheduler.post()` 加有界等待，不能改成無限期 `call()`。`off_main_thread` 預設 `False`，只給 readonly、thread-safe 且立刻返回的讀取。一條 IO worker 服務所有連線，在那裡等待會擋住每個 client。`operation.await` 用它在 owner 忙碌時也能回答，不讀取 Controller、State、版本表或 Qt。逾時或回覆失敗不表示 mutation 沒執行，dispatch 不暗中 refresh、重試或 rollback，見 [ADR-0068〈Method 與一致性〉](../../../../../../docs/adr/0068-remote-transport.md#method-與一致性)。

[Tab admission](../README.md#tab-admission) 先於來源 operation ID 比對。`unknown_tab` 投影 `INVALID_PARAMS`、空 reason；其餘保留 domain reason/message。Run 在 admission 前拒絕非空 `aliases`（`run_aliases_not_supported`）；省略、null 或 `{}` 不換來源。執行 `accept()` 時若遇 `CfgPreconditionError` 走 [`form_errors.py`](form_errors.py)。Diagnostic 由 `RemoteControlAdapter` 獨立推送，不依 EventBus 訂閱；agent 的非同步終局讀 operation reply，與診斷分開。

## Point selection

`point.use` 必須傳 `label`：字串選該 point，null 選目前 entry 的 Global。省略回 `invalid_params`。`point.new` 的 mode 為 `inherit`（預設）、`empty` 或 `clone`；最後一種必須傳同 entry 的 `clone_from`，其他 mode 不收。複製範圍及錯誤見 [`h_point_new`](handlers/point.py)。兩者回 `{entry_name, point}`，Global 的 point 為 null，沒有 kind 欄。準備失敗保留選擇；若 point 已建但未安裝，用 `point.use` 恢復，不重送 New。

## Point availability

`point.list` 回 `{entry, points}`，無 entry 時為 `{entry: null, points: []}`。每列有 `label`、`description`、`available` 與 `error`。只讀 parameters 文件的結構、schema 版本和 `general.description`，不驗全部元件、不讀 library 或 aliases。個別壞檔回 unavailable 和含路徑的錯誤，不擋其他列；目錄探索失敗才讓方法失敗。Availability 不是 Load／Save 或 `point.use` 的額外 gate。回覆欄位見 [`h_point_list`](handlers/point.py)；不可用列的停用、提示和 clone 選項由 [`EntryDialog`](../../../session/ui/entry_dialog.py)處理。

## Context snapshot

`context.snapshot` 以固定 capture 投影 `target`、`point`、`library` 與 `aliases`。Target 是 `{entry_name, point}`，Global 的 point 為 null。Library 是持久 Spec，不附 provenance 或解析資產。`global`、`point`、`module_cfg` 是 [`ContextSource.document`](../../../session/context_types.py) 的內部來源識別，與此方法的四個投影欄位無關。

無 `path` 或 `summaries` 時，owner 驗完整投影。`path` 從上述四個根欄位之一開始，字串是 literal key，非負整數是清單索引，回覆帶回所請求的 path。它優先於 summaries。Owner 只驗所選 subtree；回覆 `{target, aliases, path, value}` 還須編碼 `target` 和完整 resolved `aliases`，這兩個必回欄位不在未選 sibling 隔離承諾內。無效路徑先報第一個不能讀的 segment。

`summaries=true` 保留 scalar、mapping，將 array／list 葉投影成形狀或項數。只驗必要結構和輸出欄位，不預驗未輸出元素；輸出的壞值或 used-source 錯誤仍使請求失敗。Wire 不把非有限值或不支援的值換成 null 或空資料；這與 [Analysis presentation](#analysis-presentation) 的摘要轉換不同。Handler 不重做 resource schema 驗證，見 [`h_context_snapshot`](handlers/context.py)。

## Library creation

`context.ml_list_roles` 列範本，`context.ml_render_role(role_id)` 用作用中文件 capture 回 `{kind, default_name, content, errors}`。`content` 是 library 寫檔形狀，含根和 inline 子項的 `type` 或 `style`，Slot 是 key。不完整也回已有內容；errors 用存檔路徑，如 `['waveform','length']`，不含生成的 Form wrapper。

角色佔位符取同名 resolved aliases，不取 entry 名稱。缺必要 alias、未知 role 或 Slot 模組種類不相容回 `invalid_params`。Render 是 readonly，不建目錄、不寫檔或換焦點。需要補值、落檔和安裝時，見 [MCP〈Library template RPC〉](../../../../mcp/measure/operations.md#library-template-rpc)。

## Installed-file reload

`context.reload` 必填 `path`、`expected_revision`。後者是已安裝的 base revision，不是編輯後檔案的 hash；原本沒有 library 或 aliases 時用 null。讀候選並安裝，不回寫。錯誤路徑或內容回 `invalid_params`，舊 base 回 `precondition_failed/revision_mismatch`，非 holder 在變更前回 `not_holder`。可重載該 session 的已安裝文件，包括選 point 時保留的 Global 文件；查已裝路徑與 revision 見 [Session〈檔案重讀與 revision〉](../../../session/README.md#檔案重讀與-revision)。跨程序改檔與 watcher 的分工見 [ADR-0075〈Agent 編輯規則〉](../../../../../../docs/adr/0075-agent-interface-layers.md#agent-編輯規則)。

## Fixed element paths

內部 `tab.describe_cfg`／`tab.edit_cfg` 的 canonical 路徑接受字串欄位名與 FixedList 的整數 index，例如 `["tones",1,"gain"]`。`elements` 列原 index、captured name 和 typed path；非固定 list 為 null。數字字串不轉 index，bool、越界或 inactive 路徑由 Form 拒絕，`form_path` 保留完整請求。Agent 請用 `draft.describe` 的 logical `target.elements`。

## Form commands

`draft.read` 和內部 `tab.describe_cfg` 的 `diagnostics` 包含整表，即使 tone 未被選取；各回 logical、canonical 路徑，加目前 message 與原始 name／index。它不讀 Qt 尚未提交的文字。`seed_source`、`seed_status` 依 [Seed diagnostics](../../../form_adapter/README.md#seed-diagnostics) 投影 Open／Defaults 的事實。`uncalibrated` 只把作者的 `calibration="uncalibrated"` 投影為 true，沒宣告是 null；沒有把種子標成 measured 的宣告。局部 errors 仍只表示所查部位。

內部 `tab.run_cfg_command(tab_id, path, name)` 在 canonical model-field path 執行命令；description 列 `name`、`label`、`target`、`inputs`。Sweep 命令掛在 sweep 欄位，不掛在座標或採樣葉。三個 canonical 方法 `tab.describe_cfg`、`tab.edit_cfg`、`tab.run_cfg_command` 都不對 agent catalog 開放。欄位轉換與命令規則見 [ADR-0079](../../../../../../docs/adr/0079-form-field-transitions.md)。

## 草稿讀寫

`draft.read`、`draft.describe`、`draft.edit` 都收具名 target：

| `kind` | 其餘欄位 |
| --- | --- |
| `tab` | `tab_id`。 |
| `workflow` | `tab_id`、`form`（`plan` 或 `tunables`）。 |
| `writeback` | `tab_id`、`pane`（`analysis` 或 `post_analysis`）、`id`。Module 用 Spec 路徑，parameter 只收根 `[]` 的 `value`，record 和 arb 只讀。 |

`draft.read` 缺 `path` 或用 `[]` 表示根，回該範圍的 `input`、`values`、`errors`；tab 另回整表 `diagnostics` 和 Run 放行所用的錯誤。`input` 的引用投影成 library key，inline 仍帶 Spec 標籤，不含生成 wrapper。局部 `input` 要先從回覆列的路徑切掉 `path` 前綴才能索引；`diagnostics` 始終從整表根定址。普通 mapping、純量清單不能以 API 讀內部鍵或位置，即使錯誤列用其位置標示驗證原因。

`draft.describe` 必填 `path`，回同一次觀察的 `target` 與單層 `children`，包括 `input_present`、`input`、`value`、`value_status`、局部 `errors`、`selector`、`source`、`readonly`。Model-list 的既有元素用原始 index 定址，`input_present` 為 true。唯讀狀態包含祖先引用及欄位宣告。讀取不切焦點、不重抓來源，observer 或 busy 時仍可讀。

`draft.edit` 必填 ordered `ops`；每筆帶 `path` 及 `value`、`select` 或 `command` 之一。字串內的點不拆段。生成的 module selector 用 `select`／`command`，含 selector 的容器不可用 `value` 整筆替換；普通 union 照常。結構或來源拒絕回 `ops[i]`、請求路徑，不安裝前綴；可表示的一般無效值仍可留在草稿。回 `{changed, errors}`。變更實驗 tab 時才切 Run pane；修改 writeback 則標該項未套用。編輯需 holder 並受各 target 的 busy、lifetime 限制。實驗 tab 另驗通知重入，no-op 也先驗；成功改稿不更換 base，只發布一次。無效路徑回 `invalid_params/form_path`，`data.form_path` 保留原請求。框架 logical path 與 canonical path 的差異見 [Form adapter〈Logical 操作〉](../../../form_adapter/README.md#logical-操作)。

## Recipe 欄位

Recipe 作者怎麼用 `read`、`set`、`select`、`command`、override 和 `check_ready`，見 [Recipe〈作者可呼叫的操作〉](../../../../../../zcu_lab/recipes/README.md#作者可呼叫的操作)。這些欄位操作走 [草稿讀寫](#草稿讀寫)；Run 的 `conditions` 用根觀察，不是 canonical wrapper，逐筆 override 不是一筆 batch 交易。

## Source refresh

`tab.refresh_sources` 保留原稿；`tab.reset_cfg` 重建 defaults。兩者可帶單次 `aliases` 覆寫，回 unwrapped `input` 及 logical `values`／`errors`，不寫全域 aliases。讀取與來源更新規則見 [ADR-0065〈固定來源與 Form library key〉](../../../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)。硬體占用和儀器讀取失敗回 `precondition_failed`，`reason` 分別是 `device_busy` 和 `device_read_failed`，`message` 與 GUI 使用同一段訊息。

## Startup scripts

MCP 的啟動參數與腳本選擇見 [Startup scripts](../../../../mcp/measure/operations.md#startup-scripts)。

`connect(script=...)` 只對新啟動的 GUI 傳腳本，不在 attach 重跑；attach 帶明示腳本選項會被拒。啟動旗標與可信範圍見 [ADR-0064〈Measure 啟動腳本〉](../../../../../../docs/adr/0064-process-startup.md#measure-啟動腳本)。RPC ready 不表示背景 startup 已結束；Run 仍等終局，啟動錯誤和清理見 [Measure〈Composition root〉](../README.md#composition-root)。

## Workflow namespace

`workflow.open/close/start/status/tunables/stop/cancel/records/figures/figure/answer` 走 [同一 headless owner](../README.md#workflow-hosting)，不看目前 GUI mode 或 tab。`tab_id` 指草稿、`run_id` 指 native run。`status` 缺 run ID 時列 catalog 和打開的 tabs。Start 回 Measure `operation_id`，不證明已接受 native run。供 UI 和 RPC 共用 owner 的理由見 [ADR-0068〈Workflow 使用同一 Measure owner〉](../../../../../../docs/adr/0068-remote-transport.md#workflow-使用同一-measure-owner)。

Start 和 Tunables Apply 接 [草稿讀寫](#草稿讀寫) 的 logical ops。Start 的空陣列是對 fresh defaults 套零步，省略或 null 才用 shared draft；Apply 的空陣列提交目前 tunables。Busy 時 Plan 不可編輯，單改 tunables 草稿不發布。Start／Apply 的 invalid Form 回 `form_errors` 與 path/message；拒絕操作指向 `ops[i]`。不預期的 producer 錯誤回 `controller_error`。圖名與 status 不需渲染，`workflow.figure` 才回 `png_b64`；終局後可讀最後圖組和已提交 records。

`pending_question` 是 `{request_id, question_type, question, answer_schema}` 或 null。陣列 `live_paths` 是 native status 的投影。`workflow.open` 回新 tab，內容和 `status` 列的 tab 相同。`workflow.cancel(run_id, scope="workflow", expected=None)` 在 status 之外追加 `accepted`、`reason`、`candidates`；省略 scope 取消整條 workflow，Stop 也指根。Answer 要附 `run_id`、`request_id` 和答案，成功回原 `operation_id`。先比 ID；已過期或無 pending 回 `precondition_failed/question_mismatch`，附目前 pending ID 或 null；欄位錯回 `invalid_params/answer_validation`，兩種拒絕都不消耗問題。

`last_exchange` 是最近一題已答或已取消的問題，帶 `answered` 或 `cancelled`，以及已接受答案或 null；等待回答時為 null，問題只在 `pending_question`。已答不等於已完成 run。問題／回答和停止邊界見 [ADR-0095〈Async 協作與控制命令〉](../../../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。Records 另回保存目錄、UTC commit time、read-order revision、具路徑的 model name、作者 record 及實際 operation 嘗試。

## Workflow operation facts

Workflow operation wire 只投影 operation 身分、時間、outcome、reason、stopped 與作者提供的 name。裝置證據在 `RunRecord.metadata["device_snapshot"]`，不在這個 wire；見 [ADR-0062〈裝置讀回〉](../../../../../../docs/adr/0062-experiment-workflow.md#裝置讀回)。它不帶 [Analyze summary lines](#analysis-presentation)。`stopped` 是 operation 的停止事實，不表示取數是否完整；runtime 自己命中 `stop_condition` 的診斷留在 [取數端 Stop 與 Retry](../../../../experiment/v2/runtime/README.md#stop-與-retry)。

## Operation lifecycle

內部的 `operation.active` 回 `{operations: [{op, tab, kind, by, doing, elapsed_s}]}`。
`op` 是 GUI 程序內的整數，傳給 `operation.await`、`operation.cancel` 的 `operation_id`。沒有 tab 時回 null；`kind` 是 `run`、`analyze`、`workflow`、`startup`、`device` 或 `soc`；`by` 是 `user`、`agent` 或 `system`。`doing` 是顯示文字，`elapsed_s` 從 handle 開啟算起。Agent 讀 [MCP `status().running`](../../../../mcp/measure/execution.md#runtime-與回覆)。取消錯誤見 [Measure services〈取消〉](../services/README.md#取消)。

`operation.await` 不等待、不收 timeout：還在跑回 `reason="pending"`，結束回 `reason="completed"`，帶終態及失敗診斷。要等到結束的 client 隔一段時間再問，間隔內不佔用連線；MCP 的 [`wait(op)`](../../../../mcp/measure/execution.md#runtime-與回覆) 這樣做。再問仍保留的 terminal handle 會得到同一個終局，多個 client 同時問也一樣。終局只在 [`OperationHandles`](../../../session/operation_handles.py) 的有界 cache 保留，按項目數淘汰，不承諾可查幾秒，也不跨 GUI 程序。Handle 與 lease 分工見 [ADR-0066〈問題與決策〉](../../../../../../docs/adr/0066-operation-lifecycle.md#問題與決策)。

## Run scope control

`operation.status_scope(operation_id)` 回 `live_paths`；Run 不再作用時是空陣列。`operation.cancel_scope(operation_id, scope, expected=None)` 只作用於所指的 live Run，舊 handle 不命中新 Run；回 `{accepted, reason, candidates}`，不帶位置，`candidates` 只在多筆命中時列出完整路徑。Selector 規則、候選與跨程序分界見 [ADR-0095〈路徑、選擇器與跨 process 投影〉](../../../../../../docs/adr/0095-workflow-recipe-cooperation.md#路徑選擇器與跨-process-投影)。GUI 路徑以 `run` 起頭；recipe 只接 schedule／acquire 的尾段。

`tab.snapshot` 的 `tabs[i].result_state` 有 `source_operation_id`、`available`、`stop_requested` 和 `revision`。即使路徑和可用性沒變，`revision` 也可分辨結果被替換。`stop_requested` 投影被接受的 GUI Stop 或 selector cancel，不記 core 自行停止，也不因 core 失敗消失。不要從旗標或 `failed` 推斷可用性；查 `available`。保存用 `completion` 和收尾錯誤見 [Run 證據](../services/README.md#run-證據)。Analyze 的 failed outcome 對 recipe 交 `repr(error)`，不重建例外類型，見 [ADR-0095〈Async 協作與控制命令〉](../../../../../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。

## Analysis presentation

指定 `operation_id` 讀 `tab.get_analyze_result` 或 `tab.get_post_analyze_result` 時，回 `presentation: {run_id, stage, figure_names, figures_replaced}`。`run_id` 取 Run／Load 的 metadata（缺則 null），不是 Analyze 身分；`stage` 是 `primary` 或 `post`。`figures_replaced` 表示此次成功提交替換了同來源同 pane 的非空圖組，不報寫檔。換 Run／Load 清原歷史；換 Primary 也使 Post 失效。

Primary 另可回有序 `presentation.summary_lines`，無文字省略欄位。它與 GUI 由同一次發布取得，不進 native `summary`、`RunMetadata` 或 [Workflow operation facts](#workflow-operation-facts)。採集文字的內容由 [Figure style 的 R10](../../../../../../zcu_lab/v2/figure-style.md#r10圖放理論重點採集設定放摘要) 規定。

分析 summary 使用 [Measure 的共用摘要轉換](../README.md#immutable-definition-values)，不改實驗的 key 或從圖名猜元素。非有限值在 summary 用 null，路徑與 `non_finite` 原因回 `invalid`，歷史檔不保存這份 `invalid`。已發布的 figures-only 結果回 `summary: {}`，沒有結果回 `summary: null`。

## Completion and provenance

要查當次 Analyze，先比較開始回覆的 native `operation_id` 與 `tab.snapshot` 的目標 `tabs[i]` 上的 `analysis_state.source_operation_id` 或 `post_analysis_state.source_operation_id`，再帶 ID 讀結果。`params` 是發布結果所用的選項，不是目前草稿。Post start 回 `result_read_timeout_seconds`（固定 60 秒）與可直接用的 `recovery` RPC envelope。Post 結果 handler 自己的上限也是 60 秒。逾時後再查 snapshot 和結果，不重跑；即使在兩次查詢間換 pane，讀舊 ID 仍回 `result_superseded`。MCP handle 不是 native ID。

`tab.snapshot`、`tab.analyze` 的 start reply 及 source-bound analysis 的 `operation_state` 回 `raw_data: {run_id, saved}`（在 snapshot 位於 `tabs[i]` 內）。ID 在保存之前已存在；`saved` 只看 tracker 中所有 measurement_data 是否已存，不查磁碟，只存分析不算。唯讀 snapshot 的頂層 run_id 在至少一項持久輸出成功後才確認。

Run 不自動存資料。`tab.save_data`／`tab.save_artifacts` 同步將完整保存報告投影成 [`SaveSnapshotWire`](save_types.py)；即使全部輸出失敗仍帶原 Run ID。應查各輸出的 status／error，不從 ID 推斷成功。沒有 Save handle，不用再 await；選填的 Run／Analyze ID 是來源綁定。保存放行見 [Measure artifacts](../artifacts/README.md#save-的放行)，檔案版面見 [Entry〈SaveLayout〉](../../../../resources/entry/README.md#savelayout)。

分析 artifact 用 `{section:"analysis", name:"results"}` 或 `{section:"post_analysis", name:"results"}`。`members["figure:<name>"]` 的首項是 native Database PNG，之後才是 point／global copy，失敗嘗試也保留位置。用 `presentation.figure_names` 取 name。要讀已提交分析的原生圖，用 `tab.get_figure` 加 `name`、`operation_id` 和 `subtab_id`；回 `png_b64` 與 decoded `bytes`，不改選圖或正式 Save。不存在的圖或被替換的結果回 `precondition_failed`，後者的 reason 是 `result_superseded`。具名請求不收 `out_path`，未具名的 view read 可用。

## Captured writeback

`tab.writeback_preview` 回當下候選、不帶 revision；`subtab_id` 須對應 adapter 已宣告的分析能力。`destination_context` 只投影 `{entry_name, point}`，global 的 point 為 null；未開 entry 時兩欄為 null。`unavailable_reasons` 只在提案被省略時出現，逐條說明原因。預覽和提交查位置的時機見 [Writeback〈Apply〉](../writeback/README.md#apply)。Record 用 kind `record`、ID `record-<n>`、written key `records`，`proposed` 投影 `RecordWriteback.record`。樣本檔見 [Entry〈樣本歷史〉](../../../../resources/entry/README.md#樣本歷史)，提交事件見 [Entry〈Records ledger〉](../../../../resources/entry/README.md#records-ledger)。Arb 用 kind `arb_asset`、ID `arb-<n>`，preview 的 `proposed` 為 `{sample_count, duration_us, peak_abs}`，並另回與現有資產的比較；同名異樣本時帶 `warning`。收據回當次 owner 確認的 `status`、`sample_count`、`duration_us`。Parameter 預覽可回 `create_kind`，意義見 [Writeback〈Apply〉](../writeback/README.md#apply)。

`tab.writeback_accept(tab_id, stages)` 收 `{subtab_id, ids, edits?}` 清單；編輯須對應同 pane 已選 ID。單項格式與 `tab.writeback_write` 相同，為 `{id, target?, value?, edits?}`。Module 的 `edits` 用有序的 logical Spec ops，parameter 用 `value`。兩個入口的 module 驗證錯回 `form_errors`，`data.errors` 用可交給 `edits` 的路徑。只改不交用 `draft.edit`。兩 pane 都交時，`stages` 必須 Primary 在前；倒序或重複回 `invalid_params`，不代排序。[Captured acceptance](../writeback/README.md#captured-acceptance) 列開始寫入前的預檢。這些拒絕走 RPC error；進入逐 pane Apply 後的失敗走正常回覆 `{status: "failed", written, error}`。成功則 `status: "completed"`、`error: null`。`written` 逐提交 pane 列 `{subtab_id, ids}`，IDs 只含確認成功的項目。

用 `tab.writeback_begin(tab_id)` 保留一次性 `submission_id`，先帶到 `tab.writeback_write`／`tab.writeback_accept` 才能以它重查。`tab.writeback_receipt(submission_id)` 回 `{submission_id, tab_id, status, completed, error}`，completed 逐列為 `{subtab_id, item:{id, kind, target, value, destination}}`。Destination 固定 `{entry_name, point}`，已提交的 entry_name 必為字串。值取當次實際寫入，不重讀當今目的地。10 秒 handler 逾時時先查同一收據，再決定後續；不能從逾時推斷可重送。pending／completed／failed 的意義見 [Submission receipts](../writeback/README.md#submission-receipts)。捕捉候選與 Apply 不必相同的理由見 [ADR-0075〈Captured writeback acceptance〉](../../../../../../docs/adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。

## Saved results

`results.list` 回 `{total, runs, issues}`，每次重新掃描，不取 GUI 瀏覽器索引。無 Database 時 `total` 為 0，兩個陣列為空，不必開 entry。掃描範圍、資料來源和壞檔隔離見 [Measure〈Results index〉](../results.md#results-index)。

四個參數都可省略。省略篩選就不限制，同時給就全部要符合：

| 參數 | 意義 |
| --- | --- |
| `entry` | Database entry 的完整名稱，只掃這個 entry；不存在時回 0 筆，不是單段名稱回 `invalid_params` |
| `experiment` | 實驗名稱包含這段文字，不分大小寫 |
| `search` | 身分、角色、cfg 與 analysis 的文字包含這段文字，規則與瀏覽器的搜尋框相同 |
| `limit` | 最多回幾筆，預設與上限見 [`results_types.py`](results_types.py)；超出範圍回 `invalid_params` |

`total` 是符合條件的總筆數，大於 `runs` 的長度表示清單被截斷；沒有翻頁，要再加條件。`runs` 依 `run_id` 新的在前，沒有 `run_id` 的排最後。

每 run 回 opaque `key`，absolute `run_path`、可為 null 的 `data_path`、analysis 路徑，以及 `entry`、`run_id`、`experiment`、`point`、`roles`、`at`、`figures`、`issues`。`figures` 是 `run_path` 下 `figures/` 內的檔名。`at` 為歷史 `started_at`，未知身分與時間回 null，未知 roles 為空。Top-level issues 含 `entry`、absolute `path`、`reason`，Database 根錯誤的 entry 為 null。`issues` 只含這次掃到的 entry，不受 `limit` 影響。不回完整 cfg／analysis 文件或陣列。

`results.figure(run_key, figure)` 用該 key 和 `figures` 的確切 PNG 檔名回 `{mime_type:"image/png", png_b64}`，不接受任意路徑。查無 run／名稱回 `invalid_params`，reason 分別為 `unknown_result_run`／`unknown_result_figure`；越界與 I/O 失敗走共用錯誤。兩次呼叫間成員及內容可變，不自動重試。兩個方法都是 catalog 裡的 readonly RPC，而非專用 MCP tools。

## Predictor sources

先用 `predictor.list_files` 讀目前 entry 下 `predictors/` 的排序 `.json` 檔名。不必選 point，沒開 entry 或目錄不存在回 `{files: []}`。`predictor.info`、`predictor.predict`、`predictor.calibrate` 的 entry 檔與 inline params 二擇一，見 [Predictor handlers](handlers/predictor.py) 的輸入與各 reply。三者都不寫來源，但 `predictor.calibrate` 仍須 holder；`predictor.info`、`predictor.predict` 和 `predictor.list_files` 標為 readonly。Frequency 用 MHz，offset correction 用 Φ0。用檔名查詢時，無效檔名／內容回 `invalid_params/invalid_predictor_file`，讀取失敗回 `precondition_failed/predictor_file_unavailable`，缺 entry 回 `precondition_failed/no_entry`。數值參數與衝突的原因查 [method entries](method_entries/predictor.py)。

## Named dialogs

`view.open_dialog(name)` 開啟或聚焦對話框，最小化時恢復；可見後才回 `{name}`。`view.dialog_screenshot(name)` 只擷取可見的視窗，回 `{name, png_b64, bytes}`，不開窗、不動焦點、不寫檔。兩者都要 holder。名稱從 [`DialogName`](dialogs.py) 產生，與 Qt registry 和 `view.snapshot.open_dialogs` 共用。Snapshot 列出最小化視窗，但不能擷取該狀態。未知名稱回 `invalid_params`；沒有 Qt、開窗後不可見或擷取關閉／隱藏／最小化視窗時回 `precondition_failed`。見 [ADR-0068〈Measure 具名視窗〉](../../../../../../docs/adr/0068-remote-transport.md#measure-具名視窗)。

## Shutdown receipt

`app.shutdown` 在同一 owner dispatch 先查任何 live handle，`tab.close` 只查目標 tab 的 handle。有則 `busy`；通過才查尚未保存的 `run/measurement_data`。`discard_unsaved` 只豁免後一項。`app.shutdown` 另須已有 view。

接受後在回覆的 terminal send 觸發關窗：writer 卡住先不關；成功交給 OS 或送出、斷線、enqueue 失敗的終局都允許關窗。收據的 `shutting_down` 和 PID 不證明已退出，沒有收到也不證明未接受；deferred Qt close 解的是重入，不是 socket 交付。Transport 的 terminal send 和失敗回呼見 [Shared remote adapter](../../../remote/README.md)，觸發後的工作收尾見 [ADR-0066〈Shutdown 與 device 資源〉](../../../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。

## Contract references

- [ADR-0065〈固定來源與 Form library key〉](../../../../../../docs/adr/0065-cfg-editing.md#固定來源與-form-library-key)：Form context 與 library 來源。
- [ADR-0008〈Writeback proposal 與提交〉](../../../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)：草稿與活躍目的地的分界。
- [ADR-0063〈Run 輸出位置與 writer 權責〉](../../../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)：歷史來源決定存放位置。
- [ADR-0088〈資源版本表〉](../../../../../../docs/adr/0088-gui-state-owner-and-versions.md#資源版本表)：版本由發布的資源更新。
- [ADR-0075〈Recipe 寫回審查圖〉](../../../../../../docs/adr/0075-agent-interface-layers.md#recipe-寫回審查圖)：審查圖與正式保存的分界。
