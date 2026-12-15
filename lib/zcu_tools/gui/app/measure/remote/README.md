# `gui.app.measure.remote`

**讀者：** framework-dev。量測 GUI 的 RPC 方法、控制權與來源投影契約。

This package is the GUI-process side of measure-gui remote control. It exposes a
local NDJSON RPC surface over the live `Controller` and injects the application's control identity into shared remote dispatch.
The package pushes diagnostics independently of EventBus subscriptions.

The agent-facing MCP bridge lives in `zcu_tools.mcp.measure`. This package does
not declare MCP tools and does not own stdio transport.

Record writeback uses kind=`record`, IDs `record-<n>` and `written.records`.
The preview's `proposed_value` carries the adapter's JSON object unchanged.
Wire version 123 removes the old sample names without aliases. Component records
live at `records/components/<target>.jsonl`; the event ledger stays at `records/ledger.jsonl`.

Parameter writeback preview 回傳 `create_kind`，None 不建立元件，字串是 adapter 指定的 registered kind。
Apply 才在作用中文件建立缺少的元件，item ID 與 receipt 格式不變，見 ADR-0008。
此變更將 WIRE_VERSION 升為 138、GUI_VERSION 升為 171。

## Point selection

`point.use` requires `label`: `{"label": "bias-a"}` selects that point;
`{"label": null}` selects the opened entry Global documents. Omitting label is
`invalid_params`. Both return `{entry_name, point}`, with point null for Global.
Existing tab captures remain unchanged. Preparation failure preserves selection.

`point.new` requires label and accepts mode `inherit` (default), `empty`, or
`clone`. Inherit copies Global parameters, library and aliases. Empty creates
minimal parameters with the requested description and no library or aliases.
Clone requires a same-entry `clone_from`; other modes reject that source.
For example, `{"label": "copy", "mode": "clone", "clone_from": "bias-a"}`
creates and selects a copy. The response is `{entry_name, point}`.
Neither method returns a kind discriminator.

## Context snapshot

`context.snapshot` 回傳固定 capture 的 target、point、library 與完整 aliases。Library 只投影持久 Specs，不回傳 `provenance`，也不 materialize assets。Target 統一為 `{entry_name, point}`，global 的 point 是 null，不再傳 kind。Source binding 的文件種類使用 `global`、`point` 與 `module_cfg`，不接受舊種類值。133／166 涵蓋 global／point 的作用中三筆 files、EMPTY／GLOBAL／POINT readiness、point.use 的必填 nullable label 與無 kind 回覆，以及 writeback preview／receipt 只報 entry_name、point 的目的地。Entry 與 point 共用 `parameters.yaml`／`library.yaml`／`aliases.yaml`；前次檔名統一對應的版本是 132／165。

省略 path 與 summaries 時，owner 驗證完整 schema，wire encoder 再驗證所有輸出值。`path` 是從 `target`、`point`、`library` 或 `aliases` 開頭的陣列。字串段是原樣使用的 key，非負整數段是清單索引。Owner 只讀驗所選部分，path 優先於 summaries。回覆帶回同一個陣列。選整個 component 或 subtree 時，該層的完整投影契約仍適用。未選 sibling 的壞 schema、nonfinite 或 library source fault 不再擋住正常 point leaf。Invalid path 保留第一個不可讀 segment，不先驗其他 sibling。

`summaries=true` 保留 scalar 與 mapping，將 array/list leaf 改為形狀或項數。Owner 驗證輸出的欄位與產生形狀所需的結構，不預驗未輸出的 list elements 或未知欄位。輸出的壞 scalar、必要欄位缺漏與 used-source 故障仍失敗。真正送上 wire 的 nonfinite 或 unsupported value 一律拒絕，不換成 null 或空資料。Handler 只做表示與 wire 轉換，不重做 resource schema 驗證。

## Owners

- [`service.py`](service.py)：`RemoteControlAdapter`, a measure-gui subclass of shared
  `RemoteControlServiceBase`; injects control authority, and owns
  writeback key aliases and diagnostics.
- [`dispatch.py`](dispatch.py)：runtime method registry projection; keeps the public
  `METHOD_REGISTRY` import path stable.
- [`handlers/`](handlers/)：grouped wire method handlers bound to controller, control facets,
  or render-view calls.
- [`method_specs.py`](method_specs.py)：Qt-free projection for wire method schema and timeouts.
- [`method_entries/`](method_entries/)：single registration source for method name, handler ref,
  `MethodSpec`, agent exposure, readonly and operation policy and `ParamSpec` shorthands. The
  `rpc.catalog` projection uses those same entries; handler refs are resolved
  only by dispatch.
- [`form_observation.py`](form_observation.py)：tab Form input/values/errors、全表 diagnostics 投影，以及共用 path-array edit decoder。
- [`form_description.py`](form_description.py)：single-layer Form description and field observation。
- [`form_errors.py`](form_errors.py)：將 measure 的 CfgPreconditionError 轉譯為 remote 錯誤；
  來源 provenance 與 precondition 型別由 services/form_contracts.py 擁有。
- [`wire_version.py`](wire_version.py)：measure-gui wire contract version and GUI code revision.

Shared transport primitives live in [`zcu_tools.gui.remote`](../../../remote/README.md): NDJSON framing,
typed request/reply/error envelope, socket endpoint, owner-scheduler dispatch, and
router scaffolding. Typed envelopes live in [`gui.remote.wire`](../../../remote/wire.py).

## Workflow operation facts

Workflow records project executor operation identity, timing, outcome, reason,
stopped state and caller-supplied name. Device snapshots are in
`RunRecord.metadata["device_snapshot"]`, not on the operation wire.
See [ADR-0062](../../../../../../docs/adr/0062-experiment-workflow.md#一個-run-的-operation) for the workflow operation contract.
The operation wire carries neither [Analyze summary lines](#analysis-presentation)
nor program acquisition observations. The runtime logs data-driven early stops
as described in [Stop and Retry](../../../../experiment/v2/runtime/README.md#stop-與-retry).
See [`wire_version.py`](wire_version.py) for the current versions and [Wire contract](#wire-contract) for version history and handshake rules.

## Saved results

`results.list()` returns `{runs: [...], issues: [...]}` from a fresh project-wide Database
snapshot through `Controller.query_results() -> ResultsIndex`. It uses the same
scanner as the Results Browser but runs a new complete scan for each request,
without using the browser's partial or retained index. Each request binds the
configured `Database` to its physical directory, following a directory link at
the root (ADR-0067). The scanner does not read `result` or the ledger. It needs
neither an opened entry nor a selected point and does not change either. A missing
Database returns empty runs and issues.
Top-level issues contain `entry`, absolute `path` and `reason` for Database items
that could not be safely enumerated. `entry` is null for a Database root error.
Escaping paths are not followed and do not hide healthy entries. Each run's
`issues` report failures reading its own files.

Each run includes opaque `key`, `entry`, historical `run_id`, `experiment`,
`point`, captured `roles`, `at`, absolute `run_path`, nullable `data_path`,
`figure_paths`, `analysis_paths`, `figures`, `search_text` and `issues`.
Identity and roles come from `data.h5` metadata, and `at` is its `started_at`.
Unknown identity and time are null; unknown roles are empty.
`figures` lists exact PNG filename selectors. `search_text` includes tone names
from cfg/analysis even when roles captured only one mux component. Full cfg,
analysis documents and arrays are not returned. The caller filters this list;
the browser's display filters do not change the common source.

`results.figure(run_key, figure)` uses that opaque key and one exact filename
from `figures`. It returns `{mime_type: "image/png", png_b64: "..."}` with
the saved bytes, without rendering or analysis. Arbitrary paths are not accepted.
Unknown runs/selectors return `invalid_params` with `unknown_result_run` or
`unknown_result_figure`. Escaping paths and I/O failures retain shared dispatch's
structured errors. There is no retry.

Both methods are readonly and available to observers in the live catalog through
`rpc_call`; they do not add fixed MCP tools. Every call rescans the disk.
Membership and content can change between list and figure. Neither method
creates files or locks, writes results, or changes entry/point selection.

## Captured writeback

`tab.writeback_preview` 回 owner 當下的 draft 候選，不帶 revision。
`destination_context` 只含當下的 `{entry_name, point}`。Global 的 point 為 null，未開 entry 時兩欄皆為 null。
未開 entry 仍可預覽合法 tab，current 值為 null。Apply 仍以 no_context 拒絕。
Arb 資產提案的 kind 是 `arb_asset`。Preview 回樣本數、微秒長度、峰值與現有資產的比較結果，不回樣本陣列。
提交收據回資產 owner 確認的 `status`、`sample_count` 與 `duration_us`，不是 preview 摘要。
`tab.writeback_accept(tab_id, stages)` 接受有序的 `{subtab_id, ids, edits?}` 清單。
`edits` 使用 `tab.writeback_write` 的單項格式，每筆必須對應同 pane 的已選 ID。
單項格式是 `{id, target?, value?, edits?}`。Module 的 `edits` 是有序的 `{path,value}`、`{path,select}` 或 `{path,command}` 操作，使用不含包裝層的 Spec 路徑，例如 `["waveform","length"]`。`value` 仍覆寫參數，`target` 仍是目的地參照。
Owner 在同一次 dispatch 核對全部 IDs、套用草稿編輯，並驗證所有選定的最終草稿，再依 Primary、Post 和各 pane 的候選順序寫入。
草稿驗證失敗保留已完成的草稿變更，目的地寫入尚未開始。
Pane 依 Primary、Post 提交候選，pane 內的實際寫入由保存 executor 依目的地分組；見 [ADR-0063](../../../../../../docs/adr/0063-persistence-ownership.md) 的〈失敗、路徑與遷移邊界〉。接受回覆 `{status, written, error}`，written 以 pane 與穩定 item ID 記錄已確認寫入，不以候選順序推定。
若要在逾時後查當次提交，先呼叫 `tab.writeback_begin(tab_id)` 取得 owner 配置的一次性 `submission_id`，再帶到
`tab.writeback_write` 或 `tab.writeback_accept`。Begin 不代表已寫入，同 ID 重複提交會拒絕。
`tab.writeback_receipt(submission_id)` 唯讀回 `{submission_id, tab_id, status, completed, error}`。
Status 是 pending、completed 或 failed。Pending 包含只 reserve 或仍執行，不能推論沒有副作用。
Completed 的每列是 `{subtab_id, item:{id, kind, target, value, destination}}`。
Destination 是固定的 `{entry_name, point}`，value 是 owner 當次確認的實際值。
Apply 使用提交當下作用中的文件組，global 的 point 為 null，已提交的 entry_name 必為字串。
查詢不重讀當前 draft 或磁碟，僅保留 GUI 生命週期的記憶體 receipt。
10 秒 handler 逾時不表示寫入失敗。Caller 先查該 ID 的狀態，再決定是否重送。
Recipe receipt.items 是成功 ID 對應的原捕捉候選，實際值與目的地仍取提交當下的 draft。
GUI／MCP 的所有權模型允許問答期間的 draft 編輯與替換，見 [ADR-0075〈Captured writeback acceptance〉的 2026-10-23 使用者裁定](../../../../../../docs/adr/0075-agent-interface-layers.md#captured-writeback-acceptance)。
第一次寫入失敗就停止，不 retry／rollback。單 pane `tab.writeback_write` 仍編輯當前 draft。
兩個提交入口在 module 草稿驗證失敗時回 `form_errors`；`data.errors` 的路徑是同一套可交給 `edits` 的 Spec 路徑。
只編輯、不提交時用 `draft.edit`，它和 GUI Edit 對話框共用同一份項目草稿。

## Workflow namespace

`workflow.open/close/start/status/tunables/stop/cancel/records/figures/figure/answer`
call the same headless `WorkflowControlFacet` as Qt panes. Commands do not require
any GUI mode or selected tab. When the GUI mounts a newly opened owner, it selects
the new tab and switches to Workflow mode. `tab_id` names an opened draft owner;
`run_id` names a native run. Status without run_id lists catalog names and all opened tab
snapshots. Start operation_id uses the existing measure operation owner;
submission does not prove native acceptance. MCP exposes the same operation as
an opaque handle for wait.

Use `draft.read`, `draft.describe` and `draft.edit` with
`target={"kind":"workflow","tab_id":"workflow-1","form":"plan"}` (or
`"tunables"`). Reads use the fixed capture and allow observers, including
while busy. Plan edits are locked while a run is busy. Editing tunables does
not publish them; submit through `workflow.tunables` with the native run ID.

Start and Apply take the same ordered `{path, value}`, `{path, select}` or
`{path, command}` ops as `draft.edit`. Paths omit generated wrappers.
Omitted/null Start batches use shared drafts; explicit batches, including
`[]`, apply to fresh captured defaults. Apply ops use the current tunables
draft, and `[]` submits it unchanged. Mutations still require the holder.

Native run mismatch and lifecycle errors preserve reason/data. Invalid Form
values at Start/Apply return `form_errors` with path/message rows. A rejected
operation identifies `ops[i]` and its logical path. Unexpected producer failures
retain `controller_error`. No retry or rollback follows an error or timeout.
Figures and committed records remain readable after terminal delivery. Names
and status do not render; figure returns png_b64 for validated MCP image delivery.
Figures use the pane's same WorkflowPlots projection: workflow names stay
unchanged, current-operation names are operation/<name>. A new attempt replaces
the whole operation group; terminal delivery retains the latest group.
Status includes `pending_question`, a
`{request_id, question_type, question, answer_schema}` envelope or null outside
Ask. Native status also projects pending_request_id, active_path and live_paths.
Active_path is the root-to-first-fork chain; live_paths is a structured list of
all live leaf paths, never a comma-joined string.
`workflow.cancel(run_id, scope, expected)` returns the existing snapshot plus
cancelled/reason/active_path/candidates from the shared resolver. Stop cancels the workflow root. Answer requires run_id,
request_id and answer, and returns the original operation_id. Engine matches the
ID before validating fields. Stale or absent questions return
`precondition_failed/question_mismatch` with current pending_request_id or null.
Invalid fields return `invalid_params/answer_validation`. Neither rejection
consumes the question or records an accepted answer.

Status retains `last_exchange` with the latest question envelope, accepted
answer fields or null, and waiting/submitted/answered/cancelled state. Host
acknowledgement proves answer validation and delivery, not run completion.
Ask retains the original worker and the `workflow` lease until terminal owner
delivery. The owner handles Answer and signals that worker; RPC/UI code never
executes the author. Committed records project their
directory, UTC commit time, read-order revisions, qualified model name and
actual operation-attempt facts alongside the encoded authored record.

## Operation lifecycle

`operation.active` returns `{operations: [{op, tab, kind, by, doing, elapsed_s}]}`
from the GUI's live handle registry. The [method entry](method_entries/operation.py)
marks the RPC internal, so MCP does not expose it through `rpc_call`. Agents read
[MCP `status().running`](../../../../mcp/measure/README.md#runtime-與回覆) instead.
`tab` is the owning experiment or workflow
tab, or null when there is no owning tab, as with startup, device or SoC work.
`kind` is `run`, `analyze`, `workflow`, `startup`, `device` or `soc`. `by` is the captured origin (`user`, `agent` or
`system`). `doing` is display text, not a field to parse. `elapsed_s` is the age
in seconds since the handle opened. Pass the GUI-local integer `op` as
`operation_id` to `operation.await` or `operation.cancel`. Cancelling a live
handle with no hook fails with `not_cancellable`.

`operation.await` distinguishes `reason="timeout"` (work continues) from
`reason="completed"` (terminal status and, for failure, the owner's error).
A cancelled outcome can carry Stop feedback in the same reply, not in a separate
EventBus message. The handle channel assumes one consumer. Concurrent waits can
time out independently; a later wait on a retained terminal handle can read the
settled outcome. Do not rely on feedback replay to concurrent waiters.

## Run scope control

`operation.cancel_scope(operation_id, scope, expected=None)` targets the exact
active GUI Run handle, alongside the unchanged generic `operation.cancel` hook.
`operation.status_scope(operation_id)` returns active_path and structured live_paths.
An inactive Run returns an empty path and an empty list. Cancellation of an inactive handle returns
scope not active and never targets the next Run. The Run owner and workflow host
reuse the experiment Scope resolver and CancelResult. Selectors include kind,
kind#N, operation:<name> and exact full leaf paths. Multiple matches refuse with
reason="ambiguous" and full-path candidates; kind#N only resolves same-parent
sequences. An exact full path can distinguish duplicate leaves across parents, not non-leaf candidates.

The GUI path starts with run. Recipe projects only its schedule/acquire tail
onto the local recipe:<name>/operation#N path. Composite live_paths and cancel
ack candidates omit the GUI run root by the same rule. GUI acceptance and refusal
reasons remain unchanged. Handle and sequence checks are process-local; the combined path
is not an atomic cross-process observation.
`tab.snapshot.result_state.stop_requested` is true when the frontend sent Stop
or an accepted selector cancel during this Run, including descendant cancellation.
Core-owned stops do not set it. The flag survives core failure and does not
classify data completeness. New Run and result replacement reset it to false.
The Run worker samples the flag after core return for persisted `completion`;
see [Run evidence](../services/README.md#run-證據) for the difference from the live
flag. Recipe RunResult reads `stop_requested`, not operation terminal status or
cancel ack. Wire version 134 introduced `stop_requested`.

Stop scope does not decide the [Run outcome](../../../../../../docs/adr/0066-operation-lifecycle.md#取消與互動).
If final drawing, output planning or the acquired ledger write fails and the
result publishes, `operation.await` returns `failed` with the same first-cause
message and Save guidance as the GUI. A core or publication failure produces no
new result. The tab still reports this Run's `source_operation_id` and
`stop_requested`. Read `tab.snapshot.result_state.available` to check for data.

Analyze exceptions settle as failed with `repr(error)` via
`OperationOutcome.from_exception`, regardless of exception type.
Recipe raises the operation error to its author, just as it does for Run.
Root cancellation uses ScriptCancelled after drain and does not overwrite genuine errors.

## Analysis presentation

Operation-bound `tab.get_analyze_result` and `tab.get_post_analyze_result`
include `presentation: {run_id, stage, figure_names, figures_replaced}`.
A completed Primary analysis also includes `presentation.summary_lines` when the
adapter authored lines for that source Run/Load. The GUI Analysis pane shows
these same plain-text lines in order. If no lines apply, the key is omitted.
The text is not part of the native result `summary`, `RunMetadata`, or the
[workflow operation wire](#workflow-operation-facts). The [GUI service owner](../README.md#owners)
shares these lines with MCP. [ADR-0092 presentation rules](../../../../../../docs/adr/0092-experiment-figure-presentation.md#呈現規範)
and [figure-style R10](../../../../../../zcu_lab/v2/figure-style.md#r10圖放理論重點採集設定放摘要)
define what goes in the visible Analyze summary.
Run identity comes from the selected Run/Load metadata, not the live point or
Save receipt. Missing metadata yields null. Stage is primary or post.
Figure names are the native names in that pane's current collection.
`figures_replaced` records whether this successful publication replaced a
nonempty collection in the same Run and pane. It does not report disk writes.
New Run/Load clears this history; Primary replacement also invalidates Post.
An old operation-bound read rejects with `result_superseded` after replacement.
Unbound summary reads retain their `summary` / `invalid` shape. [`summarize_analysis`](../summary.py) converts a dataclass, pydantic model or string-key mapping into a JSON object with the author's keys. Non-finite numbers become null in the summary. Their paths and `non_finite` reasons belong to the wire `invalid` field, not the saved artifact.
For Primary, `h_tab_get_analyze_result` returns `summary: {}` when a
figures-only result has been published, and `summary: null` when there is no
analysis result. See the [adapter publication contract](../../../../../../zcu_lab/v2/gui-contracts.md#capability-宣告與實作)
and the [recipe result contract](../../../../../../zcu_lab/recipes/README.md#作者可呼叫的操作).
Element names and original positions belong to the experiment's summary;
the remote does not infer element identity from figure names or row offsets.

## Predictor sources

`predictor.list_files` returns `{files: [filename, ...]}` from the current entry's
predictor owner. Filenames include `.json`, are sorted, and are relative to its
`predictors/` directory. No selected point is required. No entry or absent
directory returns `{files: []}`. Listing does not validate file content, create
directories or write files. Other I/O failures retain unexpected-error diagnostics.
Use a returned filename with `predictor.info`, `predictor.predict` or
`predictor.calibrate`.

`predictor.info`, `predictor.predict` and `predictor.calibrate` require exactly one
non-null source, `filename` or inline `params`. Omission and null both mean no
source. A filename includes `.json` and names a file in
the opened entry's `predictors/` directory. Predictor control owns loading and
validation; remote only projects errors and numeric replies. No point, component,
alias, dialog state or cache participates. Inline inputs require no entry.
Queries and calibration candidates never write predictor files.

Inline `params` contains model and energies/asymmetry only. Inline prediction and
calibration also require top-level `flux={offset, period, unit}`. Filename sources
use recorded flux and reject a separate flux argument. `resources.PredictorFlux`
owns v2 mapping validation and detached JSON projection. `predictor.info` returns
`{model, params, missing, flux}`; inline info may omit flux and receive null.
Missing lists energy/asymmetry fields only.

Predict and calibrate require `device_values` for every flux device, in its
recorded native unit. Missing devices are named errors, never filled from cache
or hardware. The service projects these coordinates through `analysis.flux`.
Calibrate returns `{offset_correction, frequency_mhz, clamped}`. The caller adds
the Phi0 correction to its current offset; actual MHz and clamping come from the
numerical model. No old scalar device-value or bias fields are accepted.

Invalid filenames/content return `invalid_params/invalid_predictor_file`.
Unreadable files return `precondition_failed/predictor_file_unavailable`; no entry
returns `precondition_failed/no_entry`. Source conflicts and numeric
parameter errors retain their existing predictor reasons in `method_entries`.

## Named dialogs

`view.open_dialog(name)` opens or focuses a named non-modal window and returns
`{name}` only after the window is visible. The same name reuses the current window
and restores it if minimized.
`view.dialog_screenshot(name)` returns `{name, png_b64, bytes}` for an already-visible
window. It does not open a window, restore a minimized window, move focus, or write a file.

Both commands require the holder. `rpc.catalog` derives their `name` enum from
[`DialogName`](dialogs.py), also used for the GUI registry and `view.snapshot.open_dialogs`.
The snapshot includes shown, minimized windows even though they cannot be captured.
An unknown name returns `invalid_params`. A process with no Qt view, an open
that does not display its window, or a capture of a closed, hidden or minimized
window returns `precondition_failed`. No automatic retry. See ADR-0068 and ADR-0070.

## Shutdown receipt

In the same owner dispatch that accepts the request, `app.shutdown` returns
`busy` if any handle in [the live registry](#operation-lifecycle) is active.
`tab.close` checks only handles belonging to that tab. After the busy check,
closing checks for unsaved `run/measurement_data` on the target tab or, for
shutdown, across experiment tabs. `discard_unsaved` bypasses that data check,
not `busy`. `app.shutdown` also requires a view before acceptance. Shared dispatch binds its owner-thread close continuation to the
reply's terminal send. A blocked writer does not start shutdown. A complete
success frame sent to the OS allows close; this is not a peer acknowledgement.
Send, disconnect and enqueue failure also allow the accepted shutdown to close,
and logs distinguish delivered from failed. A missing receipt does not prove
that shutdown was rejected. The wire reply and existing timeout policy stay
unchanged. Qt's deferred close turn avoids reentrancy, not socket delivery races.

## Wire contract

Wire version 145 includes [named dialog commands](#named-dialogs), named reads
from committed analysis operations, and edits to captured writeback selections.
It advances `GUI_VERSION` to 178. Wire version 146 removes `is_mock` from
[SoC replies](#soc-replies) and advances `GUI_VERSION` to 179.
Wire version 147 adds read-only [template rendering](#library-creation) and
removes the four agent RPCs that wrote persistent documents. Edit those
documents as files, then call `context.reload`; its revision contract stays
the same. [Snapshot](#context-snapshot) requests and replies use array paths.
Recipe overrides use array paths in inputs and failure reports.
Both use literal strings for keys and integers for list indices.
This advances `GUI_VERSION` to 180.
Wire version 148 removes `registered` from [`results.list` runs](#saved-results)
and uses `data.h5` metadata for identity and start time. It advances
`GUI_VERSION` to 181.
Wire version 149 adds the [draft RPCs](#草稿讀寫) and advances `GUI_VERSION` to 182.
Wire version 152 adds writeback drafts and uses Spec-path ops for [writeback edits](#captured-writeback). It advances `GUI_VERSION` to 185.
Wire version 154 exposes all live handles and their display metadata in
[`operation.active`](#operation-lifecycle). It advances `GUI_VERSION` to 187.
MCP imports `WIRE_VERSION` from
[`wire_version.py`](wire_version.py) and rejects a GUI with a different wire version.

- One connection has at most one in-flight RPC.
- Request and response roots are JSON objects.
- `value.read` reports unregistered keys as `invalid_params` with `reason="unregistered_source"` and `data.path`; other source failures keep their existing error categories.

### SoC replies

- `soc.connect(kind="remote", ip, port)` returns `{soc: {description}}` once the
  board is installed. A failed connection keeps any previously installed board.
- `soc.info(include_cfg=false)` returns `description`, `address` and `port`.
  The description lists the board's generator and readout channels. `address`
  and `port` are null when a caller installed the board directly. Pass
  `include_cfg=true` to also receive the full QICK `cfg`. With no SoC installed,
  the method returns `precondition_failed`.

## Fixed element paths

內部 `tab.describe_cfg` 與 `tab.edit_cfg` 接受 str 欄位名與 FixedList 的 int index，例如 `["tones", 1, "gain"]`。Description 的 elements 列出原始 index、captured name 與 typed path，非固定 list 時為 null。數字字串不當成 index。Unknown、inactive、越界與 bool index 由 Form 拒絕，describe 的 form_path 保留完整請求路徑。Read 不改 input，也不抓取來源。Agent 用 `draft.describe` 讀 model-list 的 `target.elements`，用 logical 路徑定址元素。Wire 的 values、errors、command target／inputs 都保留 typed paths，不把 index 轉成字串。

## Library creation

`context.ml_list_roles` 列出範本。唯讀的 `context.ml_render_role(role_id)` 以作用中
global 或 point 的固定 capture 建立內容，回 `{kind, partition, default_name, content, errors}`。
完整內容使用 library 寫檔形狀，保留根與 inline 子項的 `type` 或 `style`，Slot 保留 key。
不完整時回已有的值，errors 用存檔欄位的陣列路徑，不含 Form wrapper。例如 pulse 時長
是 `["waveform", "length"]`，mux tone 的 ADC 是 `["tones", index, "ro_ch"]`。

角色的佔位符取自同名 resolved aliases，不由條目名稱決定。缺少必要 alias、role 不存在，
或 Slot 指向不相容的 module family 時回 `invalid_params`。
Render 不需要 holder，不寫檔或建立資產目錄，也不改焦點或既有 capture。
呼叫端補齊所有錯誤欄位後才[寫檔並 reload](../../../../mcp/measure/README.md#library-template-rpc)。

## Form commands

`draft.read` 與內部 `tab.describe_cfg` 的 `diagnostics` 都涵蓋完整表單，包括未參與或未在 picker 顯示的 tone。每列包含路徑、目前 message 及原始 name／index；`draft.read` 用 logical 路徑，`tab.describe_cfg` 用 canonical 路徑。Seed_source 是初值 expression、slot、template 或作者來源說明。Seed_status 的 missing／available／literal 是 Open／Reset 的事實，Refresh 和手動補值不改寫它。Uncalibrated 只投影作者的 seed metadata，未宣告則為 null，不從缺值或數值推論。全表 diagnostics 取目前已接受的 Form 驗證結果，Form 通過才轉 cfg。它不讀 Qt 本地文字；describe 的局部 errors 保持原契約。Owner 為 `Form.diagnostics` 與 `TabFormResource.diagnostics`，remote 不另建缺值規則。

內部 `tab.run_cfg_command(tab_id, path, name)` 在 canonical model-field path 執行 Form command。
Description 的 commands 列出 name、label、target 與 inputs。Sweep 指令掛在 sweep 欄位，不掛在座標或採樣葉欄位。控制身份、busy、lifetime 與 mutation guard 沿用 `resource.run_command`。

`tab.describe_cfg`、`tab.edit_cfg`、`tab.run_cfg_command` 仍可在 GUI 內部 dispatch，不出現在 agent 的 catalog，`rpc_call` 不接受這三個方法。
`tab.reset_cfg` 與 `tab.refresh_sources` 回傳無生成包裝層的 `input`，`values` 與 `errors` 保持 logical 路徑。

## 草稿讀寫

`draft.read`、`draft.describe` 與 `draft.edit` 支援實驗 tab（`target={"kind":"tab","tab_id":"t3"}`）、上方 Workflow namespace 的 workflow target，以及寫回項目（`target={"kind":"writeback","tab_id":"t3","pane":"analysis","id":"ml-1"}`）。
寫回 pane 可為 `analysis` 或 `post_analysis`。Module 使用 Spec 路徑。參數只有根路徑 `[]`，只接收 `value`。Record 與 arb 資產只能讀。
未支援的 target kind 回 `invalid_params`。路徑由欄位名字串與 model-list 的原始整數索引組成，不解析字串內的點。普通 mapping 與純量清單視為整個欄位，不能請求其內部鍵或位置。

- `draft.read` 省略 `path` 或傳 `[]` 讀根。回覆指定子樹的 `input`、普通葉值 `values` 與 `errors`。Tab 回與 Run admission 相同的錯誤及整表 `diagnostics`。Workflow 回 Form 錯誤，寫回 module 回 Spec 驗證錯誤。
- `draft.describe` 必須傳 `path`。回覆 `target` 與 `children` 的單層描述，以及同次讀取的 `input_present`、`input`、`value`、`value_status`、局部 `errors`、`selector`、`source`、`readonly`。`readonly` 涵蓋引用祖先與欄位宣告的限制。
- `draft.edit` 必須傳 `ops`。每筆只接受 `value`、`select`、`command` 其中一個，與 `path` 一起送。生成的 module selector 用 `select` 或 `command`，含 selector 的容器也不能整筆替換。不含 selector 的一般 union 與普通欄位照常寫值。操作依序解析。單筆拒絕回 `ops[i]` 與請求路徑，不安裝整批。一般無效值仍會安裝。回覆 `{changed, errors}`，錯誤與根讀取相同。只有實驗 tab 的草稿有變更才切到 Run pane。寫回草稿有變更時，該項目標為未套用。

讀取允許 observer 與 busy，不切焦點、不重抓來源。編輯仍須通過 holder、busy、資源存活與通知重入檢查。
路徑錯誤回 `invalid_params`，reason 為 `form_path`，`data.form_path` 保留請求路徑。

`input` 將引用投影成 library key，將 inline 投影成含自身標籤的 Spec 內容，不保留生成的 wrapper。
`values` 不列生成的 wrapper 標籤，但可在引用欄位的路徑列出 library key。
描述 model-list 的現有元素時，`input_present` 為 true，`input` 是該元素的原始草稿。
所有列的路徑都從根開始。用子樹回覆索引 `input` 時，先去掉回覆的 `path` 前綴。
`diagnostics` 始終索引整表的根輸入。普通 mapping 或純量清單內部的錯誤路徑只標出驗證位置；請求時用該欄位的路徑。缺值或引用後代的路徑可能無法走到底。

## Recipe 欄位

RecipeTab 的作者 API 不變。`read` 使用 `draft.describe` 的同次欄位觀察。Run 的 `conditions` 保存同一回覆的根觀察，`input` 不含生成包裝層。
`set`、`select`、`command` 與每筆 override 都各送一次 `draft.edit`；失敗不回滾先前的操作。
`check_ready` 用 `draft.read` 讀根，將所有 Form 與 lowered cfg 錯誤轉為 needs_parameters。

## Startup scripts

The launch composition selects one trusted `startup(ctx)` Python file. With no
startup option, measure runs the framework's `default_startup.py`; `--script` replaces that default.
`--clean` runs neither and conflicts with `--script`. Custom code must import and
call the default itself if needed. MCP `connect(script=...)` forwards the choice
only when launching a new GUI. Explicit script options are refused on attach,
and attaching never reruns startup. See [ADR-0064](../../../../../../docs/adr/0064-process-startup.md).

Startup scripts own environment construction. The
[FTF startup example](../../../../../../zcu_lab/simulation_envs/FTF/README.md)
builds and installs resources through the same public facets as other scripts.
RPC readiness does not mean background startup has completed; Run remains locked
until its terminal delivery. Unhandled startup failures retain completed work
and report the script path and line.

Device terminal facts and failed handles remain visible for script-origin
operations. Measure omits only their item error dialog so the default script can
log each failure and publish one status summary. Manual GUI device errors still
show dialogs. Normal window close and RPC `app.shutdown` both drain work, run
script on-close callbacks once in reverse order, then close managed drivers.

## Source refresh

`tab.refresh_sources(aliases=...)` recaptures sources while preserving all authored
input and explicit selections, including expressions and prior direct values.
`tab.reset_cfg(aliases=...)` recaptures and computes fresh defaults. Both return
unwrapped Form input, logical values and errors, and neither changes global aliases. Source events
do not refresh existing tabs. Recipe aliases continue through Reset, not Run.
The Form owner defines these rules; RPC forwards them without a second evaluator
or implicit refresh. See [ADR-0065](../../../../../../docs/adr/0065-cfg-editing.md).

## Point availability

`point.list` refreshes each point independently. Each row contains `label`,
`description`, `available` and `error`. Description reads only `general.description`.
Availability requires a readable parameter document that parses into the owner's
document structure, with its header and current schema version. It does not read
library or aliases or validate full component models. A malformed leaf or component
remains available; its owner reports the error when that value is used or written.
Unreadable or unparseable documents produce an unavailable row with the document
path and diagnostic in `error`; other rows have `available=true` and `error=null`.
UI disabled rows, clone-source exclusion, tooltips and remote error presentation
remain unchanged. Availability is not an extra precondition for use_point, Load,
Save or other reads. Directory discovery errors still fail the request.

## Installed-file reload

For active file discovery, holder checks, `context.reload`, installed revisions
and reload failures, follow [Point file read/write](../../../../mcp/measure/README.md#point-檔案讀寫).
Invalid paths or contents return `invalid_params` with the path and reason.
A stale installed base returns `precondition_failed` with `reason=revision_mismatch`.
A non-holder receives the existing `not_holder` rejection before domain effects.

For `context.reload`, the caller must supply `expected_revision` with the
installed base revision, not the hash of the edited file. Use null if the
installed library or aliases file was absent. Reload reads the candidate and
does not write it back.

Recipe and startup code still use the context owner facets. Startup opens an
entry before passing an ordered mapping to `ctx.context.apply_aliases(aliases)`.
The command validates and atomically saves the table before installing it and
its revision. It targets global aliases by default; for a point write, pass the
focused point label. Without an entry it raises `no_context` and stages no
aliases. No extra save or reload is needed.

## Authority and dispatch

After `wire.version` and optional `auth`, send `control.connect` with
`{label: "agent", mode: "owner"}` (both values default as shown). Before this
command a socket is an observer: explicit readonly methods and `rpc.catalog`
are available, business writes return `not_holder`, and acquire/release return
`readonly_connection`. Initialization fixes label and mode for that socket.
An identical repeat is inert; a different label or mode returns `invalid_params`.
Reconnect to change identity. Label is a trusted LAN identity, not a credential.

A new application starts with unlocked `gui` authority. `control.connect/status/acquire/release` return `{holder, locked, online, me}`: `holder` is `gui` or `rpc:<label>`, `locked` blocks Remote acquisition, `online` is `true` for Local or when any initialized connection has the holder's label, including readonly connections, and `me` requires this owner socket to match the holder.
`control.status` can read that state before `control.connect`. Control refusals leave the holder unchanged and include `holder`, `locked` and `online` in the error data. Automatic acquisition on `control.connect` and explicit `control.acquire` both return `local_busy` (「Local 使用中」) if they would take unlocked Local while a modal is open. Explicit acquire while locked returns `control_locked`, and an online holder of another label returns `control_held`. Same-label owner acquire is idempotent. Readonly sockets cannot acquire or release. Release by a different owner returns `not_holder`; holder release returns to unlocked Local.

Unmarked methods require holder at owner-loop execution, before domain effects and existing domain guards. `tab.interact` remains unmarked, including reads.
A `not_holder` error includes `{holder, locked, online}`. `operation.await` is
readonly; a new holder can cancel accepted work.
Cfg commands use current inputs without refs. See ADR-0070 for authority and GUI gates.

Normal handlers use `OwnerScheduler.post()` and `Event.wait(timeout)` to give the RPC a bounded deadline; an unbounded `call()` cannot substitute for this pair.
The Qt composition root supplies `QtOwnerScheduler`; headless tests use
`ManualOwnerScheduler`. Handler exceptions become typed error envelopes.

`MethodSpec.off_main_thread` defaults to `False`. `RemoteControlServiceBase` rejects `True` on non-readonly methods. Reserve it for bounded waits. The only Measure method using it is `operation.await`. Off-main handlers wait on thread-safe channels on the IO worker, without reading or mutating owner-thread state, version tables, controller objects or Qt widgets.

## Completion and provenance

Reads return current owner projections. Holder admission checks current
control identity at dispatch. Domain guards, result provenance, busy checks and lifetime still
apply. RPCs are forwarded once, without hidden refresh, retry or rollback.
Timeout or response failure may follow an accepted mutation.

Diagnostics are separate from EventBus. The controller pushes diagnostics to the
remote adapter sink, which broadcasts diagnostic payloads to clients regardless
of subscription. Measure MCP does not subscribe, queue or piggyback events.
Agent-visible async completion comes from operation request/reply, not pushes.

Run 完成不自動保存 raw。需顯式呼叫 Save，例如 RPC `tab.save_data`；recipe worker 的保存也是顯式呼叫。
`tab.snapshot`、`tab.analyze` 的 start reply 與 source-bound analysis result 的 `operation_state`
提供 `raw_data: {run_id, saved}`。這個 run_id 是固定 Run／Load metadata 的身分，保存前就存在。
Saved 只反映 measurement_data 在 owner tracker 是否全部保存，不查檔案是否仍存在。
保存 analysis 不會把 raw 的 saved 改成 true。原本頂層 run_id 仍只在至少一個持久輸出成功後出現。

The [Source Run](#analysis-presentation) identifies the Run/Load, not a particular
Analyze on that source. To verify a Primary result, compare its native
`operation_id` with `analysis_state.source_operation_id` in `tab.snapshot`.
Read `tab.get_analyze_result` with that `operation_id`. The reply's `params` comes
from `result_params`, the options captured at publication, not the current
editable values.

Post start receipts include `result_read_timeout_seconds` and a source-bound
`recovery` RPC envelope. The owner budgets 5 seconds plus 5 per measured tone,
capped at 60 seconds. The Post result handler ceiling is 60 seconds.
After a result-read timeout, read `tab.snapshot` and compare
`post_analysis_state.source_operation_id` with the recovery operation ID.
Use the supplied `operation_id` with `tab.get_post_analyze_result`; a replaced
pane returns `result_superseded`, including replacement after the snapshot.
These reads never rerun analysis. Both analysis pane snapshots expose their
native `source_operation_id`; MCP operation handles are separate identities.

`tab.save_data` and `tab.save_artifacts` complete synchronously on the GUI owner
thread. They return the current complete Save report with the original Run ID,
even when every output fails, and every output path/status/error. Output statuses
and errors determine save success, not the presence of `run_id`. Readonly tab
snapshots retain confirmed identity: null until a persistent output succeeds.
They do not return a Save handle or require
`operation.await` followed by `tab.snapshot`. Optional Run/Analyze source IDs
still bind the result being saved; they are not Save IDs.

Use `{section:"analysis", name:"results"}` for Primary or
`{section:"post_analysis", name:"results"}` for Post. In that artifact,
`members["figure:<name>"]` lists the native Database PNG first, then its
point or global copy. The order includes failed attempts. Read the status and
path of the first output to retrieve the native PNG for the selected source.
Figure names come from the bound analysis reply's `presentation.figure_names`.
`tab.get_figure` with `name`, `operation_id`, and the corresponding
`subtab_id` renders that named figure from the committed analysis on the GUI owner thread.
The reply contains `png_b64` and the decoded size in `bytes`. The read leaves
the view selection and formal Save untouched. A supplied name that does not exist returns
`precondition_failed`. A replaced result returns `precondition_failed` with
reason `result_superseded`. Passing `out_path` with `name` returns
`invalid_params`. Unnamed view reads still accept `out_path`.

## Contract references

- [Shared GUI](../../../README.md)：frame/queue limits and response-delivery failures。
- [`method_entries/`](method_entries/)：per-method parameters, replies, timeouts and agent policy。
- [`handlers/`](handlers/)：wire payload and error projection。
- [`wire_version.py`](wire_version.py)：wire handshake and version bump rules。
- [ADR-0070](../../../../../../docs/adr/0070-control-identity.md)：control identity and GUI gates。
- [ADR-0068](../../../../../../docs/adr/0068-remote-transport.md)：transport、expected errors、events 與 GUI／MCP 分工。
- [ADR-0075](../../../../../../docs/adr/0075-agent-interface-layers.md#recipe-寫回審查圖) covers named review images and recipe persistence.
- [ADR-0065](../../../../../../docs/adr/0065-cfg-editing.md)／[ADR-0008](../../../../../../docs/adr/0008-cfg-editor-session.md)：Form 與 writeback。
- [ADR-0066](../../../../../../docs/adr/0066-operation-lifecycle.md)／[ADR-0063](../../../../../../docs/adr/0063-persistence-ownership.md)：operation、shutdown、provenance 與 persistence。
- [Measure framework](../README.md)／[MCP bridge](../../../../mcp/measure/README.md)：application owners 與 agent-facing policy。
