# Measure Qt views

**讀者：** framework-dev。量測 Qt views、對話框與呈現生命週期。

Programmatic close uses the same drain, persistence and remote teardown as local
close. The remote adapter waits for terminal reply send before calling
`request_shutdown()`. Its deferred Qt close turn prevents reentrancy and does
not confirm socket delivery.

Views project controller snapshots and submit commands through control facets.
They do not own result data or Save policy. `MainDialogRegistry` retains truly
non-modal named windows. Toolbar actions and [named-window RPC](../remote/README.md#named-dialogs)
use this registry. `MainWindow` synchronizes Entry, SoC, Devices, Inspect, ARB
and Predictor editing on control transfer, including windows already open.
Remote can open Predictor to view its plots and table. The host disables trial
edits, model Save as, and the plot toolbar's Customize, Subplots and Save without
switching live mode. Pan, Zoom and plot tabs remain available. Closing a
read-only Predictor hides it without writing its cache. Returning control to
Local preserves the draft and restores the normal edit and save gates. Open
plot editors and save choosers use the existing modal takeover guard. Image
export failure uses the shared non-modal notification presenter.
The FAST-DRAG designer only locks
entry writes, not its local draft. Run separately locks Entry and SoC submissions.
See [錯誤通知](#錯誤通知) for diagnostic presentation and the [Measure README](../README.md)
for pane ownership and operation lifecycles.

`MainWindow` uses the More ▾ tab switch to show experiment tabs or workflow tabs in the
same stacked area. New Tab lists registrations for the displayed kind.
`WorkflowTabs` subscribes to the shared workflow facet, so remote opens mount
panes without going through a GUI selection command. Same-name tabs keep
monotonic display numbers. The status badge returns to the active workflow.
An experiment Run or workflow lease locks competing panes and Entry/SoC submissions.

`WorkflowPane` renders the facet's Plan and Tunables drafts with `FormEditor`.
It forwards Refresh, Start, Stop, Apply and Discard to the facet.
Discard restores accepted tunables and clears renderer-local invalid text. It is
available only for changed drafts while editing is allowed.
A new Ask selects its question page and shows waiting. Stopping makes tunables read-only
and disables Apply and Discard.
The active_path label shows the root-to-first-fork chain. The live_paths label
shows each live leaf full path on its own line, but hides when its only leaf
matches active_path. Neither label picks a latest child.
Busy Stop remains enabled under Remote control and reclaims locked Local before
calling the same facet. Answer and tunables retain the holder gate.
The services own source capture, lowering, accepted tunables and run lifetime.
Ask displays the authored question and driver-owned answer schema, with a JSON
answer field. A new question selects Ask; the status badge returns there from
other tabs. Answer submits to the retained worker. The pane preserves the last
exchange from the owner's `last_exchange`, including answers submitted through
facet/RPC/MCP. Only accepted answers display 「已回答」; pending submissions display
「回答已提交」. Cancelled questions display 「提問已取消」 and disable old answers.
`WorkflowFigures` owns only named canvas presentation through `QtPlotHost`.
It tiles workflow and current-operation figures together, up to four per page.
Larger sets show Previous page / Next page controls and an `i / N` label.
The hidden name model follows the current canvas: changing pages selects the
first figure on that page, and clicking a tile selects that figure. It uses the
headless owner's `WorkflowPlots.figures()` projection, with operation/<name>
entries. Releasing an old operation removes its entire group before the next
attempt presents figures. A refused close keeps the pane.
After accepted close, the view detaches its subscriptions and editors and stops
its redraw timers before deleting children. Closing the last pane does not drain
or disconnect the session.

`ExpTabWidget` owns the left forms and ledgers, commands, subscriptions,
progress and splitter width. Its concrete owned child `ExperimentFigureArea`
owns the right-side canvases, figure paging, named figure models and caches, interactive
presentation and Data gallery. It keeps selection, signal blocking and canvas
cleanup together. Data activation refreshes previews before switching pages,
then reflows the visible gallery. The tab's overridable public figure reader
remains the preview source; each failed pane read leaves only that preview empty.
Figure/container methods on the tab delegate to this owner. Results and Save
policy stay with their existing owners. The Analysis panel shows the adapter
summary lines shared with MCP. Replacing the source clears the previous summary.
The existing notice for a missing analysis source remains separate.

Run, Analysis, Post-Analysis and Workflow share a two-column tiled layout with
up to four figures per page. Larger sets show Previous page and Next page controls
with an i / N label instead of a named selector. `named_figure_presentation` keeps
the hidden name model and current tile in sync for experiment and workflow panes.
Changing pages selects its first figure; clicking a canvas tile selects that
figure for screenshots and current-figure reads. Re-presenting the same collection
retains the page and current figure. The shared figure tile lays out the native
Figure at 12×9 in. A resize fits the whole figure to the tile and centers it,
leaving blank space rather than reflowing the figure. Matplotlib receives pointer
coordinates in the original renderer pixel space. Data groups raster previews by source stage
and applies the same paging rule within each group. Gallery layout depends only
on viewport width, including named groups. Narrow viewports stack stage cards
in one column. Wide viewports place two cards side by side; with three cards,
Run spans the left column and Analysis/Post-Analysis stack on the right.
A single card fills the width in either mode. Named members fit in their tiles,
while stage cards retain their minimum width. Long names wrap so their endings
are visible before opening a figure. Each thumbnail fits without cropping or
changing its aspect ratio. It sits at the top of its image area, with spare
height below it.
Use `View figure` on a card, or Tab to the button and press Space, to read that
stage and member without leaving Data. Long headings wrap without widening the
reading pane. The reader renders the same 12×9 in layout as the figure tiles.
The pane scales and centers the whole raster without cropping. `Back to previews`
or Escape returns to the selected card and restores its focus and page.

Selecting Guide shows the adapter's declared schematic on the right through
`SchematicView`. The view reads the file once when the tab opens. An image
larger than the area shrinks with its aspect ratio preserved; a smaller image
keeps its own size. Without a declaration the area shows `(no schematic)`.
An unreadable declared file logs a warning and shows the path as selectable
text; the tab still opens.

`ExperimentFigureArea` resolves the request against the current native Figure on
its Qt thread. The gallery holds only the raster. It discards that raster on a
figure refresh, when Data is hidden, or when the tab closes. A Run that fails
without a result or during final drawing clears its preview and reading without
changing the selected pane. Use the Run's error message, not the preview, to
check whether [this Run retained data for Analyze or Save](../../../../../../docs/adr/0066-operation-lifecycle.md#取消與互動).
If draw reenters the owner, only the current reading request can update the view.
A draw failure shows an inline error for that figure and does not disable Save.
The reader does not load a saved image, write an artifact, or attach a canvas.
Run Save writes data only. Analysis Save encodes 1800×1350 PNGs at 150 dpi.
Use [R7](../../../../../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面) to check
layout in the fixed-geometry PNG. In the GUI, verify the full figure fits,
preserves its aspect ratio, and is not cropped.

The app-local plot host passes the
operation's original named collection through the render-host port after canvas
attachment. It does not rename figures, copy their
collection or change FigureContainer membership. Clearing a pane retires its
presentation borrow, not the caller's saved figures. The existing foldable ledger and matching
form/action builders live in `experiment_ledger.py`.

[ADR-0092](../../../../../../docs/adr/0092-experiment-figure-presentation.md#experiment-figure-area)
describes how `ExpTabWidget` and `ExperimentFigureArea` divide presentation
responsibilities. `ExperimentFigureArea` is not a second application controller.

FormEditor displays accepted draft errors from `TabFormResource.result()`.
Unaccepted invalid text overrides an error for the same Form field. Unmapped native
reasons stay in the summary even if their paths have the same name. A reason appears
at its visible field or in the form summary, not both. The summary shows the
first error without a visible match, including folded and unpicked fields,
whole-form errors and native paths not mapped to the Form. Run counts current
editor errors and points back to the form, following ADR-0079.

A refused edit that restores the accepted setting reports the reason and
unchanged configuration in the bottom status bar. It does not require
confirmation or add a Run blocker. Refreshes and tab switches do not replace
unrelated status text.

Run, Analyze, Post-Analyze and writeback project the domain decision from
`Controller.admit`; non-field denials retain their shared message. Unaccepted
invalid text and hardware exclusion can still disable Run in the UI. Authority
remains a separate UI gate. Submission still validates and captures the current
cfg. Load behavior is unchanged.

`AnalyzeFormWidget` keeps invalid optional scalar text visible. Only blank text
means None. Dataclass constructor constraints, including pydantic field limits,
show their validation error below the fields and do not publish params.
A committed parse failure shows a field-labelled error and publishes
`validity_changed(False)` without publishing params. Valid edits publish a typed
params instance and `validity_changed(True)`. For a populated form, the tab
combines current validity with readiness and authority to gate Analyze and
Post-Analyze. Invalid edits keep `has_params()` true. An unpopulated form keeps
the existing readiness gate without claiming parameter validity. Hydration emits
neither signal. `read_params()` raises ValueError on unparseable input;
callers must not substitute the last valid params.

`RunLoadDialog` projects the opened entry\'s `runs/*/data.h5` metadata rows from
`SaveControlPort.list_saved_runs`. It displays historical start/finish times and
completion, not ledger event times. Unreadable metadata stays visible as a file
row with its error and a selectable path. Selection does not promise Load success;
the existing Load owner reports file/format errors after selection.

Predictor… uses Ctrl+P and Results browser… uses Ctrl+R in the measure window.
Both shortcuts keep working when their buttons move into More ▾. Button tooltips
and folded menu entries show the shortcuts.
Results browser… on the toolbar opens an independent top-level Results browser.
When space is short, the button moves into More ▾. The browser shows before
the index scan completes. Its status bar shows entries scanned and runs found,
then total runs and issues. Search, filters, pins and Load use the runs already
delivered. New entries join the current search and filter without changing the
opened entry, point or Load feedback. Closing the browser hides it; reopening
shows its retained index without restarting the scan. On successful measure
shutdown, the controller cancels and drains the scan before the window detaches
the browser's subscription. After a drain timeout, the user can explicitly
force teardown without a completed drain (ADR-0066).
Unenumerable Database items appear beside the filters as Cannot index, with
the entry, rejected path and reason in the tooltip. Issues do not hide healthy runs.
The Identity section displays saved metadata for the selected run. Without
readable metadata, identity fields and time stay unknown, but saved figures
and analysis remain available.
The navigation tree starts with entries, then experiment → point → run or
point → experiment → run. Both orders share focus history and keep entries
isolated even when experiment, point and run names match. Group galleries show
one representative PNG per run. Selecting a run shows all its saved PNGs in a
vertically scrolling gallery, separate from the measure figure pager.
Runs without PNGs remain selectable in the tree.
Both grouping orders and the experiment filter use the saved experiment string.
Browsing never queries the catalog. Only Load into analysis tab resolves an
adapter through the catalog owner and passes the exact index-checked native path
to existing Load admission. Success selects the new history tab and raises the
measure window. Failure stays in the right-side feedback. If `Database` no longer
resolves to the indexed source, Open does not call Load and tells the user to
restart Measure GUI (ADR-0067). Deleted experiments and old cfg versions remain
browsable.
A left click on a group image opens its run directly and selects that figure.
Within a run, left clicks select the current figure and open a browser-owned
lightbox. Comparison PNG cells open the same overlay with that cell's run and
exact PNG, independently of Gallery focus. Before opening, the Comparison cell
rechecks the indexed PNG and reports a failure without refreshing the existing
grid. The translucent backdrop covers the browser content and blocks clicks on
the underlying gallery. The native raster
fits the available area with its aspect ratio preserved as the browser resizes.
The caption shows the short run id and filename. Clicking outside the image,
including its caption, or pressing Esc dismisses it. Clicking the image keeps it
open. Closing the browser dismisses the overlay before reopening.
Gallery cards and decoded rasters stay local to one gallery, with at most one retained
card per indexed PNG. The index checks source and containment before the gallery
inspects file identity, size and timestamps. Back/Forward and grouping reuse
unchanged cards and rasters. Failed checks show the filename and error instead
of an interactive image.
Gallery context menus copy a member path or image and pin its run in
ResultsComparison. Tree run context menus pin the clicked run or Load into
analysis tab through the same Load owner as the right-side button. Group nodes
have neither command. The right-side action row contains only Load into analysis
tab; the action loads saved data without measurement or automatic analysis.
`ResultsComparison` shows identity columns and an ordered union of saved summary
JSON leaf paths above a filename-aligned image grid, separated by a vertical
splitter. Object-list cells use indexed lines; other lists use JSON text. Table
columns support dragging and horizontal scrolling. All pins are run columns; PNG filenames
are rows. Missing members show an em dash. Headers unpin or open a run. Pin count
updates the Comparison tab caption. Context-menu pinning reveals that PNG row;
there is no per-pin selected-image state.
`ResultsDetailsTree` presents metadata/cfg and analysis as collapsible Key/Value
trees. It bounds preview depth and value length, while Copy JSON retains the full
selected section. Headers remain mouse-resizable. Filter by date (UTC) enables
the greyed-out date edits; either their text area or arrow opens the calendar.
新 tab 的 Load 使用既有 application owner。缺少 analysis source 的原因同時顯示在瀏覽器結果與載入後的 tab。
A history tab whose form factory failed shows its original reason in the form
area. Run shows that reason unless an earlier domain prerequisite fails, such
as missing active context. The Run page's Defaults button can replace that notice with a real editor;
a failed retry leaves the notice and shows the current preparation error.

`ArtifactSaveCenter` shows each output on two lines: the filename, status and
actions above, and the secondary-colour path below. Failure messages appear
below the path and use the shared `gui.widgets.error_colour` rule.

## 關閉量測視窗

本機關窗用 live handle 的總數與未保存的量測資料決定是否顯示關窗風險提示，不按操作種類篩選。Remote 持有控制權時另有[本機確認](../../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)。
`MainWindow._perform_close` 呼叫 `Controller.finish_close()`，逾時後由 `_on_drain_decision` 排下一輪 drain 或 teardown；何時允許關窗見 [ADR-0066〈Shutdown 與 device 資源〉](../../../../../../docs/adr/0066-operation-lifecycle.md#shutdown-與-device-資源)。
[Auto-align 的 worker 啟動](../../../interactive/flux_pick.py)走背景執行策略，沒有獨立 operation handle；同步 Save 不啟動 worker。

## Experiment tab tooltip

Hover over the top-level experiment tab to see the current Run or the loaded
filename. When the source records them, the tooltip shows the original Entry,
Point and full Run ID. It does not use the live Entry or Point. It shows Global
only for a recorded global selection. The source changes when Run or Load
publishes new data and disappears when that data is cleared. The tab label
and `Run in progress` hint still reflect Run activity. No Analyze is needed.
See [ADR-0092〈呈現規範〉](../../../../../../docs/adr/0092-experiment-figure-presentation.md#呈現規範).

## FAST-DRAG designer

More ▾ 的 FAST-DRAG designer… 開啟具名視窗 `fast_drag_designer`。使用者提交載頻後，
「新增」以該載頻建立避開頻率列。β 的預設值是 0。「設計」呼叫
`analysis.fast_drag.design`，填回 I 權重與 β，不用欄位原有的係數求解。
如果結果帶警示，狀態列在「設計完成」後顯示警示。看到警示時，先確認避開清單已列出強一光子線。
設計結果是校準起點，上機後仍要用實驗校 β。
手改欄位在提交後重畫；N 的箭頭立即重畫。三張圖共用 `analysis.fast_drag.render`，
視窗不自行求解或計算頻譜。

關閉只隱藏視窗。每次提交與關閉以 `SingleFileCaretaker` 更新本機
`fast_drag_designer.json`，重新啟動 Measure 時從快取恢復，不讀寫 component。

主視窗推送 entry 路徑與 writability，視窗不訂閱控制權（ADR-0070）。
「註冊波形」用 resources 的 `fast_drag_formula_recipe` 產生 [FAST-DRAG recipe](../../../../resources/waveform_assets.md#fast-drag-公式資產)，經 `ArbWaveformPort.set_formula(overwrite=False)` 寫入。
「存設計檔…」與「載入設計檔…」使用 `resources.fast_drag_design_file` codec。
存檔與註冊都不覆寫。開啟唯讀 entry 時可載入設計，載入只替換畫面草稿。
三個動作都不讀寫 pulse。操作流程見 [FAST-DRAG 設計指南](../../../../../../docs/fast-drag-guide.md)。

## 錯誤通知

Measure 的無需回答錯誤通知依[控制身份](../../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)呈現。Remote holder 在線時，主視窗顯示約八秒後自動消失的摘要，內容為標題與首行，完整內容寫入 error log。
Details… 開啟完整的非模態報告，報告不受摘要計時器影響，保持到手動關閉。後續錯誤取代摘要並重新計時。
Local 操作或 Remote holder 離線時，非模態報告保持到手動關閉。Info diagnostics 仍顯示於狀態列。
主視窗在刪除子元件前停止摘要的 lifetime scope 與計時器。

2026-11-02，使用者問「1應該要根據是否處於online操作而決定是否自動關閉彈窗？」，並以「確認」採用上述分工。原始討論未入庫，裁決見 Git `a8c7eb66a5`。
