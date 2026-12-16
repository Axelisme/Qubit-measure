# Shared GUI widgets

**讀者：** framework-dev。跨 app 共用的 Qt 呈現元件與宿主邊界。

`gui.widgets` owns app-independent Qt presentation helpers. Hosts keep domain
state and commands. The shared Form editor has its own [README](form/README.md).

`file_dialog.nearest_existing` chooses the deepest existing ancestor for a
file-dialog starting directory. It has no project identity or app dependency.

`input_feedback.RejectionLineEdit` 為被拒的輸入加紅框，並將原因顯示在 tooltip。元件不改文字、不驗證或提交數值；宿主決定何時保留輸入、清除提示或回填已提交值。

`flux_pick_fields.FluxPickFields` 供 Fluxdep 與 Measure 同步半整數、整數線的數值格。元件區分拖線預覽、已提交位置和未送出的欄位文字。按 Enter 時只交出改過的數值；[共用 plugin](../interactive/README.md)負責驗證與改線。

## Spectrum Load

`load_dialog.LoadDataDialog` 提供 Source 區、資訊列、預覽和 Spectrum 區。子類加入欄位及送出條件；共用的 **Device** 欄由 [NativeSpectrumDialog](../app/analysis_project/README.md#nativespectrumdialog) 提供；換檔時由該對話框更新裝置選項和預選，不保留上一檔手打的名稱。**File…** 選單檔，**Folder…** 或檔案欄貼上的資料夾路徑開啟逐檔預覽。資料夾只列 `.h5` 與 `.hdf5`，逐層按名稱排序後深度優先走訪，不進入符號連結目錄。計數包括跳過的檔案。

**Skip other experiments** 預設開啟。對話框用 Experiment 的 `read_run_metadata` 比對呼叫端提供的實驗名稱，不讀取略過檔案的陣列。只有停下來預覽時才讀譜。搜尋不到符合的下一檔或上一檔時，保留位置並顯示提示。

App 在關窗後保存 `LoadLocation`。再開啟時回到原資料夾位置，但不預覽。`LoadLocation` 也決定檔案與資料夾選擇器的起始目錄。首次使用程序的工作目錄。

## Module metadata block

`module_metadata.ModuleMetadataBlock` shows one module's metadata under a
module-entry form and edits it in a Key/Value popup. Inspect and the writeback
Edit dialog host it. The host passes the validated metadata to `show_entry` and
supplies the commit callback; the block never writes the library itself. The
host calls `close()` at teardown. ADR-0065 governs the entry-editor boundary;
ADR-0063 defines module metadata.

**Rule.** The block lists one `key = value` line per key, with values in YAML
flow style and `desc` first. Read-only hosts keep the summary readable and
disable `Edit…`. `Edit…` opens a two-column table: Add and Remove change rows,
and each Value cell is parsed as YAML flow. OK validates the whole mapping and
hands it to the host's commit callback once; an invalid row keeps the popup open
with that row's error. Cancel, Escape or closing the popup changes nothing.

**Example.** In Inspect, OK replaces the library entry once. In a writeback Edit
dialog, OK changes only the proposal draft; Apply writes the library.

**Boundary.** Waveform entries have no metadata block. The Measure form does not
show metadata; see ADR-0065.

**Basis.** 2026-12-05, the user chose a button with a popup over an in-form
table: 「那就按钮加弹窗吧。记得正式实作前给我看一下 prototype。」 After comparing
three prototypes, the user combined the table popup with the always-visible
summary: 「我会选择 A 的弹窗加上 B 的区块。」 See the
[module metadata discussion](../../../../docs/discussions/2026-12-05-module-metadata.md).

## Colours

`error_colour`, `success_colour`, `warning_colour` and `accent_colour` choose
readable text foregrounds from the owner's current Window palette lightness.
`secondary_colour` mixes palette Text toward Window for muted descriptions and
paths. Callers use the widget that owns the visible background, rather than a
child label with a transparent stylesheet background.

`set_foreground(widget, colour)` applies a colour through the palette to
WindowText, Text and the widget's foreground role. Labels and text edits use the
same mechanism for every status branch; stylesheets retain only non-colour
formatting. Table and list items use `setForeground` with the colour functions.
Owners refresh these colours when displaying new state. Writeback also refreshes
its foregrounds when its palette changes, and its ledger background follows
Base. Window and Base use the same light or dark theme. Fixed-background chips keep their paired background and foreground.
