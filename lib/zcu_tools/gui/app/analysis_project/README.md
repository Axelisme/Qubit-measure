# Analysis project

**讀者：** framework-dev、agent。從既有 Result entry 找到可分析的 fluxonium 元件，組裝選填的寫回目標，並查找兩個分析 GUI 共用的讀譜選擇。

## Quick start

從已開啟的 `ResultEntry` 取得[合法元件](#fluxonium-元件與分析目標)。腳本直接從 `zcu_tools.gui.app.analysis_project.core` 匯入 [`fluxonium_components`](#fluxonium_components)：

```python
from zcu_tools.gui.app.analysis_project.core import fluxonium_components
from zcu_tools.resources.entry import ResultEntry, snapshot


def analysis_candidates(entry: ResultEntry) -> tuple[str, ...]:
    return fluxonium_components(snapshot(entry.parameters()))
```

Fluxdep 從 [J4 指定 predictor 路徑](../fluxdep/README.md#entry-and-export)，並可填 Entry 和 Qubit 來寫回。Dispersive 用 [Entry](../dispersive/README.md#quick-start) 或 [CLI](#cli-options) 選擇目標。

## Learn

### Fluxonium 元件與分析目標

腳本拿到 global 參數文件後，只需知道哪些元件可分析。[`gui.app.analysis_project.core.fluxonium_components`](#fluxonium_components) 是框架唯一判斷 fluxonium kind 的地方，不讀 alias，也不持有 GUI 狀態。

Fluxdep 的 `EntryQubitFields` 從 `export_fields.py` 把 Entry 和 Qubit 欄位放在 Export 表單，不依賴任一分析 app。它用 `open_analysis_entry(Path(...))` 唯讀開啟指定目錄，再列出 fluxonium。有效的 `qubit` alias 只做預選，其他情形由使用者選擇。兩欄皆空不寫回，只填一欄則停用 Export。`ExportTarget(entry, component)` 在選取時驗證元件名稱和 kind，匯出以新讀取的 global 再驗證一次。

Dispersive 先以 [`AnalysisEntry`](#analysisentry) 開啟既有 entry，再用 [`AnalysisTarget`](#analysistarget) 保存明確選定的元件。`project_root/result` 是 Result root，`project_root/Database` 是 Database root。[`EntryDialog`](#entrydialog) 與 [CLI](#cli-options) 都遵守這個慣例。Dispersive behavior 先呼叫注入的 lab registrar，再視 [`AnalysisSelection`](#analysisselection) 開啟目標。Framework 不 import lab。

`resources.entry.ResultEntry` 擁有 global 參數的 `parameters()`、predictor／dispersive 目錄及 analysis ledger。分析不呼叫 Database Save。App 不建立新 entry，不從 chip／qubit 推導舊兩級 project 路徑，不掃描 result scope，也沒有 `params.json` CLI 或 Notebook `params.json` fallback。

### 選擇原始光譜

用 [Source 區](../../widgets/README.md#spectrum-load) 的 **File…** 選單檔，或用 **Folder…** 及 ◀ ▶ 預覽資料夾。Native 的資訊列顯示實驗名、point 和開始時間；Labber 顯示軸名與單位。Labber 的 **Axis** 選定檔案中哪一軸是頻率。預覽、對齊參考線和載入都使用同一組軸角色。兩個 app 分開記住關窗時的位置，只保存在記憶體。重新開啟時不讀取上次停留的譜，按 ▶ 繼續。

選了檔案不等於選了可供分析的二維譜。[`datafile.read_spectrum_source`](../../../datafile/README.md) 依檔頭回傳 `Container` 或 `LabberData`。宣告為 native 的檔案若讀取失敗，不改用 Labber。Native 的陣列與 metadata 來自同一個 `Container`。[`analysis.fluxdep.native`](../../../analysis/fluxdep/README.md) 負責把資料投影成 device-major 光譜，不推測 cfg 或容器布局。

[`NativeSpectrumSelection`](#nativespectrumselection) 明示 native 變數與儀器軸。[`NativeSpectrumDialog`](#nativespectrumdialog) 預覽兩種格式，不讀 component 或 predictor。Caller 用 [`DeviceChoices`](#devicechoices) 提供可打字的 **Device** 下拉框初值和選項。Fluxdep [用已載入的譜](../fluxdep/README.md#領域邊界不碰-experimentv2) 提供建議名稱，另加 Type、**Alignment source:** 和對齊參考線。Dispersive [只接受 predictor 的儀器名](../dispersive/README.md#以-predictor-投影-one-tone)。

Fluxdep 與 dispersive 使用共用的 `gui.app.analysis_project.spectrum_display_name(name)`。POSIX 或 Windows 來源路徑只顯示「上層目錄/檔名」。Fluxdep v3 從檔案還原來源身分；沒有路徑分隔符的名稱直接顯示。此函式不讀檔，也不改變呼叫者保存的身分。

### 中性模組的依賴

[ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner) 把 GUI 組裝與腳本共用的判斷分開。`zcu_tools.gui.app.analysis_project.core` 是單一模組，由 `.importlinter` 的 `analysis-project-core-no-gui` 檢查。它不 import Qt binding、GUI state、session、widgets、remote、GUI plotting、GUI 錯誤型別 `gui.expected_error`，或同 app 的其他模組，包括 controller 和 UI。`zcu_tools.gui.app.fluxdep.core` 可 import 它，見 [Fluxdep 的中性邊界](../fluxdep/README.md#中性模組的依賴)。

反方向有另一條限制。`shared-no-analysis-project` 禁止共用 GUI、session、remote、measure 與 workflows 依賴 `gui.app.analysis_project`。

## Reference

### `fluxonium_components`

`fluxonium_components(document: ParameterDocument) -> tuple[str, ...]` 依文件順序回傳 kind 為 `qubit/fluxonium` 或以 `qubit/fluxonium/` 開頭的元件名稱。不修改文件，不讀 alias。不需要 GUI 的呼叫端使用此[中性判斷](#fluxonium-元件與分析目標)。

### `AnalysisSelection`

`AnalysisSelection(project_root: str | Path, entry: str = "", component: str | None = None)` 定義於 `gui.app.analysis_project.selection`。它保存[尚未開啟的目標](#fluxonium-元件與分析目標)，不讀檔也不註冊元件。空 entry 讓 GUI 維持未開啟。如果指定 component 卻未指定 entry，建構時拋出 `ValueError`。

### `AnalysisEntry`

`gui.app.analysis_project.entry.AnalysisEntry` 表示[已開啟但尚未選定元件的 entry](#fluxonium-元件與分析目標)。

- `open(project_root: str | Path, entry: str) -> AnalysisEntry` 開啟既有 entry，不解析 alias。沒有合法元件時拋出 `InvalidInputError`。
- `list_names(project_root: str | Path) -> tuple[str, ...]` 列出既有 entry，與 `open` 共用 Result root 慣例。
- `components` 是依 global 文件順序排列的合法元件名稱，不含預選決定。
- `select(self, component: str | None = None) -> AnalysisTarget` 驗證指定元件。只有省略名稱時，才讀 global alias 檔，並用已驗證的 `resources.entry.alias_table.AliasTable` 解析 `qubit`。缺失、未綁或無效的 alias 會報錯，不改選第一個元件。Alias 語法錯誤拋出 `InvalidInputError(alias_invalid)`，保留原訊息及 cause。不存在或 kind 不符的元件也拋出 `InvalidInputError`。

### `AnalysisTarget`

`gui.app.analysis_project.entry.AnalysisTarget` 保存[分析目標](#fluxonium-元件與分析目標)的絕對 `result_root`、entry 名稱、已驗證的 component 名稱及 `ResultEntry` 型別的 `resource`。

`open(selection: AnalysisSelection) -> AnalysisTarget` 要求非空 entry，依序呼叫 [`AnalysisEntry.open`、`select`](#analysisentry)。指定的 entry 不存在時傳出 `FileNotFoundError`；元件不存在或 kind 不符時拋出 `InvalidInputError`；alias 錯誤原樣傳出。

### `require_target`

`gui.app.analysis_project.entry.require_target(target: AnalysisTarget | None) -> AnalysisTarget` 回傳[已開啟的目標](#fluxonium-元件與分析目標)。未開啟時以 `FailedPreconditionError` 的 `no_entry` 拒絕分析寫入。

### `EntryDialog`

`gui.app.analysis_project.entry_dialog.EntryDialog` 以 Project root、Entry、Component 三個選單組裝[分析目標](#fluxonium-元件與分析目標)。建構式為 `EntryDialog(target: AnalysisTarget | None, parent: QWidget | None = None, *, project_root: str | Path)`。開啟 entry 後列出全部合法元件。有效的 `qubit` alias 只作預選。Alias 缺失或錯誤時，顯示原因並留空，使用者明選前停用 OK。不自選第一個、不補 alias、不安裝失敗的候選。沒有合法元件時顯示錯誤。`selected_target(self) -> AnalysisTarget | None` 回傳目前明確的選擇，未開啟或未選元件時回傳 `None`。

### CLI options

`--project-root` 指定 project root，`--entry` 指定既有 entry，`--component` 指定元件。省略 entry 時，launcher 啟動未開 entry 的 GUI。若指定 entry 而省略 component，則由[同一套目標組裝](#fluxonium-元件與分析目標)解析 global `qubit` alias。要在 alias 無效時從選單手選，可先省略 entry，再開 GUI 的選擇對話框。

### `add_analysis_entry_cli_options`

`gui.app.analysis_project.launcher.add_analysis_entry_cli_options(parser: argparse.ArgumentParser) -> None` 向 parser 註冊[共用選項](#cli-options)。

### `analysis_selection_from_args`

`gui.app.analysis_project.launcher.analysis_selection_from_args(args: argparse.Namespace, *, project_root: str) -> AnalysisSelection` 把 flags 轉為[尚未開啟的目標](#fluxonium-元件與分析目標)，不讀檔。省略 `--project-root` 時採用傳入的 `project_root`。沒有 entry 卻指定 component 時拋出 `ValueError`。

### `NativeSpectrumSelection`

`NativeSpectrumSelection(variable: str, device_axis: str)` 定義於 `gui.app.analysis_project.native`，保存[原始譜選擇](#選擇原始光譜)的變數與軸。Native 與 Labber 的儀器名都由 Load 請求另外傳遞。

### `DeviceChoices`

`DeviceChoices(names: tuple[str, ...], default: str, closed: bool)` 定義於 `gui.app.analysis_project.native_dialog`。`names` 依選單顯示順序排列，`default` 是初始文字。`closed=True` 時只接受清單上的名稱；否則接受任何去除前後空白後的非空名稱。

### `NativeSpectrumDialog`

`NativeSpectrumDialog(choices: DeviceChoices, experiments: frozenset[str], parent: QWidget | None = None, *, location: LoadLocation | None = None)` 定義於 `gui.app.analysis_project.native_dialog`。`experiments` 是 Skip 接受的精確實驗名。`location` 來自上次關窗後的 `load_location()`，不從 entry 推導。只有二維複數變數唯一時，才預選變數。所選變數有兩軸且只有一個頻率軸時，才預選另一軸為儀器軸。`device_name()` 回傳去除前後空白後的名稱，不合法則回 `None`。沒有可載入的二維譜、必要選擇未填或名稱不合法時，停用 OK。Axis 只用於 Labber 二維譜。子類可在選定儀器軸後調整預覽，也可用 `ValueError` 拒絕該譜並顯示原因。
