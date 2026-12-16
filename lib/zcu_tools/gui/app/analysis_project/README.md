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

[Fluxdep](../fluxdep/README.md#entry-and-export) 與 [dispersive](../dispersive/README.md#匯出) 都以路徑寫檔，只在 Export 區填 Entry 和 Qubit 才更新 global。

## Learn

### Fluxonium 元件與分析目標

腳本拿到 global 參數文件後，只需知道哪些元件可分析。[`gui.app.analysis_project.core.fluxonium_components`](#fluxonium_components) 是框架唯一判斷 fluxonium kind 的地方，不讀 alias，也不持有 GUI 狀態。

兩個 app 用 `SavePathField` 顯示 Predictor（fluxdep）或 Output（dispersive）。輸出欄起初留空，只有按 **Browse…** 且欄位仍空時，才向 caller 的 `default_name` 取得檔名。已有值則沿用欄內路徑。`gui.app.analysis_project.default_output_name(source, suffix)` 取來源檔的 stem；`data.h5` 改取上層目錄名。沒有來源便不填。它和 `EntryQubitFields` 的 Entry 都接受 `~`，Browse 也以展開後的位置為起點。從輸出檔的 Browse 選到既有檔或連結時先確認；直接填路徑不另外詢問。寫檔前，兩個 core 都用 `validate_export_destination` 驗證上層目錄存在、路徑不是目錄，也不是所選 entry 的 global 檔。

兩個 app 共用的 `EntryQubitFields` 從 `export_fields.py` 把 Entry 和 Qubit 欄位放在 Export 表單，不依賴任一分析 app。它用 `open_analysis_entry(Path(...))` 唯讀開啟指定目錄，再列出 fluxonium。有效的 `qubit` alias 只做預選，其他情形由使用者選擇。兩欄皆空不寫回，只填一欄則停用 Export。`ExportTarget(entry, component)` 在選取時驗證元件名稱和 kind，匯出以新讀取的 global 再驗證一次。

`resources.entry.ResultEntry` 擁有 global 參數的 `parameters()`。分析匯出不從 entry 推導 predictor 或 dispersive 檔路徑。兩個 app 與 Notebook 的匯出都不寫 ledger，也不呼叫 Database Save。App 不建立新 entry，不從 chip／qubit 推導舊兩級 project 路徑，不掃描 result scope，也沒有 `params.json` CLI 或 Notebook `params.json` fallback。

### 選擇原始光譜

用 [Source 區](../../widgets/README.md#spectrum-load) 的 **File…** 選單檔，或用 **Folder…** 及 ◀ ▶ 預覽資料夾。Native 的資訊列顯示實驗名、point 和開始時間；Labber 顯示軸名與單位。Labber 的 **Axis** 選定檔案中哪一軸是頻率。預覽、對齊參考線和載入都使用同一組軸角色。兩個 app 分開記住關窗時的位置，只保存在記憶體。重新開啟時不讀取上次停留的譜，按 ▶ 繼續。

選了檔案不等於選了可供分析的二維譜。[`datafile.read_spectrum_source`](../../../datafile/README.md) 依檔頭回傳 `Container` 或 `LabberData`。宣告為 native 的檔案若讀取失敗，不改用 Labber。Native 的陣列與 metadata 來自同一個 `Container`。[`analysis.fluxdep.native`](../../../analysis/fluxdep/README.md) 負責把資料投影成 device-major 光譜，不推測 cfg 或容器布局。

[`NativeSpectrumSelection`](#nativespectrumselection) 明示 native 變數與儀器軸。[`NativeSpectrumDialog`](#nativespectrumdialog) 預覽兩種格式，不讀 component 或 predictor。Caller 用 [`DeviceChoices`](#devicechoices) 提供候選名稱和 fallback，並注入 lab 的 `recorded_device` 讀法。對話框從已載入的 native `Container` 取同一份 snapshot，以 `device.snapshot_numeric_names` 列出帶有限數值的儀器名。建立選單和預選 **Device** 都不讀單位。每次換檔重新預選。Fluxdep [用已載入的譜](../fluxdep/README.md#領域邊界不碰-experimentv2) 提供建議名稱，另加 Type、**Alignment source:** 和對齊參考線。Dispersive [只接受 predictor 的儀器名](../dispersive/README.md#以-predictor-投影-one-tone)。

Fluxdep 與 dispersive 使用共用的 `gui.app.analysis_project.spectrum_display_name(name)`。POSIX 或 Windows 來源路徑只顯示「上層目錄/檔名」。Fluxdep v3 從檔案還原來源身分；沒有路徑分隔符的名稱直接顯示。此函式不讀檔，也不改變呼叫者保存的身分。

### 中性模組的依賴

[ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner) 把 GUI 組裝與腳本共用的判斷分開。`zcu_tools.gui.app.analysis_project.core` 是單一模組，由 `.importlinter` 的 `analysis-project-core-no-gui` 檢查。它不 import Qt binding、GUI state、session、widgets、remote、GUI plotting、GUI 錯誤型別 `gui.expected_error`，或同 app 的其他模組，包括 controller 和 UI。`gui.app.fluxdep.core` 和 `gui.app.dispersive.core` 可 import 它。不經 GUI 的呼叫端只需提供路徑和可選的 `ExportTarget`。

反方向有另一條限制。`shared-no-analysis-project` 禁止共用 GUI、session、remote、measure 與 workflows 依賴 `gui.app.analysis_project`。

## Reference

### `fluxonium_components`

`fluxonium_components(document: ParameterDocument) -> tuple[str, ...]` 依文件順序回傳 kind 為 `qubit/fluxonium` 或以 `qubit/fluxonium/` 開頭的元件名稱。不修改文件，不讀 alias。不需要 GUI 的呼叫端使用此[中性判斷](#fluxonium-元件與分析目標)。

### `open_analysis_entry`

`open_analysis_entry(path: Path) -> ResultEntry` 唯讀開啟指定的 existing entry 目錄。目錄須含 `parameters.yaml`；不掃描 Result root，也不建立 entry 或 Database。

### `ExportTarget`

`ExportTarget(entry: ResultEntry, component: str)` 接收已開啟的 entry 與 global 中明確指定的 fluxonium 名稱。它不解析 alias。元件不存在或 kind 不符時拋出 `ValueError`。匯出時以 `require_current(document)` 對新讀取的 global 再驗證一次。

### `NativeSpectrumSelection`

`NativeSpectrumSelection(variable: str, device_axis: str)` 定義於 `gui.app.analysis_project.native`，保存[原始譜選擇](#選擇原始光譜)的變數與軸。Native 與 Labber 的儀器名都由 Load 請求另外傳遞。

### `DeviceChoices`

`DeviceChoices(names: tuple[str, ...], default: str, closed: bool)` 定義於 `gui.app.analysis_project.native_dialog`。`names` 依 caller 順序排列，`default` 在檔案沒有記錄掃描儀器時預選。`closed=False` 的下拉選單合併 `names` 和檔案中有有限數值的儀器，可手打任意非空名稱。`closed=True` 只列兩者的交集，按 `names` 的順序；沒有交集則全部列出。預選名稱不在下拉選單時改選第一項。手打仍可接受 `names` 中的任何名稱。

### `NativeSpectrumDialog`

`NativeSpectrumDialog(choices: DeviceChoices, experiments: frozenset[str], parent: QWidget | None = None, *, recorded_device: Callable[[Container], str | None], location: LoadLocation | None = None)` 定義於 `gui.app.analysis_project.native_dialog`。`experiments` 是 Skip 接受的精確實驗名。`recorded_device` 讀取 native 檔的掃描儀器名，沒記錄時回 `None`；Labber 不呼叫它。`location` 來自上次關窗後的 `load_location()`，不從 entry 推導。只有二維複數變數唯一時，才預選變數。所選變數有兩軸且只有一個頻率軸時，才預選另一軸為儀器軸。`device_name()` 回傳去除前後空白後的名稱，不合法則回 `None`。沒有可載入的二維譜、必要選擇未填或名稱不合法時，停用 OK。Axis 只用於 Labber 二維譜。子類可在選定儀器軸後調整預覽，也可用 `ValueError` 拒絕該譜並顯示原因。
