**讀者：** framework-dev、agent。開啟既有 entry、選 fluxonium 元件，或把原始譜選擇交給分析 app。

# Analysis project

## Quick start

已持有 `ResultEntry` 的腳本，從 `zcu_tools.gui.app.analysis_project.core` 匯入 [`fluxonium_components`](#fluxonium_components)，傳 `snapshot(entry.parameters())`。有 UI 時，可用 [EntryDialog](#entrydialog) 或[啟動選項](#cli-options)取得 `AnalysisTarget`。

## Fluxonium 元件與分析目標

GUI 先用 [`AnalysisEntry`](#analysisentry) 開既有 entry，再用 [`AnalysisTarget`](#analysistarget) 保存已驗證的元件。路徑固定為 `project_root/result` 和 `project_root/Database`，不從 chip／qubit 名稱推導。Open 只讀指定 entry，不建立新 entry；需要列候選時才用 `list_names` 查該 Result root。呼叫端先註冊 lab components 才開目標，見[腳本的註冊與開檔範例](../../../analysis/fluxdep/README.md#export-the-accepted-fit)。

[ADR-0072〈分析 app 的 entry/component owner〉](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)界定共用選擇、檔案格式和數值 owner。需要依 component 取裝置校準時，用 [Fluxdep 的 `component_flux_context`](../fluxdep/README.md#component_flux_context)，不在這裡推導。

## 選擇原始光譜

[共用 Source 區](../../widgets/README.md#spectrum-load)負責檔案及資料夾瀏覽。這裡的 [`NativeSpectrumDialog`](#nativespectrumdialog) 加上 native 變數、儀器軸與兩種格式共用的 Device 欄。Native 資訊列列實驗名、point、開始時間；Labber 列軸與單位且可選頻率軸。預覽和載入使用同一組軸角色。裝置名稱與單位是否適用由 app 決定：[Fluxdep Load](../fluxdep/README.md#領域邊界不碰-experimentv2) 與 [Dispersive one-tone Load](../dispersive/README.md#以-predictor-投影-one-tone)分別記各自限制。

格式選擇與讀取失敗的回報見 [`datafile.read_spectrum_source`〈Labber〉](../../../datafile/README.md#labber)；分析端使用 [J1 的光譜投影](../../../analysis/fluxdep/README.md#j1-read-and-project-the-spectrum)。`spectrum_display_name` 只截取 POSIX 或 Windows 路徑的「上層目錄/檔名」；純名稱照原文顯示。不更改識別或讀檔。

## 中性模組的依賴

`analysis-project-core-no-gui` 阻止 `zcu_tools.gui.app.analysis_project.core` 匯入 Qt、GUI 機制及本 app 的其他模組；`shared-no-analysis-project` 阻止共用 GUI、Measure 與 workflows 反向依賴本 package。匯入規則見 [ADR-0072〈可執行投影〉](../../../../../docs/adr/0072-module-boundaries.md#可執行投影)。

## Reference

### `fluxonium_components`

[`core.fluxonium_components`](core.py) 從參數文件按原序取 `qubit/fluxonium` 或 `qubit/fluxonium/` 子 kind 的元件。不讀 alias，也不改文件或裝 GUI。

### `AnalysisSelection`

[`AnalysisSelection`](selection.py) 保存尚未開啟的 root、entry 和 component。不讀檔；只有 component 而無 entry 時拒絕。

### `AnalysisEntry`

[`AnalysisEntry`](entry.py) 的 `open`／`list_names` 共用 Result root。Open 不讀 alias，沒有合法元件時報錯。只有 `select()` 省略 component 時才解析 global `qubit`；缺失、未綁或無效不改選第一個。顯式名稱也必須是已知的 fluxonium 元件。

### `AnalysisTarget`

[`AnalysisTarget.open`](entry.py) 要求 `selection.entry` 非空，開啟既有 entry 並選已驗證的元件，帶 `ResultEntry` resource 和絕對 result root。開檔或選擇的失敗照傳。

### `require_target`

[`require_target`](entry.py) 缺 target 時以 `FailedPreconditionError(no_entry)` 拒絕分析寫入。

### `EntryDialog`

[`EntryDialog`](entry_dialog.py) 輸入 Project root 或按 **Browse…** 選資料夾，選 Entry 後按 **Open entry**，再選 Component。改 root 或 Entry 會清掉舊目標。能解析的 `qubit` alias 只作預選；解析失敗顯示原因，使用者明選前停用 OK。不補 alias 或採用失敗候選。`selected_target()` 未選齊時回 None。

### CLI options

`--project-root` 指定 root，`--entry` 指定既有 entry，`--component` 指定元件。省略 entry 可先開空視窗再手選，適合 alias 無效時。指定 entry 且省略 component 則依 [AnalysisEntry 的選擇規則](#analysisentry)解析 alias。

### `add_analysis_entry_cli_options`

[`add_analysis_entry_cli_options`](launcher.py) 將[共用選項](#cli-options)登記到 parser。

### `analysis_selection_from_args`

[`analysis_selection_from_args`](launcher.py) 用 flags 和預設 project root 組 [AnalysisSelection](#analysisselection)，不開檔。

### `NativeSpectrumSelection`

[`NativeSpectrumSelection`](native.py) 明示 native variable 與 device axis。儀器名稱另傳，不從 axis 名推測。

### `DeviceChoices`

[`DeviceChoices`](native_dialog.py) 依 `names` 排選單、用 `default` 預填。閉集合只接受名單內的儀器；開集合接受 trim 後的非空名稱。

### `NativeSpectrumDialog`

[`NativeSpectrumDialog`](native_dialog.py) 不讀 component 或 predictor。唯一的二維複數變數可預選；所選變數的兩軸中恰有一個頻率軸，才預選另一軸為儀器軸。Axis 切換只用於 Labber 二維譜。缺可載入的二維譜、必填選擇或合法名稱時停用 OK；子類可拒絕譜並提供原因。
