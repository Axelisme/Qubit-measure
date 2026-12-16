# Dispersive-shift analysis

**讀者：** framework-dev、operator、agent。用已保存的 predictor 分析 one-tone 光譜並匯出色散擬合結果。

## Quick start

在 repo 根目錄啟動本機 GUI：

```bash
python -m apps.dispersive
```

1. 在 **Entry…** [選擇既有 entry 與 fluxonium 元件](../analysis_project/README.md#fluxonium-元件與分析目標)。也可用[共用 CLI 選項](../analysis_project/README.md#cli-options) `--project-root`、`--entry`、`--component`。
2. 用 **Load predictor…** [選一份已保存的 predictor](#entry-and-predictor)，再用 **Load one-tone…** [選譜](#以-predictor-投影-one-tone)。
3. 按 **Run preprocessing**。調整 g 與 r_f，再按 **Use these g / r_f** [接受結果](#調參與接受結果)。
4. 按 **Export dispersive** [寫入結果](#export_params)。

GUI 不開啟控制 socket。腳本不控制 GUI，直接用 `zcu_tools.analysis.dispersive` 做分析，以 `zcu_tools.resources.predictor_file` 讀取 predictor。兩種模式的分工見 [ADR-0075](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## Learn

### Entry and predictor

Dispersive 要用與譜相配的 predictor，不能用現在的 component 校準代替。[Analysis project](../analysis_project/README.md#fluxonium-元件與分析目標) 負責路徑慣例、選單與目標驗證，這個 app 不複製元件 kind 的判斷。若 `qubit` alias 缺失或錯誤，依[共用 CLI 與 dialog 規則](../analysis_project/README.md#cli-options)明選元件。

[`ProjectService`](#projectservice) 從 entry 的 predictors 目錄列出 JSON 檔，只接受目錄內的檔名。`resources.predictor_file.load_predictor_file` 只讀 v2，分別保存能量 EJ／EC／EL 與 `flux` 的 `offset`、`period`、`unit`。`simulate.fluxonium` 驗證能量完整性及物理約束。缺 flux 或載入失敗時，GUI 保留目前 inputs。若已載入 one-tone，新的 predictor 必須包含該譜的 Device。否則擋下切換，列出該 Device 和新 predictor 的儀器，保留原 predictor、inputs 和 one-tone。舊 predictor 須先用 `scripts/upgrade_parameters.py` 明確升級。

投影只用所選檔案的 flux frame，不讀目前的 component 校準，不注入 [`ComponentFluxProvider`](../fluxdep/README.md#componentfluxprovider)。Flux 以 Φ0 表示，計算式是 `offset + Σ(value[d] / period[d])`。Period 可為負數。Fluxdep [何時寫出可供選取的 predictor](../fluxdep/README.md#export_fluxdep_fit)由匯出器決定。

### Bare resonator frequency 的初值

[`ProjectService`](#projectservice) 依序取以下來源作為 bare_rf 的 state seed：

1. `dispersive/<component>.json` 的 `params.bare_rf`。
2. 同檔的 `params.plot_transitions.r_f`。
3. 從已驗證的 global alias 表解析 `resonator`。以該元件已設的 `freq` 作初值，由 MHz 轉為 GHz。
4. 5 GHz。

壞的 dispersive seed 只記一則警告，再試 alias 或預設值，不擋 predictor。讀 seed 不驗證 g。Caller 實際使用 g 時，`resources.dispersive_file.DispersiveParamsView.require_g()` 才驗證。重新載入 predictor 不覆蓋 state 已有的 tune bare_rf。Preprocess 後，畫面的 r_f slider 仍以 `median_rf` 為初值；這不是改寫 state seed。

### 以 predictor 投影 one-tone

選好 predictor 後，在 **Load one-tone…** 用 **File…** 選單檔，或用 **Folder…** 搭配 ◀ ▶ [逐檔預覽](../analysis_project/README.md#選擇原始光譜)。**Skip other experiments** 預設只停在 `onetone/flux_dep` 或 `OneTone/flux`，不在 two-tone 檔停留。起始目錄沿用上次 Load，首次使用程序工作目錄，不從 entry 推導。

載入後顯示 `Loaded: <上層目錄/檔名>`，滑鼠停在標籤上可看經 realpath 正規化的完整路徑。

Native 明示 variable 和 device_axis，預選規則見 [`NativeSpectrumDialog`](../analysis_project/README.md#nativespectrumdialog)。Native 與 Labber 都在 **Device** 欄選擇或輸入儀器。選單來自 predictor，預設為第一台；名稱不在清單時，OK 停用並顯示原因。**Axis: X=Flux, Y=Frequency** 只對 Labber 啟用，可切換為 **Axis: X=Frequency, Y=Flux**。Native 與 Labber 投影都產生 device-major signals 與 MHz 頻率，GUI State 保存 GHz。

[`LoadService`](#loadservice) 從同一個 Container 解讀 native metadata。被掃儀器只取掃描軸，不重加 snapshot 值。`device.snapshot_scalar_values` 只讀 predictor 的其他儀器。缺席的儀器貢獻為零；在場但值無效或單位不符會報錯並指名。Native 掃描軸也比對 predictor 的被掃儀器單位；Labber 掃描軸不做單位比對。無效 metadata 不當作缺席。

若沒記錄整份 snapshot，例如 Labber 或歷史 native，predictor 必須恰有一台儀器。來源譜保存所選儀器名。多儀器且缺 snapshot 時，預覽顯示原因並停用 OK；直接呼叫 `LoadService` 也會被拒絕。

### 調參與接受結果

Preprocess 先顯示背景與 bare_rf 線。Tune 的 g slider 是 0–200 MHz，r_f slider 以 300 ticks 跨 preprocess 的頻率範圍。拖動 sample-flux 線時只移線，放手後才重算該點。調 slider 後等 150 ms 再重算 sample dots。Auto tune 用 sample lines 定義目標函式，只回填 slider。

拖 slider 或 Auto tune 不代表接受結果。按 **Use these g / r_f** 才執行完整預測、顯示 ground／excited 色散線並記錄接受的結果。`simulate.fluxonium.prediction.PredictionResolution` 固定為 `qub_dim=15`、`qub_cutoff=30`、`res_dim=4`。演算法由 `analysis.dispersive` 與 `simulate.fluxonium` 擁有，GUI 協調輸入、背景計算與結果呈現。

### 匯出及切換目標

[`ExportService`](#export_params) 把接受的 g 與 bare_rf 保存為同一 entry 的 artifact，同時更新 global 已宣告的欄位。切換 entry 或 component 時，`gui.app.dispersive.state.DispersiveState` 清空舊 pipeline，以免把結果匯出到新目標。

### GUI 組裝與背景工作

[`app.py`](app.py) 的 `DispersiveGuiBehavior` 組合 State、Controller 與 MainWindow。它先呼叫 `lab.DispersiveGuiLab` 的 component registrar，再依 [`AnalysisSelection`](../analysis_project/README.md#analysisselection) 開啟目標。視窗把 lab 的 `dispersive_experiments` 傳給 Load 對話框作為 Skip 名單。Framework 不 import lab。組裝邊界見 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。

[`DispersiveState`](state.py) 持有 pipeline 與 `VersionTable`。[`Controller`](controller.py) 提供命令並送 domain events。單一 [`PipelinePanelWidget`](ui/pipeline_panel.py) 管理控制項、Preprocess／Tune tabs 與各自的 Matplotlib figures。

Preprocess、predict 和 Auto tune 由 `gui.session.adapters.qt_background.BackgroundRunner` 在 worker 計算。Worker 只回傳資料。Owner thread 的 `on_done` 才更新 State 並畫圖，見 [ADR-0067](../../../../../docs/adr/0067-gui-application.md)。計算中停用 entry 和 predictor 選擇，避免在途結果跨目標。[`MainWindow`](ui/main_window.py) 在關窗前以 [`quiesce_background_work`](#quiesce_background_work) 嘗試排空背景工作。逾時不阻止本 app 關閉。

## Reference

### `ProjectService`

[`gui.app.dispersive.services.project.ProjectService`](services/project.py) 管理[所選 predictor](#entry-and-predictor)及 [bare_rf 初值](#bare-resonator-frequency-的初值)。

- `list_predictors(self) -> tuple[str, ...]` 列出 entry 的 `predictors_path` 內的 JSON 檔名，不建目錄。
- `load_fit_inputs(self, predictor: str) -> FluxoniumInputs` 驗證目錄內的 fluxonium predictor 和 seed，再發布 inputs。絕對路徑、穿越目錄、非 JSON 名稱、不支援的模型，或新 predictor 不含已載入譜的 Device，都會拋出 `ValueError`。缺檔或無效內容的錯誤直接傳出。

### `LoadService`

[`gui.app.dispersive.services.load.LoadService`](services/load.py) 把 [one-tone 投影](#以-predictor-投影-one-tone) 發布到 GUI。`load_onetone(self, filepath: str, device: str, *, transpose_axes: bool = False, selection: NativeSpectrumSelection | None = None) -> str` 回傳檔案的絕對 realpath，亦為 `OnetoneEntry.name` 與 `OnetoneLoadedPayload.name`。`device` 必須是 predictor 的儀器名。無效選擇、metadata 或使用的 scalar 拋出 `ValueError`，不變更 state。I/O 錯誤直接傳出。

### `export_params`

`gui.app.dispersive.services.export.ExportService.export_params(self) -> str` [匯出已接受的結果](#匯出及切換目標)，回傳寫入的路徑。未開 entry 或尚未接受結果時不寫檔。

經 `resources.dispersive_file.save_dispersive_file` 先寫 `entry.dispersive_path / f"{component}.json"`。g 與 bare_rf 用 GHz，`created_at` 用 UTC，未知 `source.run_id` 寫 `null`。保留已有的 `plot_transitions` annotations。再用 `entry.parameters()` 更新 global 元件中已宣告的 g／bare_rf，不新增欄位。Artifact 與 global 分開寫，沒有跨檔原子性或 rollback。

### `quiesce_background_work`

`gui.app.dispersive.ui.pipeline_panel.PipelinePanelWidget.quiesce_background_work(self, timeout_ms: int = 5000) -> bool` 在 [GUI owner thread](#gui-組裝與背景工作) 等待 worker 與交付完成。預設共等 5 秒，全部完成回傳 `True`。逾時回傳 `False`，不取消工作或丟掉交付。零毫秒只檢查狀態，負數拋出 `ValueError`。
