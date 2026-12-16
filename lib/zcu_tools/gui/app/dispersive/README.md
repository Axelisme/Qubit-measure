# Dispersive-shift analysis

**讀者：** framework-dev、operator、agent。用已保存的 predictor 分析 one-tone 光譜並匯出色散擬合結果。

## Quick start

在 repo 根目錄啟動本機 GUI：

```bash
python -m apps.dispersive
```

1. 在 **Predictor:** 輸入路徑並按 Enter，或用 **Browse…** [選 predictor](#predictor)。不必開 entry。
2. 用 **Load one-tone…** [選光譜](#以-predictor-投影-one-tone)。
3. 按 **Run preprocessing**。調整 g 與 r_f，再按 **Use these g / r_f** [接受結果](#調參與接受結果)。
4. 在 **Output:** 指定結果檔路徑並按 **Export**。要更新 global，再填 **Entry:** 和 **Qubit:** [重新匯出](#匯出)。

GUI 不開控制 socket。腳本用 `zcu_tools.analysis.dispersive` 分析，以 `zcu_tools.resources.predictor_file` 讀 predictor，並呼叫[同一個匯出函式](#export_dispersive_fit)。分工見 [ADR-0075](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## Learn

### Predictor

Predictor 第一次空白，Browse 從程序工作目錄開始。可以選任何位置的檔案；成功載入後保留該路徑。`resources.predictor_file.load_predictor_file` 只讀 v2，`simulate.fluxonium` 驗證 EJ／EC／EL 的完整性與物理約束。舊 predictor 須先以 `scripts/upgrade_parameters.py` 升級。

投影用檔內 flux frame，不讀目前的 component 校準。Flux 以 Φ0 表示，計算式是 `offset + Σ(value[d] / period[d])`，period 可為負。Fluxdep 的[匯出器](../fluxdep/README.md#export_fluxdep_fit)可產生此檔。

新 predictor 必須包含已載入譜的 Device，且單位須與該譜相容。切換失敗保留 predictor、inputs 與已載入譜。切換成功以原譜的掃描值和 acquisition snapshot 重算 flux 座標，清除舊的 preprocess 與接受結果。重新執行 Preprocess 後才能接受並匯出新結果。

### 以 predictor 投影 one-tone

在 **Load one-tone…** 用 **File…** 選單檔，或用 **Folder…** 和 ◀ ▶ [逐檔預覽](../analysis_project/README.md#選擇原始光譜)。**Skip other experiments** 預設只停在 `onetone/flux_dep` 或 `OneTone/flux`。Load 初次從程序工作目錄開始，之後沿用上次位置。載入後顯示 `Loaded: <上層目錄/檔名>`；滑鼠停在標籤上可看完整路徑。

Native 明示 variable 和 device axis，預選規則見 [`NativeSpectrumDialog`](../analysis_project/README.md#nativespectrumdialog)。Native 與 Labber 都要在 **Device** 指名 predictor 中的儀器，預設第一台。名稱不在清單時，OK 停用並說明原因。**Axis** 只對 Labber 啟用，可交換 flux 與 frequency 角色。GUI 保存的頻率用 GHz。

[`LoadService`](services/load.py) 從同一個 Container 讀 native metadata。被掃儀器只取掃描軸，不重加 snapshot 值。`device.snapshot_scalar_values` 只讀 predictor 的其他儀器。缺席的儀器貢獻為零；有記錄但數值無效時報錯。Load 與換 predictor 都呼叫 `analysis.flux.require_compatible_device_units` 比對掃描軸及用到的 snapshot 單位。`native`、`a.u.` 與空白未記錄單位，和任意單位相容；兩個已記錄的不同單位會報錯，不換算。Labber 軸投影為 `native`。

沒有整份 snapshot 時，例如 Labber 或舊 native，predictor 必須恰有一台儀器。無效的 metadata 不當成缺席。多儀器且缺 snapshot 時，預覽說明原因並停用 OK，直接呼叫 `LoadService` 也會拒絕。

### 調參與接受結果

Preprocess 後，r_f 從 `median_rf` 起調。g slider 是 0–200 MHz，r_f slider 以 300 ticks 跨 preprocess 的頻率範圍。拖動 sample-flux 線時只移線，放手後重算該點。調 slider 後等 150 ms 再重算 sample dots。Auto tune 用 sample lines 定義目標函式，只回填 slider。

按 **Use these g / r_f** 才執行完整預測、顯示 ground／excited 色散線並接受結果。拖 slider 或 Auto tune 不代表接受。`simulate.fluxonium.prediction.PredictionResolution` 使用 `qub_dim=15`、`qub_cutoff=30`、`res_dim=4`。

### 匯出

Output 和 Entry 第一次空白，Browse 從程序工作目錄開始。從 Output 的 Browse 選到既有檔時先確認；直接填路徑不另外詢問。Predictor、Output 和 Entry 只在本次 GUI 保留。

只填 Output 時只寫檔。要更新 global，用[共用 Entry／Qubit 欄位](../analysis_project/README.md#fluxonium-元件與分析目標)選既有 entry 和 fluxonium；有效的 global `qubit` alias 可預選。只填 Entry 或只填 Qubit、Output 空白、尚未接受結果時，Export 停用並說明原因。選擇寫回目標不改目前的譜或 fit。

### GUI 組裝與背景工作

[`DispersiveGuiBehavior(lab)`](app.py) 註冊 lab 元件，不開 entry。它組裝 State、Controller 和 MainWindow，並將 `dispersive_experiments` 傳給 Load 的 Skip。Framework 不 import lab。組裝邊界見 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。

[`PipelinePanelWidget`](ui/pipeline_panel.py) 負責控制項與圖。Preprocess、predict 與 Auto tune 在 `BackgroundRunner` 的 worker 計算，只在 owner thread 更新 State 和圖，見 [ADR-0067](../../../../../docs/adr/0067-gui-application.md)。計算中停用 predictor 與 Export。關窗前，`quiesce_background_work(timeout_ms=5000)` 等待 worker 和交付，逾時不阻止關窗。

## Reference

### `export_dispersive_fit`

[`gui.app.dispersive.core.export_dispersive_fit(output_path, g, bare_rf, *, target=None)`](core.py) 寫 `zcu.dispersive` v1。g 與 bare_rf 用 GHz，`created_at` 用 UTC，未知 `run_id` 寫 `null`。既有 Output 須是可讀的 dispersive 檔，其 `plot_transitions` 保留，其他欄位覆寫。

函式先驗證輸出與 global 變更。Output 上層目錄必須存在，Output 不得是目錄或所選 entry 的 global 檔。有 target 時先提交已宣告的 g／bare_rf，再用 `resources.dispersive_file` 原子寫 Output。不新增欄位，不寫 ledger，沒有跨檔 rollback。若寫 Output 失敗，錯誤會說明 global 是否已更新。

核心由 `.importlinter` 的 `dispersive-core-no-gui` 檢查。它可 import `gui.app.analysis_project.core` 的 `ExportTarget`，不依賴 Qt、GUI state、session、controller 或 UI。
