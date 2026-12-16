# Dispersive-shift analysis

**讀者：** framework-dev、operator、agent。用已保存的 predictor 分析 one-tone 光譜並匯出色散擬合結果。

## Quick start

在 repo 根目錄啟動本機 GUI：

```bash
python -m apps.dispersive
```

1. 在 **Predictor:** 輸入路徑並按 Enter，或用 **Browse…** [選 predictor](#predictor)。不必開 entry。
2. 用 **Load one-tone…** [選光譜](#以-predictor-投影-one-tone)。載入後自動 preprocessing，完成時顯示 **Preprocess** 圖。
3. 輸入 g 與 r_f（MHz）或拖滑桿，再按 **Use these g / r_f** [接受結果](#調參與接受結果)。在 **Output:** 指定結果檔路徑並按 **Export**。要更新 global，再填 **Entry:** 和 **Qubit:** [重新匯出](#匯出)。

GUI 不開控制 socket。[Dispersive Notebook](../../../../../notebook_md/analysis/dispersive.md) 在開頭選 predictor 和結果檔路徑，手填 bare_rf，使用[同一個匯出函式](#export_dispersive_fit)。兩個選填欄位 `entry_path` 與 `component` 都有值才更新 global。腳本可直接用 `zcu_tools.analysis.dispersive` 分析，以 `zcu_tools.resources.predictor_file` 讀 predictor。分工見 [ADR-0075](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## Learn

### Predictor

Predictor 第一次空白，Browse 從程序工作目錄開始。可以選任何位置的檔案。路徑接受 `~`，Browse 也以展開後的位置為起點。成功載入後保留該路徑。`resources.predictor_file.load_predictor_file` 只讀 v2，`simulate.fluxonium` 驗證 EJ／EC／EL 的完整性與物理約束。舊 predictor 須先以 `scripts/upgrade_parameters.py` 升級。

投影用檔內 flux frame，不讀目前的 component 校準。Flux 以 Φ0 表示，計算式是 `offset + Σ(value[d] / period[d])`，period 可為負。Fluxdep 的[匯出器](../fluxdep/README.md#export_fluxdep_fit)可產生此檔。

新 predictor 必須包含已載入譜的 Device，且單位須與該譜相容。切換失敗保留 predictor、inputs 與已載入譜。切換成功後，如果 EJ／EC／EL、offset、各儀器的 period 或單位有變，用原譜的掃描值和 acquisition snapshot 重算 flux 座標。GUI 清除舊圖和接受結果，並自動對重投影的譜執行 preprocessing。所有參數都相同時只更新路徑，保留 flux 座標與結果；檔內儀器的排列順序不影響判定。

### 以 predictor 投影 one-tone

在 **Load one-tone…** 用 **File…** 選單檔，或用 **Folder…** 和 ◀ ▶ [逐檔預覽](../analysis_project/README.md#選擇原始光譜)。**Skip other experiments** 預設只停在 `onetone/flux_dep` 或 `OneTone/flux`。Load 初次從程序工作目錄開始，之後沿用上次位置。載入後顯示 `Loaded: <上層目錄/檔名>`；滑鼠停在標籤上可看完整路徑。

Native 明示 variable 和 device axis，預選規則見 [`NativeSpectrumDialog`](../analysis_project/README.md#nativespectrumdialog)。**Device** 下拉選單依 predictor 順序列出與檔案數值 snapshot 共有的儀器；沒有交集或 snapshot 時列出 predictor 的全部儀器。每次開檔時，lab 讀到的掃描儀器若在下拉選單中就預選它，否則用第一項。可手打 predictor 裡的任何名稱；predictor 沒有該名時，OK 停用並說明原因。**Axis** 只對 Labber 啟用，可交換 flux 與 frequency 角色。GUI 保存的頻率用 GHz。

Load 預覽、載入與換 predictor 都用 [`project_onetone_flux`](#project_onetone_flux)。被掃儀器只取掃描軸，不重加 snapshot 值。其他儀器只有在 predictor 和 snapshot 裡都有記錄時才取值。有效值的單位用 `analysis.flux.require_compatible_device_units` 和 predictor 比對，掃描軸也用同一規則。`native`、`a.u.` 與空白未記錄單位，和任意單位相容；兩個已記錄的不同單位會報錯，不換算。Labber 軸投影為 `native`。

Labber 和舊 native 即使沒有 snapshot，也能搭配多儀器 predictor。依使用者 2026-12-16 裁定，無論整份 snapshot 未記錄，或只缺某台儀器，該儀器都當 0。Load 預覽指名提示，不停用 OK；載入後主視窗保留提示，換 predictor 時更新。有記錄但值無效或不相容時報錯並指名。無效的 native metadata 也報錯，不當成缺席。

### 調參與接受結果

Preprocess 後，r_f 從 `median_rf` 起調。g 滑桿是 0–200 MHz，r_f 滑桿以 300 格跨資料的頻率範圍。移動滑桿就用該格的值。在欄位輸入後按 Enter 或離開欄位，滑桿只顯示最近的一格。輸入超出滑桿範圍時，滑桿停在端點，計算仍用輸入的值。g 必須大於或等於 0，r_f 必須大於 0，兩者都須是有限數值。無效輸入加紅框，tooltip 說明原因，計算沿用上次有效的值。

拖動 sample-flux 線時只移線，放手後重算該點。調整 g 或 r_f 後等 150 ms 再重算 sample dots，避免拖曳時每格都重算。Auto tune 用 sample lines 定義目標函式，搜尋範圍與滑桿相同。欄位值超出搜尋範圍時從端點開始搜尋，完成後把未取整的結果回填欄位。

按 **Use these g / r_f** 才以目前的完整數值執行預測、顯示 ground／excited 色散線並接受結果。Export 使用當時接受的值。圖標題與匯出訊息只顯示摘要，不改變檔案中的精度。編輯欄位、拖滑桿或 Auto tune 都不代表接受。`simulate.fluxonium.prediction.PredictionResolution` 使用 `qub_dim=15`、`qub_cutoff=30`、`res_dim=4`。

### 匯出

Output 和 Entry 起初空白，Browse 從程序工作目錄開始。Output 欄空白時，Browse 用載入譜的檔名預填，例如 `onetone_dispersive.json`。來源是 `data.h5` 時取它所在的目錄名。Output 已有值則沿用欄裡的位置與檔名。兩欄都接受 `~`，Browse 也以展開後的位置為起點。從 Output 的 Browse 選到既有檔或連結時先確認；直接填路徑不另外詢問。Predictor、Output 和 Entry 只在本次 GUI 保留。

只填 Output 時只寫檔。要更新 global，用[共用 Entry／Qubit 欄位](../analysis_project/README.md#fluxonium-元件與分析目標)選既有 entry 和 fluxonium；有效的 global `qubit` alias 可預選。只填 Entry 或只填 Qubit、Output 空白、尚未接受結果時，Export 停用並說明原因。選擇寫回目標不改目前的譜或 fit。

### GUI 組裝與背景工作

[`DispersiveGuiBehavior(lab)`](app.py) 註冊 lab 元件，不開 entry。它組裝 State、Controller 和 MainWindow，並將 `dispersive_experiments` 和 `recorded_flux_device` 分別傳給 Load 的 Skip 和 Device 預選。Framework 不 import lab。組裝邊界見 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。

[`PipelinePanelWidget`](ui/pipeline_panel.py) 負責控制項與圖。Preprocess、predict 與 Auto tune 在 `BackgroundRunner` 的 worker 計算，只在 owner thread 更新 State 和圖，見 [ADR-0067](../../../../../docs/adr/0067-gui-application.md)。計算中顯示忙碌列，停用 Predictor、Load、調參與 Export，避免背景工作讀到不同的輸入。Preprocess 失敗時，畫面顯示原因，g／r_f 保持停用。重新 Load 即可重試。關窗前，`quiesce_background_work(timeout_ms=5000)` 等待 worker 和交付，逾時仍關窗，不跳出確認對話框。若退出時工作仍未完成，runtime 先寫完 log，再以 Qt 事件迴圈的退出碼結束程序，不等 worker 或析構視窗。工作已完成時照常析構視窗。

## Reference

### `project_onetone_flux`

[`gui.app.dispersive.core.project_onetone_flux(frame, device, unit, dev_values, snapshot)`](core.py) 接收一維掃描軸，回傳 `OnetoneFluxProjection`。其中 `fluxs` 是一維 Φ0 軸，`zero_devices` 是當 0 的儀器名稱 tuple。使用 predictor 的 `flux.to_frame()`、譜的掃描軸和單位，以及 `onetone_source_snapshot(source)` 讀出的 acquisition snapshot。Notebook 可用這兩個無 Qt 的函式，不必自行解讀 snapshot 值。

### `export_dispersive_fit`

[`gui.app.dispersive.core.export_dispersive_fit(output_path, g, bare_rf, *, target=None)`](core.py) 寫 `zcu.dispersive` v1。g 與 bare_rf 用 GHz，`created_at` 用 UTC，未知 `run_id` 寫 `null`。既有 Output 須是可讀的 dispersive 檔，其 `plot_transitions` 保留，其他欄位覆寫。

函式先驗證輸出與 global 變更。Output 上層目錄必須存在，Output 不得是目錄或所選 entry 的 global 檔。有 target 時，先把 GHz 值寫入該元件的 `ext.g` 與 `ext.bare_rf`，再用 `resources.dispersive_file` 原子寫 Output。重複匯出會覆蓋這兩個值，不影響其他欄位或 `ext` 內容。元件未宣告 `ext` 時報錯，兩個檔案都不寫。

同在 `ext` 的 `best_ro_freq`、`reset_f` 等讀出頻率用 MHz。GUI 不會為 `ext` 欄位加單位標籤。匯出不寫 ledger，兩個檔案沒有共同 rollback。若 global 更新後寫 Output 失敗，錯誤會列出已更新的欄位。

核心由 `.importlinter` 的 `dispersive-core-no-gui` 檢查。它可 import `gui.app.analysis_project.core` 的 `ExportTarget`，不依賴 Qt、GUI state、session、controller 或 UI。
