**讀者：** framework-dev、operator、agent。以已存 predictor 投影 one-tone 譜、調參並匯出接受的色散擬合。

# Dispersive-shift analysis

## Quick start

在 repo 根執行 `python -m apps.dispersive`。依序操作：

1. 在 **Predictor:** 輸入與該批譜相配的 JSON 路徑並按 Enter，或用 **Browse…** [選檔](#predictor)。
2. 用 **Load one-tone…** [選譜](#以-predictor-投影-one-tone)。載入後自動 preprocessing，完成時顯示 **Preprocess** 圖。
3. 輸入 g 與 r_f（MHz）或拖滑桿，按 **Use these g / r_f** [接受結果](#調參與接受結果)。在 **Output:** 填結果檔路徑並按 [**Export**](#匯出)。要更新 global，再填 **Entry:** 與 **Qubit:**。

[Dispersive Notebook](../../../../../notebook_md/analysis/dispersive.md) 示範同一套無 Qt 的投影與匯出入口。腳本直接用 `zcu_tools.analysis.dispersive` 分析，用 `zcu_tools.resources.predictor_file` 讀 predictor。控制介面範圍見 [ADR-0075〈L3 跨實驗整合分析〉](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## Predictor

可選任何位置的 [v2 predictor](../../../../../docs/storage-format-history/predictor-v2.md)，例如 [Fluxdep 剛寫出的檔](../fluxdep/README.md#export)。欄位初始為空，接受 `~`；Browse 從欄位所指位置或程序工作目錄開始。投影只用檔內能量與 frame，不查 component。GUI 核對 Device 等輸入，不能從同名裝置判定是同一批量測；有 flux jump 時尤其不要用後來覆寫的檔代替。舊格式先依 [參數升級指南](../../../../../docs/parameter-upgrades.md#預覽與套用)升級。

新檔無效、缺 flux，或與已載入譜的 Device 或單位不相容時，保留現有 predictor、輸入及光譜。切換成功後，若能量、offset、各儀器的 period 或單位有變，使用原譜的掃描值與 acquisition snapshot 重算 flux 軸，清掉舊圖和已接受結果，並自動對重投影的譜執行 preprocessing。若參數完全相同，只換路徑；儀器排列順序不影響比較。

## 以 predictor 投影 one-tone

用 [共用 Source 區](../../widgets/README.md#spectrum-load) 選單檔或逐檔預覽。Skip 開啟時只停在 lab 宣告的 one-tone 掃 flux 譜，含 `onetone/flux_dep` 和 `OneTone/flux`。載入後顯示 `Loaded: <上層目錄/檔名>`，tooltip 是完整 realpath。

Native 選 variable、device axis 和 Device；Labber 選 Device 並可交換頻率與 flux 的軸角色。Native 保留掃描軸的單位標籤；[`project_labber_spectrum`](../../../analysis/fluxdep/native.py) 一律回 `native`，不視為有記錄的單位。Device 必須在 predictor 名單內。[共用閉集合選單](../analysis_project/README.md#devicechoices)以 predictor 的儀器順序為準，沒有可預選的記錄時用首項。GUI 保存的頻率用 GHz。

預覽、載入與換 predictor 使用 [`project_onetone_flux`](#project_onetone_flux)。它以掃描軸取代被掃儀器的 snapshot 值，再用 predictor 與 snapshot 共有的其他儀器。其餘儀器當 0；預覽與主窗指名提示，不阻止載入，因此缺整份 snapshot 的 Labber 或舊 native 也可配多儀器 predictor。使用的值無效、單位[不相容](../../../analysis/README.md#多-device-flux-座標)或 native metadata 無效時拒絕，不當成缺席。讀 snapshot 時，[`snapshot_scalar_values`](../../../device/snapshot.py) 先拒絕明寫但空白的 `value_unit`。

## 調參與接受結果

Preprocess 顯示背景及 bare_rf 線。r_f 從資料的 `median_rf` 起調。g 滑桿為 0–200 MHz，r_f 滑桿以 300 格跨資料頻率範圍。滑桿選用該格的值；數字欄按 Enter 或失焦時提交完整輸入，滑桿只顯示最近一格。超出範圍時滑桿停在端點，不截短輸入。g 須為有限非負數，r_f 須為有限正數；無效輸入留紅框和原因，計算沿用上次有效值。

拖 sample-flux 線只移線，放開才重算該點。調 g 或 r_f 後等 150 ms 再重算 sample dots。Auto tune 以 sample lines 定義目標，搜尋範圍與滑桿相同，超出範圍的起點限在端點，回填未取整的結果。

按 **Use these g / r_f** 才以目前完整數值畫 ground／excited 預測線，並記錄這次接受的 g 和 bare_rf 供匯出。改欄位、拖滑桿或 Auto tune 不算接受。圖標題和匯出訊息的摘要不影響存檔精度。數值計算由 [`analysis.dispersive`](../../../analysis/dispersive/README.md) 及 [`simulate.fluxonium`](../../../simulate/fluxonium/prediction.py) 負責；固定解析度見 [`PREDICTION_RESOLUTION`](../../../analysis/dispersive/predict.py)。

## 匯出

Export 需要 **Output:** 路徑和已接受的結果。用[共用輸出與寫回欄位](../analysis_project/README.md#選填的寫回目標)選 Output 以及選填的 Entry／Qubit。Output 留空時，Browse 依載入譜建議檔名（例如 `onetone_dispersive.json`）。欄位不齊或選擇無效時，按鈕停用並說明原因。改寫回目標不會清除譜或 fit。路徑只在本次 GUI 保留。

已有 Output 時整份覆寫，但只覆寫讀得到的 dispersive 檔，舊檔裡手寫的 `plot_transitions` 會消失。有寫回時，更新所選 global 元件的 `ext.g` 和 `ext.bare_rf`（GHz），保留其它欄位及 `ext` 內容。元件未宣告 `ext` 時兩份檔都不寫。若 global 已提交但 Output 寫檔失敗，訊息會列出已更新的元件與欄位。

## GUI 組裝與背景工作

[`DispersiveGuiBehavior`](app.py) 組裝 Controller 與 MainWindow。Lab 提供元件註冊、Load 的實驗名過濾與[掃描儀器讀法](../../../../../zcu_lab/README.md#lab-組裝與註冊)，見 [GUI 組合根](../../../../../apps/README.md#從-cli-組裝-app)。[`PipelinePanelWidget`](ui/pipeline_panel.py) 協調 Preprocess、Tune 與 Figure。Worker 算出結果，owner loop 更新 state 和畫面，見 [ADR-0088〈OwnerScheduler port〉](../../../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)。計算時顯示忙碌列，停用 Predictor、Load、調參與 Export。Preprocess 失敗時在畫面顯示原因，停用 g／r_f；重新 Load 即可重試。

[主視窗](ui/main_window.py) 關閉前用 [`quiesce_background_work`](#quiesce_background_work) 等待。逾時仍關窗，不詢問；若仍有背景工作，採用 [runtime 的直接退出路徑](../../README.md#process-runtime-runtimepy)。

## Reference

### `project_onetone_flux`

[`project_onetone_flux`](core.py) 用 [`predictor.flux.to_frame()`](../../../resources/predictor_file.py) 取得的 frame、掃描裝置及軸，配上 [`onetone_source_snapshot`](core.py) 取得的快照，回傳 Φ₀ 軸與假設為 0 的儀器名。參數與拒絕條件見 docstring。GUI 的 [`LoadService.load_onetone`](services/load.py) 成功後以原檔的絕對 realpath 識別譜，`OnetoneLoadedPayload.name` 也用此值。

### `export_dispersive_fit`

[`export_dispersive_fit`](core.py) 傳入輸出路徑、接受的 g 與 bare_rf（GHz）及選填的 [`ExportTarget`](../analysis_project/README.md#exporttarget)。驗證、寫入順序與 I/O 失敗見 docstring；輸出為 [`zcu.dispersive` v1](../../../resources/README.md#entry-分析格式檔)。Core 的無 Qt 依賴由 [ADR-0072〈可執行投影〉](../../../../../docs/adr/0072-module-boundaries.md#可執行投影)的 `dispersive-core-no-gui` 檢查。

### `quiesce_background_work`

[`PipelinePanelWidget.quiesce_background_work`](ui/pipeline_panel.py) 在 Qt owner thread 等 worker 和交付，預設共 5 秒。逾時回 False，不取消或捨棄工作。主窗仍可關，並不保證在途工作已交付。`timeout_ms=0` 只看狀態，負值拒絕。
