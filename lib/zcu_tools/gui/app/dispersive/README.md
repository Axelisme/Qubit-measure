**讀者：** framework-dev、operator、agent。以已存 predictor 投影 one-tone 譜、調參並匯出接受的色散擬合。

# Dispersive-shift analysis

## Quick start

在 repo 根執行 `python -m apps.dispersive`。依序操作：

1. 用 **Entry…** [選既有 entry 與 fluxonium 元件](../analysis_project/README.md#fluxonium-元件與分析目標)，或用[共用 CLI 選項](../analysis_project/README.md#cli-options)。
2. 用 **Load predictor…** [載入與原譜配對的 predictor](#entry-and-predictor)，再用 **Load one-tone…** [選譜](#以-predictor-投影-one-tone)。
3. 按 **Run preprocessing**，調整 g 與 r_f，按 **Use these g / r_f** [接受結果](#調參與接受結果)。
4. 按 **Export dispersive** [寫出接受的結果](#export_params)。

腳本入口是 `zcu_tools.analysis.dispersive` 與 `zcu_tools.resources.predictor_file`；控制介面範圍見 [ADR-0075〈L3 跨實驗整合分析〉](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## Entry and predictor

從 entry 的 predictors 目錄選與該批譜一起保存的 JSON。GUI 可以核對 Device 等輸入，不能由同名裝置判定是同一批資料。匯出的 predictor 可沒有 run ID 或時間；沒有另存的量測批次對照，GUI 無法驗明配對。跨批次 flux jump 時不要以現行 component 或後來覆寫的 predictor 代替。[ADR-0082〈Component 保存 offset 與 signed periods〉](../../../../../docs/adr/0082-component-flux-frame.md#component-保存-offset-與-signed-periods)說明座標與單位。舊 predictor JSON 或 component 文件先按 [參數升級指南〈預覽與套用〉](../../../../../docs/parameter-upgrades.md#預覽與套用) 處理。缺 flux、無效能量或新 predictor 不含已載入譜的 Device 時，保留原 predictor、inputs 和譜。成功換檔會清 predictor 快取，但不重投影已載入的譜，也不清除舊的前處理或已接受結果。若新檔改了 flux frame，先重載原譜；匯出前以新的輸入重新檢查並接受結果。

## Bare resonator frequency 的初值

[`ProjectService`](services/project.py) 依序取 `dispersive/<component>.json` 的 `params.bare_rf`、`params.plot_transitions.r_f`、global `resonator` alias 對應元件的 `freq`（MHz 轉 GHz），最後用 5 GHz。壞的 dispersive artifact seed 記警告後繼續找；`resonator` alias 缺席或未綁、沒有 `freq` 才可退到預設。壞 alias 或非數值 `freq` 會拒絕載入，不套用預設。讀 seed 不驗證 g，也不覆蓋已調好的 bare_rf。需要 g 的呼叫走 [`DispersiveParamsView.require_g()`](../../../resources/dispersive_file.py)。Preprocess 後 Tune 的 r_f 初值取 `median_rf`，不回寫 seed。

## 以 predictor 投影 one-tone

用 [共用 Source 區](../../widgets/README.md#spectrum-load) 選單檔或逐檔預覽。Skip 開啟時只停在 lab 宣告的 one-tone 掃 flux 譜，含 `onetone/flux_dep` 和 `OneTone/flux`。載入後顯示 `Loaded: <上層目錄/檔名>`，tooltip 是完整 realpath。

Native 選 variable、device axis 和 Device；Labber 選 Device 並可交換頻率與 flux 的軸角色。Device 必須在 predictor 名單內，預設第一台。 [`LoadService`](services/load.py) 用掃描軸代替該儀器的 snapshot 值，只取其他儀器的觀察。缺單一儀器的值貢獻為零；在場但無效或單位不符會指名拒絕。Native 也核對掃描軸單位；Labber 不核對該軸單位。若整份 snapshot 缺席（例如 Labber），predictor 必須恰有一台儀器。缺必要證據時預覽顯示原因並停用 OK；直接呼叫 service 也拒絕，不更動 state。

## 調參與接受結果

Preprocess 顯示背景及 bare_rf 線。g slider 為 0–200 MHz，r_f slider 以 300 ticks 跨資料頻率範圍。拖 sample-flux 線只移線，放開才重算該點；調 slider 後等 150 ms 重算 sample dots。Auto tune 以 sample lines 定義目標，只回填兩個 slider。按 **Use these g / r_f** 才畫完整 ground／excited 預測線，記錄這次接受的 g 和 bare_rf 供匯出。數值計算由 [`analysis.dispersive`](../../../analysis/dispersive/README.md) 及 [`simulate.fluxonium`](../../../simulate/fluxonium/prediction.py) 負責；固定解析度見 [`PREDICTION_RESOLUTION`](../../../analysis/dispersive/predict.py)。

## 匯出及切換目標

換 entry 或 component 時， [`DispersiveState`](state.py) 清掉舊 pipeline，以免將結果匯出到新元件。只匯出已接受的結果，見 [`export_params`](#export_params)。

## GUI 組裝與背景工作

[`DispersiveGuiBehavior`](app.py) 按 [Analysis project 的目標接縫](../analysis_project/README.md#fluxonium-元件與分析目標)裝配工具。 [`Controller`](controller.py) 提供命令及領域事件；[`PipelinePanelWidget`](ui/pipeline_panel.py) 協調 Preprocess、Tune 與 Figure。Worker 只計算，owner loop 的終局更新 state 並畫圖。計算期間停用換 entry 和 predictor；關窗時 [`MainWindow`](ui/main_window.py) 呼叫 [quiesce_background_work](#quiesce_background_work) 嘗試 drain，逾時不攔關窗。依賴和 owner 分工見 [ADR-0072〈分析 app 的 entry/component owner〉](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)、[ADR-0067〈Session、狀態與協作〉](../../../../../docs/adr/0067-gui-application.md#session狀態與協作)與 [ADR-0088〈OwnerScheduler port〉](../../../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)。

## Reference

### `ProjectService`

[`ProjectService`](services/project.py) 的 `list_predictors` 不建目錄。 `load_fit_inputs` 只收目錄內 JSON 檔名，通過檢查才發布 inputs。完整參數和失敗條件見 docstring。

### `LoadService`

[`LoadService.load_onetone`](services/load.py) 成功後以原檔的絕對 realpath 識別已載入譜；`OnetoneLoadedPayload.name` 也用此值。原始格式、選軸和 metadata 拒絕條件見[投影規則](#以-predictor-投影-one-tone)。

### `export_params`

[`ExportService.export_params`](services/export.py) 先寫 `dispersive/<component>.json`，保留舊 `plot_transitions` annotations，再只更新 global 已宣告的 g／bare_rf。不新增欄位，兩份檔案不共用交易。匯出值以 GHz 保存，回傳 artifact 路徑。未開 entry 或沒有已接受結果時拒絕。

### `quiesce_background_work`

[`PipelinePanelWidget.quiesce_background_work`](ui/pipeline_panel.py) 在 Qt owner thread 等 worker 和交付，預設共 5 秒。逾時回 False，不取消或捨棄工作。主窗仍可關，並不保證未交付工作已結算；Dispersive 不走 Fluxdep 的強制退出流程。`timeout_ms=0` 只看狀態，負值拒絕。
