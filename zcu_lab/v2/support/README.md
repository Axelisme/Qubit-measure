**讀者：** lab-author。查即時圖、搜尋狀態與裝置操作的分工。

# 實驗共用工具

## 表單與寫回

查 adapter 共用的初值、來源和提案，從 [Measure support](measure/README.md) 選工具。

## 即時圖工具

[`zcu_lab.v2.support.live`](live.py) 提供 `live_line`、`live_errorbar`、`live_scatter` 和 `live_heatmap`。工具只修改傳入 axes 上的 artists，`set` 回傳變動的 artists，不切執行緒、不 refresh、不持有 `Plots` 生命週期。顯示後用 [`@plots.on_plot_thread` 更新 artist](../../../lib/zcu_tools/plotting/README.md#原生-matplotlib-更新)；實驗內的呼叫順序見[實驗繪圖步驟](../experiment-authoring.md#圖的建立顯示與更新)，分工見 [ADR-0072〈即時圖工具與機制〉](../../../docs/adr/0072-module-boundaries.md#即時圖工具與機制)。

誤差棒缺值時可傳 NaN，點仍保留。`live_heatmap` 各欄必須共用 `ys`；若逐欄使用不同 delay grid，參考 [CPMG 的 `_count_map`](../twotone/time_domain/cpmg/core.py)。作者自行設定軸、標記和歷史線。圖形呈現邊界由 [ADR-0092](../../../docs/adr/0092-experiment-figure-presentation.md#繪圖與限制) 管轄。

## GE 診斷圖

[`zcu_lab.v2.support.singleshot.ge_diagnostic`](singleshot/ge_diagnostic.py) 從 [`GEFit`](../../../lib/zcu_tools/experiment/README.md#ge-模型診斷) 在 core 提供的 axes 上畫診斷圖：`plot_ge_fit_centers` 畫原始 IQ 與擬合中心，`plot_ge_fit_histograms` 畫三格投影 histogram，`ge_fit_summary` 產生標題裡的 readout length、SNR 與擬合品質。建圖、排版、圖名和標題由各實驗的 core 負責，見 [Single-shot GE](../singleshot/ge/core.py) 與 [Mux GE](../mux/singleshot_ge/core.py)。分工依 [ADR-0072〈實驗計算與 GUI 接線〉](../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)。

## 讀出搜尋的呈現

[`zcu_lab.v2.support.auto_search`](auto_search.py) 用同一個搜尋時刻畫分數切面、路徑和每輪分數，並從該狀態產生摘要及短標籤。`draw_auto_search` 重畫 caller 提供的 axes，建圖、軸名與圖例位置仍由各實驗負責。`initial_point` 檢查三個起點欄位是否全填且在範圍內；全空時由粗看選起點。表單的範圍與起點預設值見 [Measure domain support](measure/README.md#其他表單初值)。

## Flux 對稱點

[`zcu_lab.v2.support.flux_alignment`](flux_alignment.py) 定義 flux 譜 Analyze 的選項（Mux 多一個 Tone），並用 `choose_flux_lines` 決定 half 與 integer：對齊初值附近的對稱點，或直接採用填入的值。兩點都有才回傳位置與週期，否則附原因。它不讀校準、不畫圖。初值來自 [Measure support](measure/README.md#flux-form-defaults)，圖由各實驗的 core 畫，對齊的判斷與訊號見 [Auto Align 的訊號與判斷](../../../lib/zcu_tools/analysis/fluxdep/README.md#auto-align-的訊號與判斷)。Coupler 的兩個實驗用自己的選項，結果型別相同。

## 實驗角色與 device 操作

實驗用具名 cfg 選 driver，Device 層不解讀 qubit、flux 或 RF 角色。[`zcu_lab.v2.support.device`](device.py) 集中這些操作：`check_flux_unit` 比對 Info 的單位、不讀硬體；`set_flux` 在寫入前拒絕單位或模式不符，不換算、不切模式或自動開 output。RF 使用 `set_rf_frequency`（Hz）、`set_rf_power`（dBm）和 `set_output`，不把換算藏在 driver 呼叫中。支援的 driver、錯誤與 Stop 行為以各 helper docstring 為準；取數時的 device snapshot 見 [Device 層](../../../lib/zcu_tools/device/README.md#實驗控制與-acquisition-snapshot)。

[`zcu_lab.v2.support.flux`](flux.py) 則用 caller 提供的校準 frame 與讀值做座標投影，不查裝置。表單初值、分析初值與寫回各自選來源和讀取時點，見 [Measure support 的 flux 入口](measure/README.md#flux-form-defaults)。

自動搜尋的取數與補量見 [Twotone](../twotone/README.md#讀出自動搜尋) 和 [Chain](../chain/ro_optimize/auto/guide.md)。
