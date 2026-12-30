**讀者：** lab-author、framework-dev。挑選座標、樣本與權重工具，再檢查哪些擬合參數未被資料約束。

# Notebook 擬合輔助工具

[T1](../t1_curve/README.md) 和 [T2](../t2_curve/README.md) 各自定義物理機制與 residual；此目錄供應共用的資料處理、殘差權重與診斷，另提供匯出及繪圖 helper。模組分工見 [ADR-0072〈模組定位〉](../../../../../docs/adr/0072-module-boundaries.md#模組定位)。

## 按輸入選工具

| 手上的資料 | 工具 |
| --- | --- |
| Raw flux 與量得的 f01 | [`correct_flux_from_f01`](flux.py) 接受 normalized flux、GHz 的 f01 與模型參數。預測 helper `predict_f01_mhz` 則回傳 MHz，`predict_domega_dflux` 回傳 rad/µs/Φ0。 |
| 要比較同一 flux 週期的資料 | [`align_flux_to_window`](flux.py) 只加整數週期，挑離 window midpoint 最近的表示；window 須有限、遞增且寬不超過 1。 |
| 多個 JSONL record 來源 | [`merge_sample_sources`、`write_merged_samples`](sample_merge.py) 按來源串接攤平欄名的資料，可另存 CSV，不覆寫來源 JSONL。 |
| 已有 normalized-flux 圖，要附裝置單位 | [`add_device_axis`](flux_presentation.py) 加上方原生單位軸，明選 `FluxFrame`、`device_name` 和固定的其他儀器值。不自動轉 milli 單位，支持帶負號的 period。 |
| 缺測誤差或 flux 分布不均 | [`resolve_measurement_errors`、`build_flux_residual_weights`](weights.py) 決定有效誤差及逐樣本 residual multiplier。選項見[缺測誤差與 flux 權重](#缺測誤差與-flux-權重)。 |
| 正值模型參數的最小平方 | [`fit_noise`](noise_fit.py) 在 log 參數空間擬合，回傳 `NoiseFit`：參數值、標準誤、貼邊界的參數、殘差表與相關係數。T1 曲線用它。 |
| Optimizer cost、觀測數與自由參數數 | [`least_squares_cost`、`reduced_chi2_from_cost`](loss.py) 計算 cost 與 reduced χ²；flux-bin 平衡時用有資料的 bin 數當有效觀測數。 |

f01 校正選離 raw flux 最近的 periodic／mirror branch。超過最大位移（預設 0.03 Φ0）保留 raw flux，不當成校正成功。整欄 f01 缺少給 None，逐點缺少給 NaN；工具用 model f01 補值。結果的 mask 只描述本次校正。

### T1／T2 曲線的 flux 輸入

T1 直接讀樣本表的 `flux` 欄。T2 的 loader 仍要求依 CSV 列順序明傳有限的一維 normalized `fluxs`，不讀 CSV 同名欄。需要時先做[紀錄的 flux 換算](../../../resources/record_table/README.md#作者-flux-換算)，再選是否使用上面的 f01 校正。Loader 不代做換算或校正，也不推定前處理歷史。

樣本併表不算 flux、不補 legacy aliases。輸出 CSV 是分析輸入，不取代原始 Run 或快照。Record 規則見 [RecordTable 的作者 flux 換算](../../../resources/record_table/README.md#作者-flux-換算)，CSV 組合見 [Sample merge Notebook](../../../../../notebook_md/analysis/Sample_merge.md)。副軸的座標與缺裝置值規則用 [analysis〈多 device flux 座標〉](../../../analysis/README.md#多-device-flux-座標)，不重做投影。

### 缺測誤差與 flux 權重

用 `equal_flux_bin` 時，`bin_count` 和 `bin_width` 二選一。例如把 `FluxResidualWeighting(mode="equal_flux_bin", bin_count=2)` 和 flux 陣列交給 `build_flux_residual_weights`。每個樣本的 residual 乘 1/√N_bin，使用線性 least-squares loss 時每個有資料的 bin 總權重相同。這不改物理模型。

`resolve_measurement_errors` 接受同列對齊的一維量測值與誤差陣列，缺測誤差用 `NaN`。把分箱結果傳給 `flux_weights`，並指定 `MeasurementErrorPolicy(nan_policy="bin_median")`。先用同一 flux bin 的有限誤差中位數，沒有才用全域中位數。整欄都沒有有限誤差時，依序嘗試 `fallback_error` 和有限正誤差下限的中位數，兩者都不可用就拋 `ValueError`。

各曲線如何使用誤差，見 [`fit_t1`](../t1_curve/analysis.py)和 [T2 分階段分析](../t2_curve/README.md#分階段分析)。

### Identifiability diagnostics

[`calculate_fit_correlation`、`FitCorrelation`](identifiability.py) 用 column-normalized Jacobian 判秩，回傳按自由參數順序排列的 natural-log covariance、correlation、rank 與條件數。零欄或被截掉方向上的參數，variance 為 inf、correlation 列與欄為 NaN；小但獨立的非零欄仍可有有限、很大的 variance。秩不足的條件數為 inf。Jacobian 或 cost 非有限時沒有矩陣。T1／T2 fit 回報這些不可估的自由參數 stderr 為 inf，不視為「沒發現弱參數」。Covariance 用 optimizer-cost reduced χ² 縮放，correlation 不因 cost 為 0 就失去相關資訊。

`find_weak_parameters` 以 |correlation| > 0.95 或 σ(ln p) > 1 標記弱參數。σ(ln p) 為 inf 表示資料不約束此參數。用 [`plot_fit_correlation`、`make_weak_parameter_table`](identifiability_presentation.py) 查熱圖與原因；沒有矩陣時不畫熱圖，表為空。不要把空表解讀成擬合有辨識力。

## 熱衰減鏈

[`effective_temperature.calculate_thermal_chain`](effective_temperature.py) 接受 Hz 頻率陣列及一串被動 `ThermalAttenuatorStage`（實體溫度 K、衰減 dB），估算 output-referred PSD、等效 photon number 與等效溫度。只看單頻可用 `evaluate_thermal_chain_at_frequency`，不需從圖內插再反解。[`plot_thermal_chain_psd` 與 `plot_effective_temperature_vs_frequency`](effective_temperature.py) 回傳圖和 axes，caller 決定頻率範圍及存檔。PSD 圖的各溫區曲線是 raw source PSD；只有黑色 Effective 曲線是經下游衰減後的總輸出。
