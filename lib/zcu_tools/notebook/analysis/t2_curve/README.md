**讀者：** lab-author、framework-dev。從 echo T2 與 T1 估計 flux noise 及 readout photon noise。

# T2 曲線分析

從 [T2 曲線 Notebook](../../../../../notebook_md/analysis/T2_curve.md) 開始。如缺 `params.json` 的 dispersive 設定，不做 photon probe，綜合結果的 `n_th` 為 None。T1 的物理單位與量測／模型分界見 [ADR-0071](../../../../../docs/adr/0071-coherence-units.md)；Notebook 與模擬計算分工見 [ADR-0072〈模組定位〉](../../../../../docs/adr/0072-module-boundaries.md#模組定位)。

## 準備輸入

Load 讀 `samples.csv` 的 `t1_us` 和 `t2e_us`。把有限的一維 `fluxs` 按 CSV 列順序明傳，即使 CSV 有 `flux` 欄也不讀。缺頻率、誤差或 Ramsey lifetime 用 NaN 表示。要由 record 換算，先用 [作者 flux 換算](../../../resources/record_table/README.md#作者-flux-換算)；要校正 f01，先用 [fit_tools](../fit_tools/README.md#按輸入選工具)。Load 不隱式投影或校正。

## 分階段分析

| 步驟 | 入口 |
| --- | --- |
| 1. 選真實樣本 | [`load_t2_curve_context`、`calibrate_t2_flux`、`prepare_t2_dephasing_data`](preparation.py) 按位置（不是 DataFrame label）記錄選擇，對齊整數週期與 window。缺的 observed f01 以對齊後的 model f01 補。Ramsey 資料保留自己的位置、對齊與 window 診斷，不替代 echo 資料。 |
| 2. 比較單機制 | [`analyze_flux_noise_limit`、`analyze_photon_shot_noise_limit`](workflow.py) 計算 pointwise 上限與初值。容許固定另一項機制。 |
| 3. 擬合 | [`make_t2_fit_init`、`fit_t2_curve`](workflow.py) 用實際樣本和選定機制綜合擬合，缺誤差按[權重政策](../fit_tools/README.md#按輸入選工具)處理。 |
| 4. 比較曲線 | [`build_t2_channel_curves`](workflow.py) 與 [`plot_t2_channel_analysis`](presentation.py) 畫各機制上限和 effective T2。要寫圖才叫用 [`save_t2_curve_figure`](presentation.py)。 |

互動分析用上述逐步 API 檢視各段結果。要用同一組設定一鍵重跑時，用 [`run_t2_curve_analysis(config, display_fn=None)`](workflow.py)；它依 [`T2CurveAnalysisConfig.save_figures`](models.py) 寫圖，預設開啟。

Photon-only fit 或平均容易把離開甜點位置的 flux noise 算入 photon noise。預設以 pointwise minimum 當 `n_th_init`；單機制 `n_th_fit` 保留作診斷，不直接當綜合擬合的初值。

### `fit.py` — joint pure-dephasing fit

[`fit_t2_noise_params`](fit.py) 預設擬合 `Γφ_obs = 1/T2 - 1/(2*T1)`，兩個時間都是實測。若有提供誤差，擬合會把誤差傳遞成 rate 權重。不用模型 T1 取代量測值。時間與時間誤差用 µs，Γφ 用 µs⁻¹；`domega_dflux` 用 rad/µs/Φ0。`A_phi` 用 Φ0/√Hz，echo 的 flux-noise rate 是 `sqrt(ln 2) * A_phi * |domega_dflux|`。`kappa_over_2pi_mhz` 和 `chi_over_2pi_mhz` 用 MHz，chi 是兩個讀出 pull 的完整差，不是半差。兩種 rate 的[純公式](../../../simulate/dephasing.py)由 simulate 擁有。

`T2FitParams` 中非 None 的 `A_phi`、`n_th` 才進模型。固定 `n_th` 表示保留、但不估計 photon 通道；設為 None 才移除。結果的 `correlation` 按 `free` 排序，不包含固定或停用參數。除了 optimizer 的 `success`，另查 [Jacobian 的辨識診斷](../fit_tools/README.md#identifiability-diagnostics)，才能發現弱參數或 covariance 不可用的情形。

### `base.py` — notebook plotting / common analysis helpers

[`base.py`](base.py) 可算 f01、flux-noise sensitivity 與 dispersive chi，並輸出 thermal-limit 表和圖。要區分圖上的 `2*T1` ceiling 和 fit 輸入：`calculate_t2_channel_curves` 用保存的 `T1CurveFit` 參數算模型上限；沒有 `T1CurveFit` 時，在圖的 flux 格點內插實測 T1。兩種圖上的 ceiling 都不會回頭改本次 fit 的 relaxation 扣除。函式回傳圖，Notebook 明確決定顯示和存檔。
