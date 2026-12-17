**讀者：** lab-author、framework-dev。擬合 fluxonium 的 T1 對 flux 曲線，並判斷損耗參數是否可保存。

# T1 曲線分析

[T1 曲線 Notebook](../../../../../notebook_md/analysis/T1_curve.md) 依步驟讀取樣本、比較單機制損耗及執行綜合擬合。物理單位、pair／manifold 的使用分界及 Purcell 定義見 [ADR-0071](../../../../../docs/adr/0071-coherence-units.md)。

## 準備輸入

`load_t1_curve_context` 讀 `samples.csv` 中的 `t1_us`；`freq_mhz` 與 `t1_err_us` 可缺。另外明傳[依 CSV 列對齊的 `fluxs`](../fit_tools/README.md#t1t2-曲線的-flux-輸入)。模型參數是 `(EJ, EC, EL)`，單位 GHz；需裝置副軸時另用 [`add_device_axis`](../fit_tools/flux_presentation.py)。

Load 不會自動排除[Readout-chain T1 保存樣本](../../../../../zcu_lab/v2/readout_chain_t1/guide.md#next-step)時只有單側 95% 上限診斷的列。這類列的 `t1_us` 仍是點估計，`t1_upper95_us` 另存上限。若不採用這類點，先篩掉 `t1_upper95_us` 有值的列，再對 flux 陣列用同一 mask。缺誤差仍可保留樣本，按[誤差政策](../fit_tools/README.md#按輸入選工具)處理。

## 分階段分析

| 步驟 | 入口與檢查 |
| --- | --- |
| 1. 選 fit 取樣 | [`load_t1_curve_context`、`calibrate_t1_flux`、`prepare_t1_curve_data`](preparation.py) 對齊整數週期、選 window、將 T1 與誤差轉為 ns。缺 observed f01 時用對齊位置的 model f01。用 [`plot_t1_flux_calibration`](presentation.py) 檢查 flux 與 f01。 |
| 2. 設定額外 Purcell 損耗 | [`load_t1_purcell_params`、`estimate_purcell_Temp_upper_bound`](purcell.py) 讀 dispersive 的 `bare_rf/g`（GHz），另明填正有限的 `kappa_ghz`，是 linewidth κ/(2π)。`0.001` 表示 1 MHz，不是 decay rate κ。可指定正的 Purcell bath 溫度（K），否則沿用 qubit 溫度。 |
| 3. 比較單機制 | [`analyze_t1_mechanism_limit`](probes.py) 或 capacitive、inductive、quasiparticle 具名 wrapper 做 pointwise 反解，回傳初值建議及診斷；若傳 Purcell，先在 rate domain 扣除。操作 window 的 `omega_range` 用 rad/ns，溫度範圍用 K。 |
| 4. 綜合擬合 | [`make_t1_fit_init`、`make_t1_fit_bounds`、`fit_t1_curve`](workflow.py) 組初值、bounds 和 active／fixed 機制。若已選 Purcell，綜合擬合及 channel curves 都帶同一設定。 |
| 5. 檢視和保存 | [`build_t1_channel_curves`](workflow.py) 和 [`plot_t1_channel_analysis`](presentation.py) 比較 effective T1、各機制和次模診斷。Channel curves 的時間欄位用 ns，繪圖時才按標籤轉換。呼叫 `write_t1_curve_fit` 才寫 `params.json`，保存擬合參數、誤差與設定，不把 sample/residual/曲線陣列寫入。 |

`estimate_purcell_Temp_upper_bound` 要求每個採用的點都滿足 `T1_Purcell ≥ T1_observed`，由此只能推估溫度上限。Fit 與圖用雙向 0↔1 thermal average 的總率，非指定單向 escape lifetime，不把這兩態模型當成包含高態 leakage 的完整估計。底層 [Purcell 模型與 κ 的轉換](../../../../../docs/adr/0071-coherence-units.md#purcell-的-linewidth-與雙向時間)有適用條件。[`clear_t1_purcell_cache`](purcell.py) 可釋放或強制重算 sweep。

## 綜合擬合的輸入與診斷

[`fit_t1_noise_params`、`T1FitParams`](t1_curve_fit.py) 也可直接從腳本呼叫。明填一種或多種正的 `Q_cap`、`Q_ind`、`x_qp` 和 `Temp`（K）；省略的機制不進模型，`fixed` 則保留該通道並固定於初值。Flux 用 normalized flux，T1 與誤差用 ns，外加的 relaxation callback 回傳 ns⁻¹。預設用 log T1 residual；可傳 [`MeasurementErrorPolicy` 和 `FluxResidualWeighting`](../fit_tools/README.md#按輸入選工具)。

若提供 `fixed_temperatures`，每個 fit 點須有同序正有限的 K 值。Intrinsic model 用此溫度陣列；fit 仍將 `init.Temp` 留給額外 rate callback，不表示陣列平均。[溫度依賴的 T1 Notebook](../../../../../notebook_md/analysis/T1_curve_dynamicT.md) 示範由 f01 指派溫度與獨立的 Purcell 溫度。

`success=True` 只表示 optimizer 終止。還要檢查 residual、`reduced_chi2`、bounds、stderr 及 [辨識診斷](../fit_tools/README.md#identifiability-diagnostics)。固定參數的 stderr 為 0，代表未估計；未啟用則為 `None`。診斷表與曲線留在 Notebook 輸出，不寫入 `params.json`。

## Manifold forward 與非單指數診斷

[`predict_manifold_t1`](forward.py) 用 0↔1 π pulse 交換 Gibbs 布居，以 `1-p0(t)` 的最大**帶符號**振幅模態的衰減率倒數定義 T1，不在量測 delay 窗內另擬單指數。[ADR-0071〈Pair lifetime 與 manifold model T1〉](../../../../../docs/adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1) 說明為何不提供 pair forward。Combined intrinsic curve 先加各通道的 directional rates、再選模，不能把逐機制曲線的倒數相加重建；Purcell 等額外通道在選模後加 rate，不改 intrinsic 次模佔比。

`secondary_fractions` 回傳帶符號的 `a2/(a1+a2)`，不取絕對值或裁切；只有一個模時是 0。點的次模佔比嚴格大於 `secondary_threshold`（預設 0.1）才標為 non-single-exponential，不表示該點自動從 fit 排除。Pointwise table 保留原佔比；空模態不是零時間，會報錯。

Pointwise Q 是 pair 反解，須與 Γ12/Γ10（1→2 相對 1→0 的 directional rate ratio）一起判讀，不能當作 manifold fit 的觀測參數。`Q_qp = 1/x_qp`，將它當成 x_qp 會反轉尺度。20 mK 仍不能保證全 flux 範圍等價。[低溫比較原紀錄](https://github.com/Axelisme/Qubit-measure/blob/45602762ada924dd1fa8b36c7e64d8218a3bd549/lib/zcu_tools/notebook/analysis/t1_curve/README.md#manifold-forward-與非單指數診斷)以次模佔比與 Γ12/Γ10 均低於 1% 選固定子集來核對曲線，不以曲線誤差小於 1% 證明三個 loss 參數等價。

## 既有 fit 的單位審核

若用了外乘 2π 的 forward T1 或缺少 rate 轉換的 pointwise spectrum，先核對產生 fit 的 helper 或重擬；兩個偏差可能抵消，吻合曲線也不能證明單位對。[ADR-0071〈共用單位契約〉](../../../../../docs/adr/0071-coherence-units.md#共用單位契約)說明如何辨認有問題的比例與為何不批次遷移既有結果。這不改 measured T1。

| Pointwise 工具 | 操作子與注意事項 |
| --- | --- |
| [`Qcap`](Qcap.py) | 電荷矩陣元，`Q_cap = T1 × dipole`。 |
| [`Qind`](Qind.py) | 相位矩陣元，`Q_ind = T1 × dipole`。 |
| [`Qqp`](Qqp.py) | 用 `calc_qp_oper` 求 `sin(φ/2)` 矩陣元。Flux 在 Hamiltonian 的 cosine 項，此工具做 `φ → φ + 2π·flux` 平移；不能直接拿電荷或相位矩陣元代用。 |

[`base.py`](base.py) 的 `plot_t1_with_sample` 把 noise options 交給 fast coherence helper。Fast 路徑固定 `total=True`，不支援參數會報錯，不靜默忽略。需要 directional lifetime 時選用[適用的 coherence helper](../../../simulate/fluxonium/README.md#coherence--t1-與-purcell)。
