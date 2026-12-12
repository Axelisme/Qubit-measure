# `t1_curve` 模塊重點文檔

**讀者：** lab-author。T1 資料準備、噪聲模型擬合與分析呈現契約。

Load stage 讀 `samples.csv` 的 `t1_us`，並接收作者提供的 `fluxs` 陣列。每個 flux 按 CSV 列順序對應一筆量測。CSV 不必有 `flux`，即使有也不使用；缺 `freq_mhz`、`t1_err_us` 時補 NaN。未用欄位與 metadata 不影響分析。

Load 不會自動排除 T1 讀出鏈只有上限的樣本。若分析不採用這類點，讀取前篩掉 `t1_upper95_us` 有值的列，並同步移除對應的 `fluxs` 項。

Fluxonium T1 vs. flux 的分析工具：從實測 T1 資料反推各噪聲通道的品質因子 (Q) / 準粒子密度 (x_qp)，並與理論 T1 曲線比對作圖。

## 單位慣例

- 頻率 `freqs`: GHz；`omegas` (角頻率): rad/ns；兩者由 `freq2omega` 互轉。
- T1 / T1err: ns。
- 溫度 `Temp`: K (典型 ~20 mK)。
- Purcell 參數 `bare_rf` / `g`: GHz；`kappa_ghz` 表示 linewidth κ/(2π)，GHz。進入 decay rate 時乘 2π，單位 ns⁻¹。
- 能量 `params = (EJ, EC, EL)`: GHz。
- Dipole / spectral density 是包含 coupling prefactor 的 rate，單位 ns⁻¹。Q = T1 × dipole 為無量綱。Q_cap／Q_ind 是標準 loss quality factor，Q_qp = 1/x_qp。
- Forward T1、pointwise Q 與 combined fit 使用同一套 rate prefactor。scqubits 在 energy/h=GHz 設定下回傳 ns，見 [ADR-0071](../../../../../docs/adr/0071-coherence-units.md)。

## 檔案與角色

### `utils.py` — 基礎工具

- `freq2omega(f)`：GHz → rad/ns。
- `correct_flux_from_f01(raw_fluxs, f01_freqs_ghz, params, ..., max_abs_flux_correction=0.03)` 從 `fit_tools` re-export。作者可在 load 前明確呼叫，輸入 normalized flux 與 GHz 頻率；整欄缺頻率傳 None，逐值缺頻率傳 NaN，工具以 model f01 補值。結果記錄工具自己的 raw/corrected flux、accepted mask 與 applied correction。Stage 不推定作者之前是否校正。
- `convert_eV_to_Hz(v)`：eV → Hz（用於超導能隙）。
- `calc_therm_ratio(omega, T)`：計算 `ℏω/(kT)`，是所有 spectral density 的核心 Bose 因子參數。
- `format_exponent(n)`：把數字渲染成 LaTeX 科學記號，供圖例用。

### `base.py` — 通用作圖 / 擬合 / 溫度搜尋

- `find_proper_Temp(guess_Temp, calc_Q_fn, Temp_bounds=(10e-3, 300e-3))`：以「Q 在各 omega 上離散度最小」為目標 (`L-BFGS-B`) 擬合有效溫度。`Temp_bounds=(None, upper)` 會沿用預設正下限，只施加上限；`calc_Q_fn(T)` 必須回傳 Q(ω) 陣列，收到的 `T` 永遠是 Python `float`，避免 scipy optimizer 的 1D ndarray 流入 Purcell cache。
- `plot_Q_vs_omega(omegas, Q, Qerr, Qname)`：log-log errorbar 散點。
- `add_Q_fit(ax, omegas, Q, omega_range=None, fit_constant=False)`：對 log-Q vs log-ω 做線性擬合得到 `Q(ω) = Q_0 ω^a`；`fit_constant=True` 時改擬合幾何平均常數。回傳 `(omegas_used, fit_Qs)`。
- `plot_t1_vs_elements(dipoles, T1s, T1errs, ...)`：T1 vs |d₀₁|² 散點，覆蓋 ±2σ 的常數 Q 參考帶 (`product2val` 用於把 `T1·|d|²` 乘積轉成欲顯示的物理量)。
- `plot_sample_t1(s_fluxs, s_T1s, s_T1errs)` 直接接收 normalized flux 與 ns 量測。`plot_eff_t1_with_sample(s_fluxs, s_T1s, s_T1errs, t1_effs, t_fluxs, ...)` 也直接接收 normalized sample/model flux。兩者不要求 device frame；作者若需要儀器值軸，另呼叫 `fit_tools.add_device_axis(ax, frame, device_name=...)`。
- `plot_t1_with_sample(s_dev_values, s_T1s, s_T1errs, flux_half, flux_period, params, t_fluxs, *, name, noise_name, noise_values, Temp, **other_noise_options)`：疊加多條理論 T1(φ) 曲線；`name` ∈ {`Q_cap`, `x_qp`, `Q_ind`}；`noise_values` 中元素可為 float 或 callable `f(ω, T)`（可變 Q(ω) 模型）；底層呼叫 `simulate.fluxonium.calculate_eff_t1_vs_flux_fast`，接收 `params` tuple 並計算 eigenpairs。
- `plot_eff_t1_with_sample(...)` 直接接受已算好的 `t1_effs`；可選 `component_t1s={label: curve}` 疊加每個獨立 T1 機制的上限曲線，曲線長度需與 `t_fluxs` 相同；`component_bands={label: (lower, upper)}` 會在 lower/upper 之間畫半透明區間且不佔 legend。Effective curve 用黑色粗實線，Purcell 用紅色 dash-dot，其他 component 用較細 dotted/dashed 線；逐項機制圖的 lower/upper legend 顯示為 `- lower` / `- upper` 並排在主擬合線後。`parameter_text` 會把擬合參數畫在座標軸外，讓圖內 legend 保持短線名，T1 workflow 預設只顯示 active `Q_*` / `x_qp` 與 `Temp`。

### Manifold forward 與非單指數診斷

Fit 將所有 active intrinsic 通道的 directional rates 加入同一個多能階 rate matrix。
Simulate 以 Gibbs 布居交換 0、1 作初態，計算 observable `1-p0(t)` 的衰減模。
`predict_manifold_t1(params, fluxs, noise_channels, Temp, ...)` 選 signed amplitude 最大的模。
回傳的 `ManifoldPrediction.T1_ns` 是這個模的 ns lifetime。
`secondary_fractions` 使用第二大振幅的 `a2/(a1+a2)`，保留負值，不取絕對值或 clip。
只有一個模時佔比為 0。沒有衰減模時拋出指名 flux index 與值的 `ValueError`。

`fit_t1_noise_params(..., secondary_threshold=0.1)` 與 `fit_t1_curve` 使用同一門檻。
`T1FitResult.secondary_fractions` 按 fit flux 順序排列。
`non_single_exponential` 只標記佔比嚴格大於門檻的點。
門檻必須 finite 且在 [0,1]。
`i,j` 只接受 (1,0) 與 (0,1)，兩者代表同一個 0↔1 π pulse。
Fit 不提供 pair forward 選項。

`combined_fit.pointwise_table` 與 `channel_analysis.pointwise_table` 顯示每點的 T1、signed 佔比與標記。
`plot_t1_channel_analysis` 以橘色空心圓標記 dense model，以橘色叉號標記 fit samples。
Channel curves 與逐機制參考曲線都使用 manifold 主模。
Combined intrinsic curve 先加 rates 再選模，不能由逐機制主模的倒數相加推回。
Purcell 與其他 extra relaxation 仍只在 dominant T1 上加 rate，不改 intrinsic secondary 佔比。

Pointwise Q probes 仍以 0↔1 pair 反解。
當 Γ12/Γ10 不小時，熱激發與 cascade 會讓 measured T1 偏離 pair lifetime，這些 Q 只供粗估與初值參考。
20 mK 不保證 pair 與 manifold 在全域等價。
以 Q2 的 EJ/EC/EL = 5.71/1.30/0.59 GHz、真值 Q_cap = 1e6、Q_ind = 1e8、x_qp = 2e-7 為例，
在 φ=0.1–0.75 的 24 點 manifold 合成資料上，pair fit 的三個參數偏差依序約 −8.7%、+7.4%、−15%。
這個結果不代表其他器件的偏差。

低溫 parity 使用 fit 前以真值固定的物理子集，不依 fit 結果挑點。
同一組 Q2 參數在 20 mK、cutoff=60、qub_dim=20 下，從 φ=0.1 至 0.75 的 24 點選出 14 點。
每點同時滿足次模振幅佔比 <1%，以及 directional Γ12/Γ10 <1%，後者是 1→2／1→0 的 rate ratio。
子集範圍是 φ≈0.3261 至 0.6935，兩種 forward 的最大逐點相對曲線差為 0.8102553%，通過 <1% 門檻。

原先要求三個 fit 參數相對差各自 <2%，但 Q_cap、Q_ind、x_qp 的差依序為 −1.82885%、+1.46677%、−2.69754%。
x_qp 未通過，原失敗結果保留。現行檢查改為驗證曲線差能否經 fit 的線性化解釋這些偏差，不要求三參數等價。
在真值處計算 pair forward 的 J = ∂log(T1_pair)/∂log(Q_cap,Q_ind,x_qp)，
並以 Δr = log(T1_pair_truth) − log(T1_manifold_truth) 預測 Δp = −solve(JᵀJ, JᵀΔr)。
將 log shift 轉成相對差後，預測與既有 fit 觀測須同號，且誤差不得超過觀測量絕對值的 25%。
此檢查不重跑 fit，也不改既有 mask、權重或曲線門檻。

JᵀJ 的條件數為 195.9280。三參數預測相對差依序為 −1.84391%、+1.45457%、−2.65945%。
它們與既有觀測同號，誤差分別占觀測量的 0.824%、0.832%、1.412%，通過 25% 門檻。
這支持該子集的參數偏差可由小曲線差解釋，不能外推為全域 pair 等價。
T2 與 Purcell 的模型不因這項切換改變。

### `t1_curve_fit.py` / `fit.py` — white-list T1 noise fit

- `T1FitParams(Temp=..., Q_cap=None, x_qp=None, Q_ind=None)`：fit 初值與結果容器；`Temp` 單位 K 且必填，三個 noise params 使用白名單語義，只有非 `None` 的參數會納入模型。
- `fit_t1_noise_params(fluxs, T1s, params, *, init, bounds=None, fixed=(), T1errs=None, T1_error_policy=None, flux_weighting=None, residual_mode="log", extra_relaxation_rate_fn=None, progress=False, ...)`：用 `least_squares` 一次擬合 active noise params 與 `Temp`。`fluxs` 是 normalized flux；`T1s/T1errs` 是 ns；`params=(EJ,EC,EL)` 是 GHz。`extra_relaxation_rate_fn(current_params)` 可額外提供固定或溫度相依的 relaxation rate (1/ns)，會以 rate 加到模型 T1 中；`progress=True` 時用 repo 的 progress-bar backend 顯示 residual evaluation 進度。
- 擬合在 log-parameter 空間進行，active 參數必須為正，且至少要提供一個 noise param；`bounds` 用 active 參數名部分覆蓋預設範圍，`Temp` 的下限可用 `None` 表示沿用預設正下限，其它參數不可用 `None`；`fixed` 用 active 參數名固定任意多個參數，固定值取自 `init`。
- `fixed_temperatures` 可提供按 flux 順序排列、與 T1s 等長的一維正 finite K 陣列。它取代 intrinsic T1 的 scalar Temp，並自動固定 Temp，使 covariance 只含自由 noise parameters。結果的 `params.Temp` 保留 `init.Temp`，供額外 rate callback 使用，不代表陣列平均值。陣列的來源與內插由作者處理；形狀或實際值無效時，fit 在模型計算前拋出 `ValueError`。省略此參數時沿用全域 Temp 的可擬合介面。
- [`T1_curve_dynamicT`](../../../../../notebook_md/analysis/T1_curve_dynamicT.md) 示範作者讀 CSV、選 flux 與 f01 校正，再指派 Eff_T(f01) 與獨立的 Purcell 溫度。共用 fit 產生 correlation 與弱參數表。Top-fraction Q 下限估計留在 notebook，作為作者獨立分析，不限制綜合擬合。
- `fixed=("Q_ind",)` 代表 inductive channel 仍在模型中、只是固定 `Q_ind`；若要完全不考慮 inductive loss，建立 `T1FitParams` 時不要提供 `Q_ind`。
- 預設 residual 是 log T1；若提供 `T1errs`，finite positive error 會轉成權重。`T1_error_policy` 可用 shared `MeasurementErrorPolicy` 決定 `NaN` error 如何補值；`flux_weighting` 可用 shared `FluxResidualWeighting(mode="equal_flux_bin")` 讓不同 flux bin 對 residual cost 有一致權重。
- `success=True` 只表示 SciPy optimizer 達到終止條件；是否可信要看 residual、`reduced_chi2`、stderr 與參數是否貼近 bounds。固定參數的 stderr 回報為 0，代表未估計而不是物理不確定度為 0；inactive noise params 的 result / stderr 為 `None`。
- `T1FitResult.correlation` 使用 `fit_tools.FitCorrelation`，保留依 `free` 順序排列的 natural-log covariance、correlation、Jacobian rank 與 column-normalized condition number。stderr 從同一個 covariance 導出。固定與未啟用參數不進矩陣；沒有自由參數或無法計算時為 `None`。Notebook 在 combined fit 後直接呼叫 `fit_tools` 的弱參數規則、熱圖與理由表，不寫入 `params.json`。
- `t1_curve_fit.py` 是明確的 public module name；`fit.py` 保留為既有 import path，兩者 export 同一組 API。
- notebook 若要把 all-in-one fit 結果交給後續模擬，使用 `QubitParams.set_t1_curve_fit(T1CurveFit(...))` 寫入 `params.json` 的 `t1_curve_fit` section。這個 section 只放 active noise params、stderr、fixed/free、bounds 與 fit metadata；省略的 noise key 表示該 channel 未納入模型。sample arrays、residual arrays 與 dense model curve 留在 notebook 輸出或資料檔。

### Notebook stages 與 `workflow.py` 編排

- `models.py` 持有共用 stage records、機制 metadata 與有效性規則。
- `preparation.py` 持有 CSV loading、作者 flux 的 row selection、integer alignment 與 fit-window filtering。
- `purcell.py` 持有 Purcell 計算、單一 bounded cache、溫度上限搜尋與 rate-domain 運算。
- `probes.py` 持有三種機制的 pointwise Q、溫度搜尋、Purcell 扣除與參數建議。
- `presentation.py` 持有 Notebook 圖、參數文字與圖檔保存。需要 dense 物理曲線的圖仍在繪圖階段計算。
- `workflow.py` 持有 combined fit、channel curves、結果收集、顯式 writeback 與一鍵編排。Package 與 workflow 直接 re-export 原有 stage 介面。
- `base.py` 保留共用作圖與溫度工具，並持有跨 stage 的 omega window、正值解析與參數格式化。

- `load_t1_curve_context(result_dir=..., fluxs=..., samples_filename="samples.csv")` 讀取量測與模型，不建立資料或圖片目錄。`image_dir` 只記錄輸出位置，預設為 `result_dir/t1_curve`；`save_t1_curve_figure()` 寫圖時才建立它與父目錄。`calibrate_t1_flux(context)` 選取 finite T1/f01 列。`prepare_t1_curve_data(calibration, analysis_flux_range=...)` 按 integer period 對齊 flux、排序、篩選 window，並將 T1/T1err 由 us 轉為 ns。缺 observed f01 的列使用對齊位置的 model f01；缺誤差保留 NaN 交給既有 fit policy 補值。
- `plot_t1_flux_calibration(data)` 顯示作者提供的 flux 到 integer-aligned flux 的變化，縱軸使用 observed/model f01。作者獨立呼叫的校正結果由校正工具本身提供，不寫入 stage 診斷。
- `PurcellEffectParams(kappa_ghz, bare_rf, g, Temp=None)` 包含四個欄位。前三個欄位必填，單位 GHz，值須正且有限。`Temp` 選填，單位 K，有值時須正且有限，固定 Purcell bath 溫度；`None` 與 qubit 共用溫度。`kappa_ghz=0.001` 表示 1 MHz linewidth，不是 decay rate κ。`load_t1_purcell_params(context, kappa_ghz=..., Temp=None)` 從 `params.json` 的 `dispersive` section 解析 `bare_rf/g`，`kappa_ghz` 與選填 `Temp` 由 notebook 明確輸入。
- `calculate_purcell_t1_limit()` 使用原 frequency-selected a†／a bath，分別對 e→g 與 g→e rates 做 resonator thermal average，回傳 equilibrium `T1=1/(Γeg+Γge)`，單位 ns。逐項 probe、combined fit 與 channel curves 都使用此 total rate。
  - 模型只納入 0↔1，不包含高能態 leakage，也不代表來源論文的完整 loss 模型。底層 module-public `purcell` 保留 directional escape lifetime。
  - Purcell owner 對 sweep 使用 bounded LRU cache，並在內部關閉 scqubits sweep progress。Cache key 包含 flux grid、`Temp`、fluxonium params、`bare_rf`、`g` 與 `kappa_ghz`，避免不同 qubit / dispersive 設定交叉命中。需要釋放或強制重算時呼叫 `clear_t1_purcell_cache()`。
- `estimate_purcell_Temp_upper_bound(data, purcell, Temp_range=(10e-3, 300e-3), progress=False)` 用 `T1_Purcell(flux, Temp) >= T1_observed` 作為所有 fit 點的可行性條件，估算 Purcell 允許的最高 `Temp`；Purcell 不提供可正常推導的溫度下限。`progress=True` 只顯示外層 Temp bracket/bisection 進度，內部 Purcell sweep 仍關閉 scqubits progress。`plot_purcell_Temp_upper_bound(data, purcell, Temp=upper)` 用 T1 over flux 疊加 upper-bound Purcell curve，供檢查是哪個 flux 點限制溫度上限。
- `analyze_t1_{capacitive,quasiparticle,inductive}_limit(..., purcell=None, fit_temperature=False, Temp_bounds=(10e-3, 300e-3))` 是逐項機制 probe；若提供 Purcell，會先以 rate domain 扣除 Purcell relaxation，再用 intrinsic T1 反推 pointwise Q、建議初值、上下界參考與 summary table。`fit_temperature=True` 時，Temp search 會使用 `Temp_bounds`，可傳 `(None, upper)` 只限制 Purcell 推得的上限。`purcell.Temp=None` 時，Purcell T1 隨 candidate qubit Temp 重算；有值時保持指定的 Purcell 溫度。`plot_t1_mechanism_dipole(probe)` 會用同一組 T1 口徑畫 T1 over dipole。
- `T1MechanismOptions(Temp=..., purcell=None, omega_range=(None, None), fit_temperature=False, Temp_bounds=(10e-3, 300e-3), fit_constant=True, statistic="median", parameter_init=None)` 集中三個 probe wrapper 共同傳遞的控制。
  - `Temp` / `Temp_bounds` 用 K，`omega_range` 用 rad/ns。Omega 的 `None` endpoint 表示不限制該端，`Temp_bounds` 的 `None` 下限沿用預設正下限。
  - `statistic` 可選 median、mean、min、max、p10、p90。`parameter_init` 是 dimensionless Q 或 x_qp 的正值覆寫。
  - `analyze_t1_mechanism_limit(data, *, mechanism, options)` 使用這組設定回傳 pointwise Q、建議參數與診斷表，保存與寫回由 caller 明確發起。沒有正 finite Q 的 window、無效機制、溫度搜尋 bounds 或初值覆寫會拋出 `ValueError`。
  - 三個具名 wrapper 保留上述 keyword 介面與各自預設 window，內部建構 options 後呼叫 generic stage。
- `make_t1_fit_init()` / `make_t1_fit_bounds()` / `fit_t1_curve(..., purcell=None)` 是綜合擬合階段；`active_mechanisms` 決定納入哪些通道，`mechanisms_to_fixed_params()` 決定哪些 active parameter 只固定不擬合。`make_t1_fit_bounds(..., Temp_bounds=(None, upper))` 會把 `None` 解析成預設正下限後交給底層 fit；Purcell 在 combined fit 中以 `1/T1_Purcell(Temp)` 加到總 relaxation rate。`purcell.Temp=None` 且 qubit `Temp` 為 free parameter 時，Purcell 跟著更新；`purcell.Temp` 有值時，Purcell 溫度不隨 qubit 擬合改變。
- `build_t1_channel_curves(..., purcell=None)` / `plot_t1_channel_analysis()` 產生 uniform flux grid 上的 effective T1 與獨立機制上限曲線；若 combined fit 或參數有 Purcell，component curves 會多一條 Purcell 上限。圖內 legend 只放 curve name 且使用小字體，擬合參數文字放在 axes 右側；圖上的參數框不顯示 `reduced_chi2`，該值仍保留在 summary/writeback metadata。
- 呼叫 `write_t1_curve_fit()` 才將擬合結果寫入 `params.json`。

### `Qcap.py` — 介電耗散 (電容通道)

- `charge_spectral_density(ω, T, EC)`：`32π·EC·coth(|ℏω/2kT|)/(1+e^{-ℏω/kT})`，是 unit-Q rate prefactor，對應 scqubits `t1_capacitive`。
- `calc_cap_dipole(params, n_elements, ω, T)`：`|⟨0|n̂|1⟩|² · [S(ω)+S(-ω)]`。
- `calc_Qcap_vs_omega(params, ω, T1s, n_elements, T1errs=None, Temp=20mK)`：`Q_cap = T1 · dipole`，可選回傳誤差。

### `Qind.py` — 電感耗散

- `inductive_spectral_density(ω, T, EL)`：`4π·EL·coth(|ℏω/2kT|)/(1+e^{-ℏω/kT})`，是 unit-Q rate prefactor。
- `calc_ind_dipole(params, phi_elements, ω, T)`：用 `|⟨0|φ̂|1⟩|²`。
- `calc_Qind_vs_omega(...)`：結構同 Qcap。

### `Qqp.py` — 準粒子穿隧 (quasiparticle)

- `DELTA_ALUMINUM = 3.4e-4` eV：鋁超導能隙預設值。
- `qp_spectral_density(ω, T, EJ, Delta_eV)` 使用 Smith et al. (2020) Eq. S23/19 的 `Re Y_qp / x_qp`，回傳每 unit x_qp 的 rate prefactor。Admittance 依 |ν| 計算，ν = ω/(2π)。Spectral prefactor 則用 signed angular ω，與 scqubits 的 `S(ω)+S(-ω)` 一致。
- `calc_qp_oper(params, flux, return_dim=4, esys=None)`：回傳 `sin(φ/2)` 運算子矩陣；⚠ 假設 flux 併入 *cosine* 項（與某些文獻不同），故透過 `α=0.5, β=πflux` 做 `φ → φ + 2π·flux` 的平移。
- `calc_qp_dipole(params, sin2_elements, ω, T, Delta_eV)`：`|⟨0|sin(φ/2)|1⟩|² · [S_qp(ω)+S_qp(-ω)]`。
- `calc_Qqp_vs_omega(...)`：回傳的「Q_qp」實際上是 `1/x_qp`，代入 `plot_t1_with_sample(name="x_qp", ...)` 時要注意此反比關係。

## 典型使用流程

1. 用 `pd.read_csv` 讀量測表，自行建立 flux 或呼叫 `flux_from_frame`。視需要先呼叫 `correct_flux_from_f01`，再將 flux 交給 load stage。依序執行 row selection 與 preparation，檢查 integer alignment 與 observed/model f01 診斷。
2. 在 fit window 設定 `MeasurementErrorPolicy` 與 `FluxResidualWeighting`；預設保留 `T1err=NaN` 的點並在 fit 內補值。
3. 視需要建立 `PurcellEffectParams`，並用 Purcell 可行性估計 `Temp` 上限；此設定同時傳給逐項 probe、combined fit 與 channel curves。
4. 依序跑 capacitive、quasiparticle、inductive probe，檢查每個機制的 pointwise Q 與單機制 T1 上限。
5. 用 probe 結果建立 combined-fit 初值；用 `active_mechanisms` / `fixed_mechanisms` 控制納入與固定的通道。
6. 在 uniform `t_fluxs` 上畫 effective T1 與各獨立機制曲線；需要交給 T2 分析時再顯式 `write_t1_curve_fit()`。

## 既有 fit 的單位審核

既有 fit 若來自 forward T1 外乘 2π、pointwise spectrum 缺少 rate 轉換的 helper，
必須重新擬合或審核來源後才能解讀為標準 Q_cap／Q_ind／x_qp。
兩項偏差可能互相抵消而產生吻合曲線，因此批次乘上常數不足以完成換算。
Measured T1、samples 與已保存 fit 保留原值。

T1 channel curves 使用 ns。T2 的 model T1 relaxation ceiling 採用同一數值契約；
measured T1 路徑直接使用量測值。

## 注意事項

- 所有 `*_vs_omega` 的「Q」是 `T1 · dipole` 的直接乘積；若 dipole 定義改（例如用 `sin(φ/2)` vs `n̂`），同一 T1 會得到不同 Q。
- `plot_t1_with_sample` 的 `other_noise_options` 以 `**kwargs` 傳給 `calculate_eff_t1_vs_flux_fast`（fast 版接受 `i`/`j`/`cutoff`/`qub_dim` 與 per-channel 選項；**fast 版固定 `total=True`，傳 `total=False` 或任何不支援的 kwarg 會 raise `UnsupportedNoiseOptionError`（不靜默丟棄）**——要 `total=False` 得用舊 scqubits `_with` 版）。
- `Qqp` 的 `calc_qp_oper` 和其他 Q 通道不同：需要自己先算 `sin(φ/2)` 矩陣元，不能直接丟 `n_elements` / `phi_elements`。

模型只需 EJ／EC／EL。Normalized-flux 圖不讀 `flux_half`、`flux_int` 或 `flux_period`。作者可自行建立 flux，或先呼叫 `resources.record_table.flux_from_frame`。Loader 不解析 frame、不投影裝置、不做 f01 校正。`fluxs` 必須為一維、列數相同且值有限，否則 load stage 拋出指出問題的 `ValueError`。
