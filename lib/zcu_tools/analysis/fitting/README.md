# zcu_tools.analysis.fitting

**Last updated:** 2026-12-04，Two poles 取樣 aliases 與直達路徑判定

**讀者：** lab-author。擬合模型、數值輸入、結果與失敗契約速查。

`singleshot_rabi` 提供 raw-IQ sweep 的 pooled PCA、joint population fitting 與 circle-classification calibration。`fit_rabi_joint` 接收純數值，回傳完整 `RabiJointFitResult`，包含 physical parameters、population arrays 與 optimizer diagnostics。Cfg 讀取與繪圖由實驗 caller 負責。Pulse length 與 gain 使用相同 coordinate 契約，gain caller 明確關閉 decay。

Caller 畫完圖後可用 `summarize_rabi_joint_fit(result)` 產生 `RabiJointFitSummary`。摘要保留擬合值、pre-pulse populations、confusion matrix 與分類校準。`RabiBackendSummary` 保留 parameter_names、values、std、valid 與 nll；std 為完整 covariance 對角線的平方根。摘要複製固定大小陣列，不保留逐點 populations、projection 或完整 covariance，也不重跑 fitter。完整數值結果仍可供局部畫圖與 covariance 計算使用。

## Phase regressions

[`phase_slopes.fit_phase_slopes(n, quadratures, variances, acquired_shots)`](phase_slopes.py)
fits X/Y observations from independent groups with a shared slope per channel and
coordinate slice. It delegates optimization and residual-scaled covariance to
`shared`. Each group must independently resolve the integer-axis gcd alias.
`PhaseSlopeFit` owns slopes, standard errors, backend results and failure reasons.
Its `slopes_deg` values are in degrees per integer step: degrees per gate when
`n` counts gates. Each fitted slope uses a representative in `[-180, 180]` of
its 360° period. `PhaseSlopeFit.accumulated_phase_deg` evaluates that slope
and a selected group's fitted offset on an integer or dense count grid, without
wrapping the result. The guide's [single-point wrapped phase](../../../../zcu_lab/v2/two_qubit/conditional_phase/guide.md#read-phase-and-quadratures)
is an angle in `[-180, 180)`, not a per-gate change. The experiment, not the
fitter, uses the slopes for
[π crossing selection](../../../../zcu_lab/v2/two_qubit/conditional_phase/guide.md#select-a-frequency-and-apply).

`phase_modulation.fit_phase_modulation(phases, squared_rates)` fits
`A + B cos(phase) + C sin(phase)`. `PhaseModulationFit` owns the coefficients,
residual-scaled covariance, maximum phase and its propagated uncertainty.
Rank deficiency and roundoff-zero modulation leave the maximum unavailable.

`phase_line.fit_phase_line(n, phase_degrees, variances)` unwraps with period 360°
and fits a weighted line. `PhaseLineFit` owns the curve and absolute-variance
covariance without residual scaling. Adjacent half turns are ambiguous.
All three APIs use degrees; each result documents its axes, units and failure
fields. Callers retain count reduction, slice selection, completeness policy,
calibration correction signs and plots. No numerical fitter imports lab types.

## Randomized benchmarking

`rb.analyze_reference_rb` 接受 depths 與 `(seed,1,depth)` IQ。
它保留每個 depth 都有限的 seeds，並等權平均。`RBFitResult` 保存 reference 的投影與
擬合曲線，`RBAnalysis` 回報 reference decay、error per Clifford 與 95% seed-bootstrap
interval。摘要沒有 interleaved 欄位。

`rb.analyze_irb` 接受 depths 與 `(seed,2,depth)` IQ，只保留兩臂全 depth 有限的 seeds。
`IRBFitResult` 保存共同投影、兩條 decay 曲線、含 covariance 的各臂 `DecayFit`，
以及 d=2 ratio／95% seed-bootstrap 摘要。固定 bootstrap seed 可重現抽樣，
負 error 與超出 [0,1] 的 fidelity／CI 原樣保留。主入口至少需要四個不同 depth、兩個
成對 seed 與 100 次 bootstrap。少於 90% 成功 draws 時 raise `AnalysisFailed`。
`rb.project_arm_means` 用各格已有的 IQ 更新即時圖。它接受一臂或兩臂，兩臂共用
reference 下降方向的同一 IQ 軸，不呼叫 fitter 或 bootstrap。`IRBProjection.seed_std`
沿同一軸計算各格已到的 seeds 的樣本標準差（`ddof=1`），不足兩個 seed 時為 NaN。
`RBFitResult.seed_std` 與 `IRBFitResult.seed_std` 只用進入擬合的完整 seeds。

`rb.seed_statistics` 接受 `(seed,2,depth)` survival／totals。各格的實際計數決定
binomial variance，不改變 seed 的權重。它回傳 `RBSeedStatistics`，只聚合兩臂全 depth
有限的 seeds，至少需要兩個完整 seeds。`seed_std` 只供繪圖，`errors` 仍是擬合權重
使用的 binomial 標準誤。`rb.seed_standard_deviation` 也能從未齊全的 `(seed,arm,depth)`
實數曲線計算各格 seed 間的樣本標準差。`rb.fit_joint_decay` 接受 depths 與
`(G,2,depth)` means／errors，回傳 `RBJointDecayFit` 的 global `SharedFitResult` 與曲線。
每臂共用一個 decay，各組各臂有自己的 amplitude。預設各組各臂各自擬合漸近值 B，
第一軸至少有兩組。給定 `fixed_offset` 時，各組各臂的 B 都固定為該機率，可以只擬合一組。
`fixed_offset` 超出 [0, 1] 或非有限時 raise ValueError。Covariance 以 reduced chi-square 縮放。
結果可把每臂的 p 和 covariance 換成 1/e 衰減長度與變異數。
Lab 解讀 herald 與 d=4。數值工具的 owner 邊界見
[ADR-0085](../../../../docs/adr/0085-numerical-fitting-owners.md)。

## ALLXY coherent errors

`allxy.predict_state_with_error(gates, power_err, detune_err)` predicts scalar
Bloch-z for a supported ordered gate pair from the Reed low-order table.
`power_err` is the pi/2 angle error in radians, not fractional power.
`allxy.fit_allxy_errors(sequence, real_signals)` fits caller-provided
real signals and returns `AllXYFitResult`. It owns the signal-domain curve,
center/contrast, amplitude/detuning parameters and separated Bloch-z deviations.
The result centralizes nonlinear fitting and error decomposition; callers do not
rebuild the model to plot or summarize a fit. Sequence selection, IQ rotation,
figures and persisted summaries stay with the experiment.

Center, signed contrast and both coherent errors are always fitted. Measured
extrema set the initial levels, not the fitted g/e levels. With ptp equal to the
measured signal range, center lies in [min - ptp, max + ptp]. Contrast keeps its
initial sign and its magnitude lies in [0.5 * ptp, 3 * ptp]. Both coherent errors
lie in [-0.2, 0.2]; the model does not include T1/T2 decay. Zero measured contrast
fails because the bounds coincide. Numerical failures propagate without a
fallback. Supported pairs, array axes, units and failure details are documented
on the two functions and result type in [allxy.py](allxy.py).

## Peak candidates

`detect_peaks(detune, signal, *, min_prominence=0.2, min_distance=0.0, min_snr=5.0, min_width_samples=3.0)`
接收同形狀、有限的 float64 一維座標與正向投影訊號。座標須嚴格單調，至少兩點。
`min_prominence` 是訊號 ptp 的比例，`min_distance` 使用座標單位。
結果是依 prominence 降序排列的 `PeakCandidate` 列表。
每個候選提供取樣中心、原訊號高度、半 prominence 寬度、prominence 與 snr。
雜訊 σ 使用一階差分的 MAD，除以 `0.67448975 * sqrt(2)` 換算為獨立高斯雜訊標準差。
Prominence 須同時超過相對 ptp 門檻與 `min_snr * σ`。
峰高相對訊號 median 也須至少為 `min_snr * σ`，避免純雜訊的峰谷差冒充高 SNR。
回傳的 `snr = (height - median(signal)) / σ`，不是 prominence/σ。
半 prominence 的窗內可觀察寬度須至少 `min_width_samples` 個取樣間隔。
這個門檻在非等距軸上仍用取樣間隔，不用物理座標寬度。
兩個新參數都須有限且非負，設為零會關閉對應門檻。
零 MAD 使用 machine epsilon 乘訊號 ptp 作下限，至少為 float tiny，因此 snr 保持有限。
平坦訊號回傳空列表，無效輸入 raise ValueError，不修改輸入。

這些是統計門檻，不能保證任意雜訊都回空列表。
若 σ 與背景已知，201 個獨立高斯取樣至少一點超過單側 5σ 的機率約為
`1 - (1 - 2.87e-7)^201 ≈ 5.76e-5`，即 0.00576%。
這只是峰高 gate 的理想估算，尚未套用 prominence 與寬度條件。
實作會估計 σ 與背景，短序列、相關雜訊或訊號占據大部分窗口都可能改變誤報與漏報率。

端點背景使用窗內最小值。若半高交點落在窗外，候選保留 `truncated=True`，
寬度只記窗內可觀察部分，不外推完整線寬。
工具不選主峰、不擬合模型，也不決定候選能否用於校準。
負向特徵須由 caller 先翻轉。Caller 決定投影方式、候選選擇、局部擬合與接受門檻。

`spectrum.fit_spectrum` 以純數值 `SpectrumFitOptions` 選候選並擬合 lor／sinc。
它回傳 `SpectrumFit` 的 MHz 中心、FWHM、誤差、完整候選與隔離區間的觀測／擬合陣列。
預設選最顯著候選，或選最靠近指定中心的候選，區間以相鄰候選中心的中點為界。
預設沒有合格候選或隔離後不足六點時拋出 `AnalysisFailed`；其他數值與 optimizer 失敗直接傳出。
`local_peak=True` 關閉相對 prominence、最小間距及最小取樣寬度門檻，只保留 `min_snr`。
有指定中心時，取附近最高的局部極大值。附近指距離不超過兩個 median 掃頻步距或候選半寬的較大值。
未指定中心時仍取最顯著候選。窗口以選中中心左右各六個半高寬為起點。
`PeakCandidate.width` 是半 prominence 的全寬，因此窗口半徑為 `3 * width`。
鄰峰中點裁切窗口後，補入離中心最近的六點，允許跨越中點，不因鄰峰過近拒絕擬合。
輸入總數不足六點仍失敗。結果的 `freqs`、`observed`、`fitted` 保留實際擬合樣本。
`SpectrumFit.evaluate(freqs_mhz)` 用同次擬合的模型在呼叫端指定的座標求值，不重擬合或插值。
傳入有限的一維 float64 MHz 陣列，座標須在實際擬合取樣的最小值和最大值之間，含端點。
結果保留座標的形狀與順序，單位與 `observed` 相同。無效座標拋出 `ValueError`。
呼叫端決定網格與畫法。
局部 Lorentzian 的 baseline 允許低於窗口最小值，避免有限窗口的峰尾使線寬偏小。
局部 sinc 從偵測到的主峰寬度初始化，避免以裁切後的 span 初始化到錯誤窄峰。
無附近候選的 `AnalysisFailed` 列出候選數及門檻，不改擬合遠處的峰。
只有 `twotone/freq` 選用此策略。`twotone/chain` 保留預設的最近候選與中點窗口。
Notebook fluxdep 的同名 `fit_spectrum` 是另一個數值入口，不受影響。
實驗各自宣告表單選項、轉換成數值 options，並在自己的 analyze 畫圖。
選項與圖形政策的責任依 [ADR-0072](../../../../docs/adr/0072-module-boundaries.md#two-tone-廣掃的選峰與窗口)。

## Named fitting results

`fit_decay`、`fit_dual_decay`、`fit_decay_fringe`、`fit_gauss_decay`、`fit_gauss_decay_fringe` 與 `fit_rabi` 回傳 frozen NamedTuple 子類。
以屬性讀取值與標準誤差，不需手動拆 tuple：

```python
from zcu_tools.analysis.fitting import fit_decay

fit = fit_decay(delays, observations)
time, stderr = fit.decay_time, fit.decay_time_err
curve, params, covariance, quality = fit.curve, fit.params, fit.cov, fit.quality
```

| Fitter | 結果型別 | 值與標準誤差屬性 | 過渡 tuple 長度 |
| --- | --- | --- | --- |
| `fit_decay` | `DecayFit` | `decay_time`, `decay_time_err` | 4 |
| `fit_dual_decay` | `DualDecayFit` | `decay_time1`, `decay_time1_err`, `decay_time2`, `decay_time2_err` | 6 |
| `fit_decay_fringe` | `DecayFringeFit` | `decay_time`, `decay_time_err`, `freq`, `freq_err` | 6 |
| `fit_gauss_decay` | `GaussDecayFit` | `decay_time`, `decay_time_err` | 4 |
| `fit_gauss_decay_fringe` | `GaussDecayFringeFit` | `decay_time`, `decay_time_err`, `freq`, `freq_err` | 6 |
| `fit_rabi` | `RabiFit` | `pi_x`, `pi_x_err`, `pi2_x`, `pi2_x_err`, `freq`, `freq_err` | 8 |

所有結果都提供 `curve`、`params`、`cov` 與 `quality`。時間與脈衝座標沿用輸入座標的單位，
頻率使用其反單位，曲線沿用 observations 的單位。參數順序與每個欄位的單位見結果型別 docstring。
Dual decay 的 time1 是較長時間，time2 是較短時間；參數、covariance 與 fixed flags 一起重排。

`quality` 以實際 observations 與同座標的曲線呼叫 `compute_fit_quality`，保留明確固定的參數。
Exponential、dual exponential、exponential fringe 與 Gaussian fringe 套用 `decay_time_bounds` 診斷。
Plain Gaussian 與 Rabi 不套用這組界限。
Quality 不新增 tuple 位置，既有解構與最後一項 `(params, cov)` 保持原樣。
Tuple 解構只供過渡相容，caller 遷移成具名存取後會移除。

欄位與 quality 不可重新指定或刪除。陣列保留既有可變性。
`copy.copy`、`copy.deepcopy` 與 pickle 往返保留所有 tuple 欄位與 quality。
`_make` 與 `_replace` 拋出 `TypeError`，要求重跑 fitter，讓改值後的 quality 與結果一致。

`fit_weighted_decay_fringe(delays, observations, sigmas)` 在同一等距 delay 軸上做逐點 sigma 加權擬合。各條 trace 只共用正頻率，振幅、偏移、相位、衰減時間各自擬合。首條 trace 供應頻率初值。結果保留 `shared` 的具名共變異數矩陣與 optimizer diagnostics。每條 `traces` 結果可用 `evaluate(delays)` 畫密網格，`quality` 使用該條 observations 與同次 fit 投影的 covariance。普通 `fit_decay_fringe` 不加權，也不改回傳契約。

## fitting helpers

`fitexp` 與 `fit_decay` 的自由 amplitude 界限為 observations 全距的正負兩倍。
明傳 amplitude 初猜的絕對值若更大，界限擴至該絕對值，讓初猜仍在可行域內。
稀疏取樣的尾端仍可能含有衰減訊號，因此不以尾端平均產生的初猜限制 amplitude。
固定參數保持原值；exponential 模型、初猜流程與 decay time bounds 不變。
Dual exponential 與其他模型的 amplitude 界限不變。

Cosine 與 damped-cosine fitting 在 optimizer 內不限制 phase 的週期表示，輸出才轉到
0–360°。週期邊界不是物理限制；把 optimizer 截在 ±360° 會讓靠近邊界的 phase
誤差轉移到 frequency，連 noiseless trace 都可能產生校準偏差。
自動初猜先將下降座標轉成上升順序，讓 FFT 的頻率篩選及 decay 初值使用正的
座標跨度；參數仍以原始座標定義，呼叫者不需翻轉傳入的資料。

`compute_fit_quality` 使用實際 optimizer observations、同座標的 model values、具名參數與 covariance，回傳 [`FitQuality`](quality.py)。三個 array 參數必須已是 float64，缺失 covariance 可用 None。它計算未 clamp 的 r2、以 observations peak-to-peak 正規化的 residual RMS，以及具名參數相對誤差。已知不可估欄位為 None，`invalid` 保留欄位路徑與直接原因。Covariance 缺失、對角非有限、自由參數 stderr 為零或非有限，以及預測範圍小於 observations 範圍的 1e-8，都會留下 invalid 診斷，不改三項指標的數值。只有非對角非有限時，marginal errors 仍可用。Caller 以 `fixed_parameters` 明列刻意固定的參數，owner 不對它們的 stderr 或 relative error 加 invalid，但保留原數值。Mux fringe 固定 phase 時傳入該名稱，純 decay 不傳固定的 fringe 參數。dtype、形狀或名稱誤用直接 ValueError。Calibration 與 accept 的有效性仍由 caller 決定。

`fit_decay`、`fit_dual_decay` 與 `fit_decay_fringe` 將自由衰減時間限制在 `decay_time_bounds` 的區間。下限為第一個正 delay 與最小正取樣間距的較小者，上限為十倍掃描窗長。固定參數不被裁切。Caller 將同一區間傳入 `compute_fit_quality(..., decay_bounds=...)`；時間貼界或越界時，`invalid` 的原因列出參數名稱、擬合值、lower／upper bound 與端點值，並保留「窗口內無法解析衰減時間」。Mux T1、Echo 與 Ramsey summary 沿用 owner 的原因，不重做判斷。其他模型不啟用這組界限。

`fit_gauss_decay_fringe` 擬合 `baseline + A*exp(-(t/T)**2)*cos(2*pi*(f*t + phase/360))`。
包絡中心固定零，回傳的 T 是 1/e time，不是 sigma；頻率使用 delay 的反單位。
自由 T 沿用 `decay_time_bounds`，支援明填初值與固定參數，數值失敗 raise `AnalysisFailed`。
無條紋的 `fit_gauss_decay` 保留原有可漂移中心契約；caller 可用 `fixedparams=(None, None, 0.0, None)` 固定中心零。
`GaussDecayFit.decay_time` 為 `sqrt(2)*sigma`，`decay_time_err` 同樣乘 `sqrt(2)`。
`params`、`cov` 與 quality 保留實際 optimizer 的 `(y0, yscale, center, sigma)` 順序，沒有把 sigma 換成衍生 T。
Plain Gaussian 的 quality 不新增時間、中心或 sigma 界限診斷，固定 center／sigma 只略過其不確定度問題。
Gaussian fringe 的 quality 使用 `(y0, yscale, freq, phase, decay_time)`，沿用原時間界限與明確固定參數。
兩者都以實際 observations 與 curve 計算 quality，不重新擬合，也不決定 caller 是否接受結果。

`assess_fringe_sampling` 以實際擬合的 delay 座標、擬合頻率及可選的已知頻率下界回傳
`FringeSamplingQuality`。它用排序去重後的最大 delay gap 計算每週期點數；至少十點且
掃描窗包含完整週期才為 adequate。不足十點為 undersampled，沒有 gap、零頻率或不足
完整週期為 unavailable。它不重算 fit，也不把低頻 alias 當成排除 alias 的證據。

`analysis.fitting.shared` 是多 trace shared/fixed fitting 的唯一 public authority，
shared parameter 以名稱識別。它的 least-squares path 讓每條
`FitTrace` 以名稱宣告 local/shared parameter identity；caller 透過唯一一組
`ParameterSpec` 集中宣告 initial value、fixed state 與 limits。Module 在進入
optimizer 前拒絕未知或重複名稱、無效 limits 與不一致資料形狀，並把 iminuit
object 完全藏在 Interface 後方。

`SharedFitResult` 以單一 global parameter order 持有 named values、完整 covariance /
correlation、選定 profile intervals 與 validity、EDM、covariance accuracy、call-limit
等 diagnostics。Fixed parameter 保留 zero covariance row/column；least-squares
covariance 依 reduced chi-square scaling，維持既有 `curve_fit(absolute_sigma=False)`
慣例。Backend 無效但仍能形成 result 時由 diagnostics 表達，caller 從 result 讀取這些 diagnostics。`fit_ge_decay(..., share_t1=True)` 讓 g/e trace 共用同一
`t1` identity，並由 global covariance 投影既有 T1 error result。

Singleshot readout-transition family 提供固定 histogram edges 的 integrated-bin conditional
probabilities 與 radius-limited nearest-center g/e region 積分。Rabi joint likelihood 以同一
conditional family 建立 multinomial NLL 及 derived confusion matrix，不以 bin-center PDF
高度或 free matrix parameters 取代其機率語意。`singleshot_rabi` 擁有數值擬合，包括
Minuit continuation、backend validity、候選選擇與 fallback，以及 circle-classification calibration。
實驗 caller 只為 backend valid 且中心、半徑與 confusion matrix 有限的結果產生 calibration
寫回項目。Len Rabi 與 Amp Rabi 的 `core.analyze` 委派 fitting，從 cfg 取出 readout 長度，
用完整結果在實驗內建圖，再回傳摘要供寫回使用。

Dual transition-rate fitting以六個stable rate names共享跨dataset identity，兩組initial
g/e populations維持dataset-qualified local identity。`DualTransitionRateFitResult`直接持有
named `TransitionRates`與errors、兩組fitted populations、local initial populations，以及
foundation提供的單一global covariance與diagnostics；singleshot、tone/sweep及overnight
callers不解包positional per-trace covariance。

[`calc_lambdas`](multi_decay.py) 從 transition-rate matrix 取得衰減率與特徵向量。
兩個非平穩模各有衰減時間，不是指定兩能階的 pair lifetime。
[`excited_population_decay_times`](multi_decay.py) 以純 e 準備、觀測 e 布居的模振幅絕對值命名兩個時間。
主模是 `t1`，副模是 `t1_b`，單位為 µs。振幅相等時取較長的時間為 `t1` 並記 log。兩個獨立衰減模無法給出有限時間或振幅時，raise `ValueError`。

[`summarize_excited_population_decay`](multi_decay.py) 接受既有 joint fit 與同一次擬合的 g／e 準備觀測值。它用兩組觀測和對應的預測、具名參數及同一 covariance 計算 `fit_quality`，與 `t1`、`t1_b` 一起回傳。它不重跑擬合或改用圖上的曲線取樣。
兩種模型觀點的區別見 [ADR-0071〈Pair lifetime 與 manifold model T1〉](../../../../docs/adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1)。

`analysis.fitting.base.fit_func` 的 curve_fit optimizer 不收斂時 raise
`analysis.failure.AnalysisFailed`，保留 backend cause，不再以初猜冒充 fit。
已知 init_p 的自由參數數目時，資料不足也 raise AnalysisFailed。
`fit_rabi` 與 `fit_decay_fringe` 的 cosine fitter 先驗證軸、shape 和有限值，
再按自由參數數目判斷觀測是否足夠。短 trace 不足時在 FFT 前 raise `AnalysisFailed`。
自動起點沒有對比或需要的頻率區間也使用這個例外，不設弱訊號門檻。
`fit_rabi` 沒有有限正 π 座標時不回傳估計。非法輸入維持 `ValueError`。
Model callback 自己的例外保留原型別與物件，不降級成預期 fit 失敗。
固定參數只在至少一個參數非 None 時啟用。
FitParameters 的正常 optimizer 輸出為 ndarray，還原固定參數後為 list；FitResult 將參數與 covariance 配對。

這個分類涵蓋共用 fit_func，以及委派它的 exponential、cosine／damped cosine、
Gaussian、Lorentzian、sinc、multi-decay 與 resonance phase fitting。
例如 GUI 的 mux T1 analyze 經 fit_decay／fitexp 進這條路徑。
Shared／singleshot 的 iminuit diagnostics 與 resonance joint-refinement 的 ValueError
不在 AnalysisFailed 分類內，不能視為所有 backend 已統一。

Lorentzian family fitting 以 median baseline 判斷初始 peak/dip 方向，避免
qubit-frequency peak 或 dip 靠近掃描邊界時被左右端點平均誤判成反向寬曲線。

Resonance circle fitting 將 electrical-delay 估計拆成兩層。`get_rough_edelay`
保留便宜的相鄰 wrapped-slope local alias；非等距 frequency grid 由
`find_edelay_branch` 最大化相鄰 unit-phasor coherence，在有限範圍內找 global
branch，再由 circle loss 做 bounded local refinement。預設搜尋兩個等效平均取樣
alias periods，caller 可用同 frequency 反單位的 radius 覆寫；另提供 opt-in maximum
radius。搜尋碰到邊界時以二倍半徑擴張，直到找到內部 optimum、達到 cap 或碰到
candidate resource guard；cap 不縮小初始 radius。Related traces
可共用一個 branch seed。等距 grid 無法辨識相差 `1/Δf` 的 delay，因此保留 local
canonical alias；多 trace 的 local aliases 以該週期作 circular aggregation，避免
在 `±1/(2Δf)` branch cut 做錯誤線性平均；各 trace 局部精修後也會對齊到共用
seed 最近的等價 alias，讓下游的 median/mean 不會混合相鄰週期，而不宣稱得到唯一物理
cable delay。
Alias alignment 由 fitting 的 `resonance.base` 擁有，既有 `resonance` facade 提供
`align_uniform_edelay_aliases` 共用 interface，供 scalar fit 與 dispersive 的獨立局部精修使用。
未啟用 adaptive expansion 或擴張到 cap 後，非等距 candidate 的最佳點仍碰到 search
boundary，以及搜尋規模超過資源上限或輸入無效時，皆 raise `ValueError`；可分辨的
local maxima 近 tie 時發出 `RuntimeWarning` 並使用最高
coherence branch。resonance 初值由
frequency-aware circle-phase slope 決定；generalized eigenproblem 以最接近零的
eigenpair 表示圓，不因浮點誤差把 exact-circle eigenvalue 推到微小負值就選錯解。

Resonance model 的 optional background 使用兩個具名乘法項：real log-amplitude
slope `exp(g * (f - f_r))` 與 resonance-centered quadratic phase
`exp(i * c * (f - f_r)^2)`。`g` 單位為 MHz⁻¹；`c` 單位為 rad/MHz²；`edelay`
維持唯一 global linear phase slope。既有 `HangerModel.fit` 與 `TransmissionModel.fit` 的
兩個 background option 彼此獨立。停用的 term 固定為零且不進 joint-refinement 參數。
兩個 option 都停用時保留 sequential
circle/phase path；任一 option 啟用時以 sequential / rational initializer 進 raw
complex I/Q joint refinement。Hanger 背景擬合保留 caller 提供的 branch seed 作為
joint fit 的 delay 初值，避免無背景圓形假設的局部搜尋將初值帶偏；delay 仍可在
joint refinement 中調整，不變成固定參數。Plot 的 IQ/circle/phase 使用移除 delay 與已啟用
background 後的 corrected domain。`a0` 是 fitted `f_r` 處的 complex scale；
`g` 不改變 phase，`c` 在 `f_r` 的 phase 與一階 slope 均為零。
Hanger 與 transmission 的 joint-refinement 遇到 optimizer 例外、失敗、non-finite 或
active-bound 結果時 raise `ValueError`，不回退 sequential result。訊息保留模型名稱與失敗原因；
未收斂時包含 backend message 與 nfev，貼界時包含 optimizer 座標的參數名稱、值與上下界。
Magnitude plot 只在啟用 amplitude background fitting 時顯示 envelope 與 `g`。
Phase curvature 也只在啟用時顯示 `c`；停用時 `c` 為固定零值。

Hanger 的 joint initializer 若得到 Ql≤1，改由 circle phase 對實際 frequency 的最大斜率
估計正線寬與 Ql，並用同一 normalized circle radius 重算 Qc。這個修正不改動兩個
background option 都關閉時的 sequential 公開路徑。

Resonance rational initializer 是 internal helper，不是 public fitting facade，也不估
absolute electrical-delay branch。Caller 先用 route-scoped delay contract 移除 delay；
initializer 只在 corrected trace 上提供 degree-1 single-pole 初值。求解失敗時發出 warning，
並改用原 IQ 的 sequential initializer。Hanger 只有在 normalized RMS 通過門檻、且極點實部
落在掃頻窗內時才採用 rational 平滑；否則直接以原 IQ 初始化。它不引入外部 `abcd_rf_fit` delay estimator。
背景只處理平滑的乘法 amplitude 與以 resonance 為中心的 phase curvature，不把 additive
leakage、Fano path 或第二個 linear phase 併入 `bg_amp_slope`。後者與 `edelay` 無法獨立辨識。

Hanger complex fit 的 acceptance 與 derived internal quality factor 分開：若 derived inverse loss
不為正，fit 仍可保留，但 `Qi=None`、`qi_status="model_incompatible"`；physical
結果回傳 finite `Qi` 和 `qi_status="physical"`。Caller 不把 `None` 格式化為數字。

GE histogram fitting 使用 `p_avg ∈ [0, 1]` 允許兩種 readout-transition 方向，以固定數值方向與多組初值維持 g/e label symmetry。Population 以 total occupancy / conditional fraction 參數化，保證非負且總和不超過一；fixed population 與 covariance 皆轉回公開物理座標。GE 使用 strict optimizer，optimizer 失敗直接回報錯誤；`Align T1` 真正固定 shared length ratio，零 ratio 也是可用的固定模型。

## Hanger 投影擬合

[`HangerModel.fit_projected`](resonance/hanger.py) 接收頻率及同形狀的 raw complex IQ。頻率須有限且嚴格單調，至少九點，通常使用 MHz；delay 使用 µs。這個入口總是擬合自由 delay 與 log-amplitude slope，二次相位固定為零。不改呼叫者的資料或既有 `HangerModel.fit` 行為。

初值以複數殘差排名，精修沿用同一個目標。固定中心、線寬、delay 與斜率後，直接解兩個複係數，不用 IQ 圓選 delay。以掃頻中央作相位參考。非等距搜尋的粗掃半徑預設以 100 µs 及掃頻窗上的週期數限制，最多精修四個起點。先精修複數殘差最小的物理候選，只有支持不足或存在接近的解才重啟。

結果的 `params` 可直接傳給 `HangerModel.calc_signals` 和 `visualize_fit`。等距格每隔 `1/Δf` 有等價 delay；選代表時同步調整 `a0`，保持原取樣點的 raw IQ。點與點之間的 raw phase 不受這個等價性約束。若單 pole 無法與背景區分、線寬超出兩側半高窗或取樣不足、存在競爭共振形狀、殘差顯示模型失配，或 optimizer 無有效解，入口拋出 `ValueError`，不回退 sequential。

`delay` 是數值 owner 的 `HangerDelayDiagnostics`。 `uniform_alias` 表示等距 alias，`ambiguous_searched_branches` 表示候選未分出勝負、搜尋觸界，或在 delay 位移上限內（設定半徑及跨窗週期數上限）證實漏點頻率格仍有等價 delay，`best_searched_branch` 只表示在已搜尋範圍內找到可區分的分支。`prior_conflict` 比較 prior 與回傳代表；與 prior 不合不否決共振。只有已區分的非等距分支且沒有 prior 衝突，`identifiable` 才為 True。這不是物理校準認證，也不決定寫回目的地。實驗保留自己的分析選項、`FitQuality` 摘要與寫回政策。

## Two-pole IQ fitting

[`fit_two_pole`](resonance/two_pole.py) 擬合至少九個有限、嚴格單調的 MHz 與複數 IQ 配對樣本。Caller 選擇 Hanger 或 Transmission，並獨立控制對數振幅斜率與相位曲率。有 delay seed 時仍在該分支擬合 delay；無 seed 時根據取樣相位搜尋分支，可限制搜尋半徑。

兩個條件響應加權成一條複數 IQ 曲線。兩 pole 共用 FWHM、背景與複數共振增益，Hanger 另有共同直接路徑。`predict` 預測 raw IQ，`correct_iq` 以一對一的頻率與 IQ 向量校正資料或預測。只有 `resolved` 才提供有序的 `centers_mhz` 和對應的 `weights`，並允許用 `predict_pole` 預測低頻（0）或高頻（1）pole 的 100% 權重響應。未拆分時中心和權重為 `None`，FWHM 只供點估計，仍可呼叫 `predict`。

無效輸入或無可用總擬合時拋出 `ValueError`，不回退成 One pole。例如，Hanger 若只用直接路徑的包絡就能在浮點捨入精度內重現所有 IQ，不發布線寬。這不是殘差品質或最小訊噪比門檻。實驗持有選點、auto 模型分類、繪圖與摘要，見 [One-tone operator guide](../../../../zcu_lab/v2/onetone/freq/guide.md#fit-a-two-pole-mixture)。

拆分判準從總擬合的 IQ 殘差估計每個 quadrature 的共同變異：用殘差平方和除以 (2N) 減自由參數數（含投影的複數係數）。以該變異乘上三自由度卡方分布的 99% 分位數作殘差增量預算。依同一預算檢查三類替代解：

- 重新擬合單一有效 pole。兩中心重合或一個權重為零都等價於此模型。
- 固定一個中心至最佳解間距的 ±1/4，或固定高頻權重至最佳解的 ±15 個百分點。每次重新擬合其他參數，包括自由 delay 與共用背景。這些界線檢查個別值是否穩定，不是以間距或權重本身判斷拆分。
- 比較多起點取得的競爭極小值。自動搜尋在半徑內用相鄰取樣相位挑候選 delay 分支，再用同一複數 IQ 目標比較；相位分數相近不等於中心或權重不可辨識。明選 seed 時只搜指定的局部分支。

能支持單一有效 pole、存在跨界的競爭解、任一 profile 界線仍有可接受的解，或 profile 未收斂時，不發布個別 pole。判準假設各點、各 quadrature 的誤差獨立、同變異且近似高斯，共用背景模型也須適用。它以有限多起點與局部 profile 排查，不保證找到所有極小值。退化模型不滿足常規卡方近似；這個預算是離線辨識規則，不是 p 值、信賴區間或實機通用門檻。

輸出的 delay 只對已驗證為等價的取樣格 aliases 選最小絕對值代表，正負並列取負。等距軸容許 RF 座標捨入；有缺點的軸用原始 float64 RF 座標找精確格點。擬合仍使用指定的 seed 或搜尋半徑。驗證時檢查所有頻率的相對相位與搬移累積的相位誤差。搬移時旋轉共用複數係數，保持取樣 IQ 不變。代表不是實體絕對 delay；不同代表在取樣點之間的 raw IQ 預測不必相同。這和 [One pole 投影擬合](#hanger-投影擬合) 不同，後者用現有搜尋上限與 RF 容差判斷是否抑制 delay 寫回，不換代表。

模式、拆分狀態與不寫回的取捨見 [Two poles 討論](../../../../docs/discussions/2026-12-04-onetone-two-pole-analysis.md)。
