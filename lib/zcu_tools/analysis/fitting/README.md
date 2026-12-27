**讀者：** lab-author、framework-dev。在腳本或 Notebook 選擬合函式，讀參數、誤差與失敗診斷。

# `zcu_tools.analysis.fitting`

擬合器接收數值陣列及選項，回傳參數、模型曲線或數值診斷。實驗和 Notebook 決定採用哪批資料、怎麼畫圖、哪些結果可寫回。[ADR-0085〈共用擬合數值的 owner〉](../../../../docs/adr/0085-numerical-fitting-owners.md) 界定這些責任；窄掃與廣掃的選峰分界見 [ADR-0072〈Two-tone 廣掃的選峰與窗口〉](../../../../docs/adr/0072-module-boundaries.md#two-tone-廣掃的選峰與窗口)。

## Named fitting results

先用一條以 µs 取樣的衰減曲線。`decay_time`、`decay_time_err` 都用 µs；將 `fit.curve` 疊到原座標，再檢查 `fit.quality`，不要只看時間常數。

```python
import numpy as np
from zcu_tools.analysis.fitting import fit_decay

# Replace these with the actual delay axis and projected observations.
delays = np.linspace(0.0, 50.0, 101)
observations = 0.2 + 0.7 * np.exp(-delays / 12.0) + 0.002 * np.cos(delays)
fit = fit_decay(delays, observations)
print(fit.decay_time, fit.decay_time_err, fit.quality.invalid)
```

| 問題 | Fitter | 結果的主要值 |
| --- | --- | --- |
| 單一指數衰減 | `fit_decay` | `decay_time` |
| 雙指數衰減 | `fit_dual_decay` | `decay_time1` 是較長模態時間，`decay_time2` 較短。 |
| 指數包絡的振盪 | `fit_decay_fringe` | `decay_time`、`freq` |
| 純 Gaussian 包絡 | `fit_gauss_decay` | `decay_time = √2 σ`，中心預設自由；要以零為中心須固定。 |
| Gaussian 包絡的振盪 | `fit_gauss_decay_fringe` | `decay_time` 是中心固定為零的包絡 1/e 時間，另有 `freq`。 |
| Rabi 的 pulse 座標 | `fit_rabi` | `pi_x`、`pi2_x`、`freq` |

用具名屬性取值及對應的 `_err`。時間和 pulse 座標沿用輸入單位，頻率用其反單位，`curve` 沿用觀測值單位。[結果型別](results.py) 說明 `params`、`cov` 與 `quality` 的參數順序；純 Gaussian 的協方差仍用 optimizer 的 σ，而非衍生的 1/e 時間。屬性不可替換；陣列不是唯讀副本。需要新值時重跑 fitter，不用 `_make` 或 `_replace`。

## Fitting helpers

| 問題 | 入口 |
| --- | --- |
| 同時擬合多條 trace，只有部分參數共用或固定 | [`shared.fit_shared`](shared.py)：每條 `FitTrace` 指定參數名稱，一組 `ParameterSpec` 定義初值、固定與範圍。 |
| 加權擬合共享正頻率的 fringe | [`fit_weighted_decay_fringe`](weighted_fringe.py)：各 trace 用同一等距 delay 軸與逐點 σ；其餘參數各自估計。 |
| 估計 GE thermalization 的多條 transition rates | [`multi_decay`](multi_decay.py)：跨資料集的 rate 用具名參數共用；各組初態獨立。g、e 兩類用 `fit_two_level_decay`，三類用 `fit_dual_transition_rates`，`fit_population_decay` 依類別數選其中一個。兩種結果都有 `decay_times`、`curve` 和 `fit_quality`。 |
| 擬合 ALLXY 的 coherent error | [`allxy.fit_allxy_errors`](allxy.py)：接收實值訊號和 gate pairs；`power_err` 是 π/2 角度誤差，單位 radians，不是功率比例。 |
| IQ 直方圖或 raw-IQ Rabi | [單發 IQ](#單發-iq) |
| 峰位置、線寬或複數共振 | [Peak candidates](#peak-candidates)、[電延遲與共振背景](#電延遲與共振背景) |

`SharedFitResult` 用同一 global order 保存值、協方差與 optimizer 診斷。固定參數的 covariance row/column 為零，代表沒估計，不代表已知物理誤差為零。Least-squares 協方差用 reduced χ² 縮放。若 backend 診斷無效，不把回傳物件的存在當收斂。`fit_ge_decay(..., share_t1=True)` 用同一個 `t1`，從 global covariance 投影其誤差，不分別從兩條 trace 推值。

[`excited_population_decay_times`](multi_decay.py) 按純 e 準備、觀察 e 布居時的絕對模振幅命名 `t1` 與 `t1_b`（µs）；振幅相同時主模取較長的時間。模式不等於兩能階的 pair lifetime，見 [ADR-0071〈Pair lifetime 與 manifold model T1〉](../../../../docs/adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1)。三態結果的 `decay_times` 依這個順序排列。`fit_quality` 用同一次 fit 的資料、曲線與 covariance 計算，不以繪圖取樣替代觀測。

### 判讀成功與失敗

- [`compute_fit_quality`](quality.py) 使用實際擬合的 float64 觀測值、同座標模型值、具名參數及 covariance。`r2` 不裁切；正規化 RMS 用觀測全距。`invalid` 分別指明缺失 covariance、不可估誤差、近乎平坦預測等問題，不替呼叫端決定接受。僅非對角項非有限時，邊際誤差仍可用；明確固定參數不按自由參數診斷。
- [`iq_residual_j_per_dof`](quality.py) 對每點的原始平均 IQ 殘差 `r`，用[平均的協方差](../README.md#逐點-shot-sem) `C` 白化。M 點、p 個自由實參數的分數是 `Σ rᵀ C⁻¹ r / (2M − p)`。它假設頻點獨立，不改擬合權重，也不加入 `FitQuality`。實驗決定[取哪些點及何時發布](../../../../zcu_lab/v2/onetone/README.md#freq-的分析與寫回)。
- 用 [`decay_time_bounds`](quality.py) 檢查掃描窗能否辨識自由時間常數。指數衰減、雙指數及指數／Gaussian fringe 會診斷貼界或越界；固定值不裁切。`fit_weighted_decay_fringe` 的擬合可以越過上限，只標為無法解析；停在上限會迫使曲線衰減，高估頻率誤差。`fit_decay_fringe` 的時間則停在上限。時間與頻率都自由時，這時會從有衰減的結果出發，再擬合一次不衰減的餘弦；它收斂且殘差較小，`freq` 與 `freq_err` 才取自它。時間、曲線、參數、共變異與 `quality` 一律描述有衰減的擬合。純 Gaussian 與 Rabi 不使用這組界限。
- [`assess_fringe_sampling`](sampling.py) 用最大 delay gap 檢查解析度。至少十點每週期且掃描含完整週期才標 adequate；已擬合的低頻不保證沒有 alias。Cosine／damped cosine 回傳 0–360° 表示，optimizer 不在週期邊界硬截 phase；下降座標不用由呼叫端翻轉。
- [`base.fit_func`](base/base.py) 將已知資料不足與 `curve_fit` 不收斂報為 `AnalysisFailed`，不以初猜冒充 fit。Cosine 初值無法從資料建立、或 Rabi 無有限正 π 座標，也不發布估計。非法輸入仍是 `ValueError`，model callback 的錯誤原樣傳出。不把 Minuit 診斷或共振 joint-refinement 的 `ValueError` 當成同一套失敗契約。
- ALLXY 的模型不含 T1/T2 衰減；回傳的中心和帶符號 contrast 才是擬合量，不能用觀測 extrema 代替。零 contrast 不擬合，數值失敗不回退。

## 單發 IQ

[`singleshot`](singleshot.py) 以 histogram bin 內積分求 conditional probabilities，不用 bin-center PDF 當成機率。GE histogram fitter 回報物理 g/e 順序；固定 population 和 covariance 也在同一座標。使用 `Align T1` 時 ratio 真正固定，零也是可用的固定值。Optimizer 失敗不當成校準。

[`singleshot_rabi.fit_rabi_joint`](singleshot_rabi.py) 接受 raw-IQ sweep，以共享 PCA 軸、固定 histogram bins 與 multinomial likelihood 同時擬合讀出及布居。Gain 軸應明確停用 decay。[Pulse 前與零座標的區別](../README.md#singleshot-初態與-joint-fit)說明 initial state 和 phase 的讀法。完整 `RabiJointFitResult` 可算曲線與 covariance；`summarize_rabi_joint_fit` 保留具名估計、標準誤差、校準與 validity，不保留逐點資料、完整 covariance，也不重擬合。只有 backend valid 且中心、半徑、confusion matrix 都有限，才可提出校準。

## Phase regressions

兩個入口用 degrees，caller 決定資料如何分組、選 slice，以及校準的符號與圖形。

| 入口 | 估計與限制 |
| --- | --- |
| [`fit_phase_modulation`](phase_modulation.py) | 擬合 `A + B cos(phase) + C sin(phase)` 對 squared rates 的關係。秩不足或調變小到捨入為零時，沒有可估的最大相位。 |
| [`fit_phase_line`](phase_line.py) | 按 360° unwrap 後做加權直線擬合；相鄰差半圈有歧義。Covariance 用絕對量測變異，不作 residual scaling。 |

## Randomized benchmarking

| 輸入 | 入口與結果 |
| --- | --- |
| Reference IQ，`(seed, 1, depth)` | [`analyze_reference_rb`](rb.py) 回傳 decay、error per Clifford 與 95% seed-bootstrap 區間，不填 interleaved 欄位。 |
| Matched reference／interleaved IQ，`(seed, 2, depth)` | [`analyze_irb`](rb.py) 回傳共用投影、兩條 decay、d=2 ratio 與 95% seed-bootstrap 摘要。須至少四個不同 depth、兩個成對 seed、100 次 bootstrap；成功 draws 少於 90% 會報 `AnalysisFailed`。負 error 或超出 [0,1] 的 fidelity／區間不裁切。 |
| 尚未收齊的一臂或兩臂 IQ | [`project_arm_means`](rb.py) 用已有資料作圖，不擬合或 bootstrap。 |
| Survival 與標準誤，`(seed, 2, depth)` | [`seed_statistics`](rb.py) 聚合有效 seeds；標準誤由呼叫端計算，須為正的有限值，不改變 seed 權重。讀出修正後的 survival 可以超出 [0,1]。 |
| 一臂多個起始態的 means／errors，`(state, depth)` | [`fit_state_decay`](rb.py) 各態共用 decay，各有自己的 amplitude 和漸近值。Reference 與 interleaved 沒有共用參數，各呼叫一次。 |

最終擬合只使用所有所需臂與 depths 都有限的 seeds，seed 等權；不要用逐格刪除破壞 matching。單 qubit RB 與 IRB 結果的 `seed_std` 是跨 seed 樣本標準差，供作圖，不是 shot SEM。Live 可用未完備格子，少於兩個 seed 的標準差為 NaN。[ADR-0085 的 RB 統計分工](../../../../docs/adr/0085-numerical-fitting-owners.md) 說明保留缺格、herald 與 d=4 解讀由呼叫端負責。

## Peak candidates

[`detect_peaks`](peaks.py) 需要有限、同形的一維 float64 座標和正向投影訊號。座標嚴格單調，負向特徵先翻號。Prominence 用訊號全距比例，distance 用座標單位。候選按 prominence 排序，不代表第一個必是主峰。`truncated=True` 表示半高交點超出掃描窗，寬度只描述窗內部分。SNR 與寬度是統計篩選；短序列、相關雜訊或訊號佔滿窗口時，不可由門檻推斷誤報數。

[`spectrum.fit_spectrum`](spectrum.py) 以 MHz 座標擬合 Lorentzian 或 sinc。預設選最顯著候選或靠近指定中心的候選，以鄰峰中點隔離；無合格峰時報 `NoPeakCandidate`，它是 `AnalysisFailed` 的子類別；有效樣本不足六點時報 `AnalysisFailed`。`local_peak=True` 只保留 SNR 門檻，改用附近局部峰和局部窗口。不會因指定中心附近沒峰而改擬合遠處的峰；補足最近六點時可跨鄰峰中點。`SpectrumFit.fwhm` 是擬合主峰的半高全寬，不是候選寬度。`SpectrumFit.evaluate` 只在實際 fit 的範圍求值，不重擬合、不外推。此函式與 [Notebook 能譜精修的同名 `fit_spectrum`](../../notebook/analysis/fluxdep/README.md#能譜搜尋與微調) 不同。

## 電延遲與共振背景

[`resonance`](resonance/__init__.py) 的 `HangerModel.fit` 與 `TransmissionModel.fit` 可分別開啟乘法 log-amplitude slope `g`（MHz⁻¹）與二次 phase `c`（rad/MHz²）。它們以共振頻率為中心；`a0` 是該處複數 scale，線性 phase 仍只由 `edelay` 表示。此背景不表示 additive leakage、Fano path 或另一個線性 delay。兩項皆關時用 sequential circle/phase 路徑；啟用任一項即以 raw IQ 做 joint refinement，從圓擬合與幅度的谷或峰兩個起點各擬合一次，取殘差較小的結果。兩次都因 optimizer 失敗、非有限或貼界而不可用時報錯，不回退到初值。Hanger 的 inverse internal loss 不為正時可保留 fit，但 `Qi=None`、`qi_status="model_incompatible"`，不能將其當數值顯示或寫回。

[`find_edelay_branch`、`align_uniform_edelay_aliases`](resonance/base.py) 的 delay 用頻率反單位。等距網格辨識不了相隔 `1/Δf` 的候選；多 trace 用同一個 alias 分支比較，不平均跨 branch cut 的 delay。非等距會有限搜尋；碰到搜尋界或資源限制會拒絕結果，近 tie 可警告後回傳分數最高的分支，不是唯一物理 delay 的證明。

## Hanger 投影擬合

[`HangerModel.fit_projected`](resonance/hanger.py) 要至少九個有限、嚴格單調的頻率及同形 raw complex IQ，MHz 對應 µs。此入口擬合自由 delay 與 log-amplitude slope，固定二次 phase 為零。若單 pole 無法和背景分開、掃描不夠寬或不夠密、競爭解無法區分共振形狀、或模型／optimizer 無有效結果，就報 `ValueError`，不回退 sequential。`params` 可用於 `HangerModel.calc_signals` 與 `visualize_fit`。

`delay` 診斷分成等距 `uniform_alias`、搜尋仍有歧義的 `ambiguous_searched_branches`、搜尋範圍內已區分的 `best_searched_branch`。候選接近、碰到搜尋界，或在搜尋上限內證實漏點網格仍有等價 delay，都屬於歧義。只有非等距分支已區分且無 `prior_conflict` 才標 `identifiable`。這不保證物理校準，prior 衝突也不否決共振。等距格的等價 delay 改變 `a0` 的 phase 表示，不改原取樣點 IQ；格點之間不必一致。[投影擬合討論](../../../../docs/discussions/2026-11-30-onetone-hanger-projection.md) 說明為什麼實驗限制採用範圍和 delay 寫回。

## Two-pole IQ fitting

[`fit_two_pole`](resonance/two_pole.py) 同樣需要至少九個嚴格單調的 MHz 與有限複數 IQ 配對。呼叫端選 Hanger 或 Transmission、兩個背景選項及可選 delay seed。Seed 限定分支，不固定 delay。兩條響應共用背景、FWHM 與複數共振增益。

`TwoPoleOptions.fitted_reals` 計入兩個中心、共同線寬、一個獨立權重、delay 及複數係數。Transmission 有一個複數係數，合計 7 個實參數。Hanger 多一個直接路徑係數，合計 9 個。振幅斜率和相位曲率各啟用一項就再加 1。

只有 `resolved` 才回傳按頻率排序的 `centers_mhz` 與 `weights`，並允許 `predict_pole`。拆不開仍可 `predict` 整條 IQ，FWHM 只供點估計。若連總擬合都無法估計，例如 IQ 在捨入精度內只含直接路徑，就報錯，不回退成 One pole。

拆分以同一殘差預算排除單有效 pole、替代中心／權重與競爭極小值，profile 未收斂也不拆分。預算用三自由度卡方 99% 分位數乘每 quadrature 的共同變異估計。中心 ±1/4 間距、權重 ±15 個百分點用來檢查穩定性，不是對最佳權重與間距的門檻。規則假設各點和 quadrature 的誤差獨立、同變異且近似高斯；退化模型下這不是 p 值、信賴區間或實機通用門檻。[Two poles 討論](../../../../docs/discussions/2026-12-04-onetone-two-pole-analysis.md) 說明拆分及不寫回的理由。

輸出 delay 僅在已驗證的格點 aliases 間選絕對值最小者，等距取負；它不是實際 cable delay。在原點位 `predict` 應保留同一 IQ，別比較不同 delay 代表在點間的相位。與 [One pole 投影擬合](#hanger-投影擬合)的 branch 診斷不可互換。
