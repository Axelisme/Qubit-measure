# `simulate/fluxonium` 模塊重點文檔

**讀者：** framework-dev、agent。Fluxonium 能譜、色散與 predictor 的數值工具。

基於 [scqubits](https://scqubits.readthedocs.io) 的 Fluxonium 量子比特數值模擬工具集,提供能譜、色散位移、矩陣元、相干時間與實驗參數預測等計算。

所有 scqubits 相關 import 皆採 **lazy import**,避免模塊載入時的冷啟動開銷。

## 核心慣例

- **`params: tuple[float, float, float]`** — `(EJ, EC, EL)`,單位 GHz。
- **`flux` / `fluxs`** — 歸一化磁通 Φ/Φ₀(0.5 為半通量點)。
- **`bare_rf`** — 裸諧振腔頻率 (GHz)。
- **`g`** — qubit-resonator 耦合強度 (GHz)。
- **時間單位** — ns;溫度 `Temp` 單位為 K。
- 回傳中含 `spectrum_data` / `sweep` 物件時,可回填至後續呼叫以重用本徵分解,避免重算。

---

## 子模塊一覽

### `model.py` — 單 fluxonium 演化與讀出模型

`SingleFluxoniumModel` 在 DC 磁通選定最低 retained 能階，將 oscillator 算符一次投影到
固定空間。`hamiltonian`、`eigensystem`、`charge_operator` 與 `FluxExpansion` 共用這個座標；
動態磁通不重新截斷 native 空間。`model_source` 提供 Gibbs 初態與各量化磁通的
`SecularModel`，直接交給 `simulate.evolution`，不替引擎選 kernel。

`FluxoniumNoise` 以常數 Q、quasiparticle fraction 與 echo flux noise 描述獨立 loss。
Directional rates 重用既有 coherence helper 的 `total=False`，不把 equilibrium T1 當成
單向 jump。`DispersiveResonator` 的線寬是 photon decay rate κ，單位 ns⁻¹。
Purcell 為每對保留能階計算雙向率。0↔1 保留原本用 native cutoff 40、
10 個 qubit 態與 10 個 Fock 態算出的總率。其他躍遷用保留能階與 6 個 Fock 態
（光子數 0–5）做 dressed 計算。DC 時共用讀出光子數上限使用的能譜、電荷矩陣與腔參數。
非 DC 時將同一個電荷矩陣旋轉到當下的本徵基底，不建新的 native 電荷矩陣。
模型依 qubit 能隙與溫度分配每對總率，以維持 Gibbs 細緻平衡。腔 Fock 態不進演化 Hamiltonian。
Colab 使用 `27ba6e93a` 的 single、six Q1–Q6 與 integer 預設 YAML，各取一個預設 DC 點。
比較 6 與 7 個 Fock 態的完整 Purcell 有向率矩陣，不排除極小非零率。
最大相對差為 0.131%，出現在 six Q5。0↔1 保留原截斷，不隨這次比較改變。
`5944106ba` 採用 6 個 Fock 態作為預設。此結果不保證其他磁通或耦合也收斂。原始量測紀錄未入庫。
殘餘熱光子的 pure dephasing 使用既有 dephasing 工具。
`readout_frequencies_ghz` 回傳 DC 狀態順序的絕對 dressed 腔頻，不負責 ADC 校正。
Model 保留各 flux 的本徵系統與 resonator 的 dressed 腔頻，公開方法仍回傳獨立陣列。
這些資料不含損耗。每次建立 `model_source` 都綁定本次 noise，重新建立 directional rates
與 dephasing，不從舊 source 借用 dissipative model 或 density。
Caller 在溫度、DC、truncation 或其他結構設定改變時建立新 Model。

`joint_resonator_model(level, resonator, drive_operators_ghz=..., photon_cutoff=3,
noise=...)` 使用公開 `simulate.resonator_mode.build_resonator_mode`。
它傳入完整 native cutoff 的 Hamiltonian、charge coupling 與 intrinsic T1 rates，
一次對角化後保留 `q < retained_levels`、`k < photon_cutoff` 的 dressed 態。
具名 drive 必須是 native oscillator 座標的 Hermitian 矩陣，不是
`charge_operator()` 回傳的 retained DC 矩陣。
回傳的 `ResonatorModeResult.label_to_index[(q,k)]` 用來定位初態與 dressed 躍遷；
呼叫端不重建標籤或自行投影 dissipator。
不唯一或 overlap ≤0.5 的標籤、無效輸入會 raise `ValueError`。

Joint 路徑保留 `FluxoniumNoise` 的 capacitive、inductive 與 quasiparticle T1，
但不另加 qubit-only 路徑的 Purcell 率或殘餘熱光子 dephasing。
它忽略 `resonator.thermal_occupation`，pure dephasing 為零，`noise.aphi` 不進此模型。
這避免把 explicit resonator 的損耗算兩次；不表示支援熱光子。
`secular_model`／`model_source` 仍使用半古典 cavity 讀出。
N=4 的 joint 能量差 `E(q,1)-E(q,0)` 與同 cutoff 的
`readout_frequencies_ghz` 使用同一 Hamiltonian。
轉接與 loss 投影屬數值模擬組合，遵循 ADR-0072；evolution 只接收公開模型紀錄，
遵循 ADR-0078。

`operators.py` 提供 cutoff-aware `calculate_eigensystem` 與
`calculate_oscillator_operators`。後者回傳原生 H_LC、帶 EJ 的 cos/sin 算符與完整 charge；
它們不含固定 DC 的投影。Native cutoff 與 retained 能階數控制不同誤差，caller 必須各自
驗證。EJ/EC/EL=4/1/1 GHz、cutoff=40、DC=0.5 的固定投影，在 [0.5,0.7] Φ₀ 範圍，
保留 21 態可使最低三個絕對能量對 native 對角化的最大誤差低於 10 kHz。
這不是更高能階或更遠磁通的精度保證。

### `energies.py` — 能譜

- `calculate_energy(params, flux, cutoff=40, evals_count=20)` — 單一磁通點的能階。
- `calculate_energy_vs_flux(params, fluxs, ..., spectrum_data=None)` — 沿磁通掃描的能譜。內部利用 Φ₀ 週期性與鏡像對稱 (`flux` mod 1, 折疊至 [0, 0.5]) **去重後計算**,再還原到原 flux 順序以加速。

### `matrix_element.py` — 算子矩陣元

返回 `[:return_dim, :return_dim]` 區塊;支援帶入預算好的 `esys` / `spectrum_data` 以重用本徵分解。

- `calculate_n_oper` / `calculate_n_oper_vs_flux` — 電荷算子 `n`。
- `calculate_phi_oper` / `calculate_phi_oper_vs_flux` — 相位算子 `φ`。
- `calculate_sin_phi_oper` / `calculate_sin_phi_oper_vs_flux` — `sin(αφ/2 + β)`,用於雜訊模型與特殊耦合。
- `calculate_system_n_oper_vs_flux` — 在 **qubit+resonator 聯合 Hilbert space** 中計算 n 算子的 dressed 矩陣元,使用 `identity_wrap` 把子系統算子提升到整個空間。

`*_oper_vs_flux` 依賴 scqubits 回填 `matrixelem_table`；若 scqubits 未產生矩陣元，函式立即回報錯誤。`calculate_system_n_oper_vs_flux` 對 sweep 中新增的 `n_oper` 也做存在性檢查，dressed index 無法標記時 raise `DressedLabelingError`，並在回傳前正規化成 `complex128` ndarray。

### `dispersive.py` — 色散位移 / chi

所有 sweep 函式共用 `ParameterSweep` + `labeling_scheme="LX"` 做 dressed-state 標記。

- `calculate_dispersive(params, flux, bare_rf, g)` — 回傳 `(rf|0⟩, rf|1⟩)`,由 dressed 能量差得到；scqubits 無法標記 dressed state 時 raise `DressedLabelingError`，錯誤訊息包含 bare state 與 flux。
- `calculate_dispersive_sweep` — 通用 sweep 介面,透過使用者傳入的 `update_fn(fluxonium, param)` 更新系統。
- `calculate_dispersive_vs_flux` — 上述的 flux-sweep 特化。
- **`calculate_dispersive_vs_flux_fast`** — scqubits-free 的 numpy 等效,**~9x**(繞過 `ParameterSweep`)。複用 `energies.py` 的 cos/sin 預算技巧算裸 fluxonium evals+evecs,組 composite `H_res⊗I + I⊗H_qub + g(a†⊗n+a⊗n†)` 對角化,dressed (0/1,i) 用 **bare-product-state overlap argmax** 標記。**逐點對齊 `calculate_dispersive_vs_flux` 到 0.00000 MHz**(含 avoided crossing,見 `tests/simulate/fluxonium/test_dispersive_fast.py`)。labeling 撞號則 raise `DressedLabelingError`;`prediction.py` 的 engine 負責 normal-path fallback。低能態 + dispersive regime(g 小)labeling 乾淨;強耦合/密能級才可能撞。res_dim/qub_dim 預設為 4/15。`calculate_dispersive_vs_flux` 供 notebook 與 fallback 使用。
  - **flux-independent operators 用 `_fluxonium_operators` @lru_cache(params,cutoff,dim)**：`cos_phi_operator`/`sin_phi_operator` 走 scipy `cosm`/`sinm`(各一次 `expm`),fresh `Fluxonium` 每次 ~84ms;memoize 後重複呼叫(GUI live tuning 拖 r_f/g、sample 單點)只跑 per-flux recombination+eigh(~1ms/flux)。回傳是 cache 自有 array,**caller 不可 mutate**(fast 路徑只讀)。numerically identical(只 memoize)。
- `calculate_chi_sweep` / `calculate_chi_vs_flux` — 直接回傳 scqubits 的 `sweep["chi"]`(subsys1=fluxonium, subsys2=resonator)。
- 注意 dispersive vs chi 兩組函式在 `HilbertSpace` 中 **subsys 順序相反**(dispersive 是 `[resonator, fluxonium]`,chi 是 `[fluxonium, resonator]`)。

### `coherence/` — T1 與 Purcell

- `calculate_eff_t1(_with)` / `calculate_eff_t1_vs_flux(_with)` 包裝 scqubits，回傳 physical ns。`_with` 接受既有 Fluxonium 與 eigenpairs／spectrum data，供重用本徵分解。
- `calculate_eff_t1_fast` / `calculate_eff_t1_vs_flux_fast` 使用快取算子與批次 numpy 計算，和 slow 路徑使用相同的物理 rates，`T1 = 1/Σrate`。支援 capacitive、inductive、charge impedance、flux bias line 與 quasiparticle channels。Fast 固定 `total=True`；不支援的 channel／options 直接報錯，需要單向 rate 時使用 slow 路徑。
- `calculate_eff_t1_vs_flux_fast` 的 Temp 可為 scalar K 或與 flux 等長的固定逐點 K 陣列。陣列必須一維、正值且 finite；scalar 保留零溫極限。輸出依輸入 flux 順序對應；溫度形狀或值無效時在 eigensolve 前拋出 `ValueError`。此數值入口不讀溫度檔案、不做頻率內插。
- `calculate_manifold_t1_vs_flux_fast` 以所有 retained 能階的 directional rates 求 population-decay modes。初態是 Gibbs 布居交換 0、1，observable 為 `1-p0`。每個 flux 回傳按 signed amplitude 降序的 `list[Mode(t1_ns, amplitude)]`，排除平衡模後歸一，不合併模，也不選主次模。溫度與五種 channel options 沿用 pair fast path，純 dephasing 不進 rate matrix。完整契約見 [coherence](coherence/README.md)。
- Loss spectra 由 `simulate.spectra` 提供，與 joint directional baths 共用。Pair lifetime 合併兩方向，manifold 則保留每個方向建立 population generator；兩者都不把 equilibrium rate 當單向 jump。預設 Q 與 scalar／array、callable options 不變。
- 絕對單位由 SI LC energy lifetime 與 raw scqubits regressions 驗證，fast／slow 相等不是唯一 oracle。半通量附近 matrix element 可能因 parity 消失，應比較接近零的 rate，不能只比較巨大 T1 的相對差。
- `calculate_purcell_t1_vs_flux(..., progress=True)` 是 0↔1 的 pair lifetime：對 e→g 與 g→e 分別做腔熱平均，再回傳 `T1=1/(Γeg+Γge)`，單位 ns。不含經高能態的 leakage。
  - `coherence.purcell.dressed_purcell_rates` 接收同一套 `(qubit, photon)` 標籤的 dressed energies 與腔降算符，回傳 `R[target,source]`，單位 ns⁻¹。所有標籤都要有有限的 dressed energy，NaN 會拋出 `ValueError`。這裡的 `kappa_per_ns` 是 decay rate κ，與下述 pair helper 的輸入單位不同。
  - 底層 module-public `purcell` 仍回傳指定 initial→final groups 的 directional escape lifetime。高階 sweep 重用同一本徵分解求兩個方向，再合併 rates。
  - `kappa` 是 linewidth κ/(2π)，單位 GHz；rate 使用 `2π kappa`，單位 ns⁻¹。
  - 熱人口使用 `hν/(k_B T)`。依 dressed-state energy difference 篩選 bath 方向，這與 qubit e→g／g→e 方向不同。能量上升取 a† 的矩陣元平方並乘 n_B，下降取 a 的矩陣元平方並乘 n_B+1；零溫仍保有允許通道的 spontaneous decay。
  - 保留原 frequency-selected bath 模型，不改成完整 `X=a+a†`。Creation／annihilation 的矩陣元取絕對值平方，熱因子另乘在 rate 上。
  - `progress=False` 暫時關閉 scqubits sweep progress，結束後恢復。
- 單位與模型取捨見 [ADR-0071](../../../../docs/adr/0071-coherence-units.md)。舊 fitted Q／x_qp 需重新擬合或審核，不自動換算歷史資料。

### `prediction.py` — `FluxoniumPrediction` engine

Prediction policy 由本模組擁有。GUI/session/notebook adapter 使用 engine，不各自重寫 fallback 或 cache identity。

- `PredictionResolution(qub_dim, qub_cutoff, res_dim)` — typed Hilbert-space resolution;GUI adapter 固定用 app default,notebook/tests 可注入。
- 所有 query 直接收 reduced flux φ，單位 Phi0。儀器座標換算只在 `analysis.flux`，engine 不保存仿射參數。
- `FluxoniumPrediction.predict_dispersive(...)` — 包 fast path + scqubits fallback,回傳 `DispersivePredictionResult(lines, backend)`;`used_fallback` 是輕量 provenance,GUI normal path 不需 catch `DressedLabelingError`；只在 fast dressed labeling 失敗時 fallback，scqubits 或輸入錯誤仍傳給 caller。
- `FluxoniumPrediction.bind_flux_axis(fluxs)` — 建 `FluxoniumPredictionSession`,axis copy 由 engine 持有,cache key 只含 `(g, bare_rf, return_dim)`;controller 在 params/axis 變化時重建 session。
- `predict_frequencies_mhz` / `predict_matrix_elements` — session predictor dialog 的批次曲線 helper,在同一個 reduced-flux grid 上以一次 sweep 計算多 transition。

### `predict.py` — `FluxoniumParams` 與 `FluxoniumPredictor`

SQUID transmon 的 `TransmonParams` 與 `TransmonPredictor` 在 `simulate/transmon/`，
共用 `simulate.predictor` 的中性 query 契約。`simulate.parameters` 列出可選模型名稱。

`FluxoniumParams` 只含 EJ／EC／EL，單位 GHz。省略或 null 保持未知。
`from_mapping()` 拒絕未知欄位、bool、非數字與非有限值。`to_dict()` 回 detached
`FluxoniumParameterValues`，保留 None。`missing()` 列缺項，
`build_predictor()` 只接受完整且有效的能量，每次建立獨立模型，不改來源。

- 建構 `FluxoniumPredictor((EJ, EC, EL))`。讀檔由
  `resources.predictor_file.load_predictor_file` 處理；numeric model 不讀 storage。
- `predict_freq(cur_flux, transition=(0,1))` 回 MHz，輸入支援 scalar 或 array。
  兩者都委派到 engine 的批次路徑。Reverse transition 保留帶符號頻差。
- `predict_matrix_element(cur_flux, transition, operator="n"|"phi")`
  回絕對矩陣元，scalar／array 都委派到 engine。這個 facade 只支援 level 0、1，
  高 level 以 ValueError 拒絕。Batch `predict_matrix_elements` 支援更高 level。
- `calculate_offset_correction(cur_flux, cur_freq, transition)` 以精確頻譜反解。
  cur_flux 含 caller 的目前 offset，cur_freq 是量到的 MHz。
  回 `CalibrationResult(offset_correction, frequency_mhz, clamped)`，
  correction 是應加到目前 offset 的 Phi0 修正量，不是儀器偏壓。
  枚舉所有根與週期／鏡像等價解，選絕對值最小的修正量。
  不可達目標回全域最近的實際頻率，clamped=true，同距選最小絕對修正量。
  可達時 clamped=false。無效輸入拒絕，數值失敗傳遞。
  分支掃描與容差見 [transmon 數值政策](../transmon/README.md#calibration)。
- `clone()` 建立能量相同的新實例。修改 clone 的 params 不影響原實例。

### `physical_fit.py` — Reduced-flux local fit

`FluxoniumModelSnapshot` 保存 GHz 能量與以 Φ0 計的 `offset_correction`。
`fit_local_fluxonium_model` 的量測點是 `(φ, frequency_mhz)`，不接受儀器座標。
擬合在目前能量與 correction 附近進行；`offset_correction_span` 是 Φ0 範圍。
恢復 snapshot 後，先把 correction 加到輸入 φ，再查詢 `make_predictor()` 的數值模型。
儀器 frame 與 correction 的 native bias 換算由 caller 經 `analysis.flux` 承擔。

### `branch/` — 額外模擬

`floquet.py`, `full_quantum.py`(本 `__init__` 未匯出,屬實驗性/特殊用途)。

`full_quantum.py` 的 branch population helpers 要求 caller 明確傳入 positive `upto`;不提供預設 photon cutoff,避免省略參數時才在 runtime 以無效預設值失敗。

floquet 效能要點(design search 的 snr stage 主成本即在此):
- `FloquetBranchAnalysis` / `FloquetWithTLSBranchAnalysis` / `FloquetDualCouplingBranchAnalysis` 共用 private base class 內的 branch-following、quasi-energy 與 population 計算；子類只定義 drive Hamiltonian、drive args 與 bare label state。
- **photon 層刻意 serial**:單個 FloquetBasis 建構 ~3ms,低於 joblib loky dispatch overhead,
  平行反而慢 1.6x。平行度放在呼叫方的 **cell 層**(design/search.py `calculate_snr` 的
  `Parallel(n_jobs=-1)`),勿在 photon 層加回 joblib。
- **solver options 可注入**:analysis 類別 `__init__(solver_options=None)` 預設 = qutip 預設
  (bit-exact,mist overlay 呼叫方不受影響);**snr 入口**(`calc_branch_infos`/`calc_ge_snr`/
  `snr.calc_snr`)預設 `SNR_SOLVER_OPTIONS`(rtol=1e-3/atol=1e-5,snr[-3] rel_err ~6e-5,
  崩潰邊界在 rtol≥5e-2),傳 `None` 回嚴格。`calc_branch_infos_with_tls` 預設嚴格(餵 mist
  精度敏感分析)。
- **微擾 TLS 掃頻**(`calc_floquet_fourier_melem` / `calc_tls_resonance_map`):對已算好的
  無 TLS `fbasis_n` 做純代數後處理,以 Lorentzian 加權 `|g_tls·M_k|²` 對 E_tls 軸免費掃頻,
  此代數後處理可產生整條 E_tls 掃頻結果。
  map 的 argmax 由最強矩陣元的 pair 支配,判讀特定過程(如 e→g+TLS↑ 的 `(1,0)` pair)時
  應限縮 `branch_pairs` 而非直接取全域 argmax。Fourier 取樣會先預熱 requested time 的
  qutip propagator cache,使 cold/warm `FloquetBasis.mode(t)` 呼叫使用同一組 cached propagator；
  跨呼叫比較矩陣元時仍需保留 qutip solver 容差。Fourier matrix element 的
  mode-stack / `einsum` / mean 邏輯由 shared helper 擁有,單點 `calc_floquet_fourier_melem`
  與 TLS resonance map 共用同一套 sampled-mode 後處理；TLS map 只在外層預先建立
  harmonic phase arrays。
- 結果 **bit-exact deterministic**(同參數重跑 spread=0),golden 測試見
  `tests/simulate/fluxonium/branch/test_floquet.py`；TLS / dual-coupling 路徑也有小維度 characterization 測試。strict path golden 對目前
  Python / numpy / qutip / BLAS 組合敏感；依賴組合改變導致 ULP 級漂移時，重錄 golden 並保留
  `abs=1e-12`，不要用放寬 tolerance 掩蓋演算法變動。
- 呼叫方契約:design/search 的 `calculate_snr` **只算 `valid==True` 列**(其餘 NaN),
  必須在 `avoid_*` cheap filter 之後呼叫(design.md 已同步順序)。

---

## 典型使用流程

```python
from pathlib import Path

from zcu_tools.analysis.flux import flux_from_device_values
from zcu_tools.resources.predictor_file import load_predictor_file
from zcu_tools.simulate.fluxonium import (
    calculate_energy_vs_flux,
    calculate_dispersive_vs_flux,
    calculate_eff_t1_vs_flux,
)

params = (EJ, EC, EL)
spec, E = calculate_energy_vs_flux(params, fluxs)             # 重用 spec
rf0, rf1 = calculate_dispersive_vs_flux(params, fluxs, rf, g)
t1 = calculate_eff_t1_vs_flux(fluxs, noise_channels, T, params)

predictor_file = load_predictor_file(Path("result/Q1/predictors/default.json"))
predictor = predictor_file.params.build_predictor()
frame = predictor_file.flux.to_frame()
phi = flux_from_device_values(frame, device_values)
f01 = predictor.predict_freq(phi)                              # MHz
```

## 效能 / 數值注意事項

- 能譜/矩陣元計算成本隨 `cutoff`, `evals_count`, `res_dim × qub_dim` 顯著上升;預設值已在準確度與速度間取平衡,調整前先確認。
- `calculate_energy_vs_flux` 的去重邏輯 **只對 `fluxs % 1` 後落在 [0, 0.5] 的範圍有效**;若需要跨週期非對稱量(如電流偏移),先用 `analysis.flux` 換算儀器座標，predictor 只收 reduced flux。
- sweep 類函式透過 `scq_settings.scq_progress(progress=progress)` 暫時切換 `scq_settings.PROGRESSBAR_DISABLED`,可藉 `progress=False` 靜音；中途例外會還原全域設定。
- `_with` 變體能大幅降低批次呼叫成本 — 優先使用。
