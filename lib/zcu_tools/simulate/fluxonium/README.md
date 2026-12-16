**讀者：** framework-dev、agent。選擇 fluxonium 的頻譜、擬合、損耗、演化與讀出模型入口。

# Fluxonium 數值模型

`params` 是 `(EJ, EC, EL)`，單位 GHz。`flux` 是 Φ/Φ₀，`0.5` 是半通量點；裸腔頻率 `bare_rf` 與耦合 `g` 也用 GHz。scqubits 按需載入。單位與損耗見 [ADR-0071](../../../../docs/adr/0071-coherence-units.md#共用單位契約)；[ADR-0072](../../../../docs/adr/0072-module-boundaries.md#模組定位)區分數值模型與儀器座標、資料儲存；[ADR-0078](../../../../docs/adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)界定演化交接。

## 頻譜與矩陣元

| 要算的量 | 入口 |
| --- | --- |
| 能階 | [`calculate_energy`／`calculate_energy_vs_flux`](energies.py)。Sweep 依週期與鏡像折疊到 `[0, 0.5]` 去重，結果還原輸入順序。 |
| `n`、`φ`、`sin(αφ/2+β)` 的矩陣元 | [`matrix_element.py`](matrix_element.py) 的單點及 `*_vs_flux` 入口。帶入 `esys`／`spectrum_data` 可重用本徵分解；需要腔與 qubit 的聯合空間時用 `calculate_system_n_oper_vs_flux`。缺矩陣元會報錯，dressed 標記失敗拋 `DressedLabelingError`。 |
| Dressed 腔頻率 | [`calculate_dispersive`](dispersive.py) 算單點，`calculate_dispersive_sweep` 接自訂更新函式，`calculate_dispersive_vs_flux` 掃磁通。`calculate_dispersive_vs_flux_fast` 用 product-state overlap 標記，撞號時拒絕；需要自動 fallback 時用 [prediction engine](#predictionpy--fluxoniumprediction-engine)。 |
| scqubits 的 `chi` | [`calculate_chi_sweep`／`calculate_chi_vs_flux`](dispersive.py)。子系統順序是 `[fluxonium, resonator]`，與 dispersive helper 相反。 |

週期與鏡像只用於有這些對稱性的數值頻譜，不會替儀器電流或偏移量對齊座標。增大 oscillator cutoff、能階數或 qubit×腔的維度前，分別核對誤差與成本。[`scq_progress`](scq_settings.py) 暫設 scqubits 全域進度旗標（`progress=False` 為關閉），例外也會還原。色散 fast path 的 flux-independent 算符依 `(params, cutoff, dim)` 重用，快取陣列不得改寫。速度與舊測例見[當時的色散比較](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/fluxonium/README.md#dispersivepy--色散位移--chi)。

<a id="predictpy--fluxoniumparams-與-fluxoniumpredictor"></a>

## Predictor 與局部擬合

[`FluxoniumParams`](predict.py) 只含 EJ／EC／EL，`None` 表示未知。`from_mapping()` 拒絕未知欄位、bool、非數字與非有限值；`to_dict()` 回獨立資料。`build_predictor()` 需要完整且有效的能量，每次建新模型。讀檔由 [`load_predictor_file`](../../resources/predictor_file.py) 負責；由裝置值查頻率時先用 [`analysis.flux`](../../analysis/flux.py) 轉成 reduced flux。

`FluxoniumPredictor.predict_freq` 接 scalar 或 array，回 MHz，反向躍遷保留符號。`predict_matrix_element` 回 `n` 或 `phi` 的絕對矩陣元，只接受 0、1 能階；較高態用批次 `predict_matrix_elements`。批次頻率 `predict_frequencies_mhz` 與矩陣元查詢都保留輸入 flux 和躍遷順序。`clone()` 建立能量相同的獨立模型。

從量測 MHz 反解 Φ₀ 修正量用 `calculate_offset_correction`；套用方式、分支選擇與不可達目標見[共用校準契約](../transmon/README.md#calibration)。要同時局部擬合能量與偏移，用 [`fit_local_fluxonium_model`](physical_fit.py) 交入 `(φ, frequency_mhz)` 資料。恢復 `FluxoniumModelSnapshot` 後，先將其 `offset_correction` 加到 φ，再用 `make_predictor()` 查詢。

<a id="predictionpy--fluxoniumprediction-engine"></a>

## 批次預測與 fallback

[`FluxoniumPrediction`](prediction.py) 接受 `PredictionResolution(qub_dim, qub_cutoff, res_dim)`。`predict_dispersive` 回 `DispersivePredictionResult(lines, backend)`；`used_fallback` 可辨認來源。只有 fast path 的 `DressedLabelingError` 觸發 scqubits fallback；輸入錯誤和 fallback 本身的失敗不吞掉。`bind_flux_axis(fluxs)` 建立持有軸副本的 session，在該軸上以 `(g, bare_rf, return_dim)` 重用結果。參數或軸變更時重建 session。

<a id="modelpy--單-fluxonium-演化與讀出模型"></a>

## 固定座標的演化與讀出

[`SingleFluxoniumModel`](model.py) 在 DC 磁通取最低 retained 能階，用同一固定投影表示 Hamiltonian、charge 與 `FluxExpansion`。動態磁通不重新截斷 native 空間。`model_source` 提供 Gibbs 初態與各量化磁通的 `SecularModel`，不選 kernel；每次重綁 noise 都重新建率與退相干，不借舊 density。Model 可重用本徵系統與 dressed 腔頻，公開方法回獨立陣列；DC、溫度、truncation 等結構參數改變要建新 Model。

`FluxoniumNoise` 提供 intrinsic loss 與 echo flux noise；用方向率做 jump，不把平衡 T1 當成單向率。`DispersiveResonator` 不加光子態到 Hamiltonian。`readout_frequencies_ghz` 回 DC 能態順序的絕對 dressed 腔頻。Purcell 的 0↔1 總率採 native cutoff 40、10 個 qubit 態和 10 個 Fock 態；其他 retained 躍遷用 6 個 Fock 態（0–5）。模型以 qubit 能隙與溫度分配每對總率以維持 Gibbs 細緻平衡。殘餘熱光子另給 pure dephasing。Native cutoff 與 retained-level 數控制不同誤差，須分別驗證；[固定 DC 的 Fock 與投影測例](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/fluxonium/README.md#modelpy--單-fluxonium-演化與讀出模型)不是其他磁通或耦合的收斂證明。

需要顯式光子態時改用 `joint_resonator_model`，把具名 Hermitian drive 矩陣放在完整 native oscillator 座標，不用 `charge_operator()` 的 retained 矩陣。它保留 `q < retained_levels`、`k < photon_cutoff` 的 dressed 態；用[共用 resonator builder 的標籤查法](../README.md#quantum-resonator-mode)定位，不重做標籤或損耗投影。此路徑保留 intrinsic T1，不另加 qubit-only Purcell 或熱光子 dephasing；`thermal_occupation`、`noise.aphi` 不進模型。與 `readout_frequencies_ghz` 比腔頻時，須比同一 Fock cutoff 的 dressed 能量差。

<a id="coherence--t1-與-purcell"></a>

## T1 與 Purcell

本徵損耗選 [coherence 的 pair、manifold 或方向率](coherence/README.md#pair-與-manifold)。讀出腔損耗用 [`coherence.purcell`](coherence/purcell.py)：

- `purcell` 與 `calculate_purcell_t1_vs_flux` 分別是指定群的單向 escape 和兩態平衡 T1 的入口。Sweep 用同一組本徵分解算兩方向；兩態近似的範圍及兩者使用的 GHz linewidth 見 [ADR-0071 的 Purcell 契約](../../../../docs/adr/0071-coherence-units.md#purcell-的-linewidth-與雙向時間)。
- `dressed_purcell_rates` 用 `kappa_per_ns`（κ，ns⁻¹）回 `R[target,source]`。所有 `(qubit, photon)` 標籤都要有有限 dressed energy，否則拋 `ValueError`。以初始 Fock 布居加權；按 dressed 能隙判斷 bath 的吸收與放出，不能用 qubit e→g／g→e 代替。上升項用 `|a†|² n_B`，下降項用 `|a|² (n_B+1)`；熱因子以 `hν/(k_B T)` 計，零溫仍允許 spontaneous decay。

## Floquet 分支

[`fluxonium.branch`](branch/) 是特殊用途的求解入口，不從套件根匯出。`full_quantum.py` 的 branch population helpers 需明傳正整數 `upto`。[`floquet.py`](branch/floquet.py) 的 SNR 入口預設用放寬的 `SNR_SOLVER_OPTIONS`（`rtol=1e-3`、`atol=1e-5`）。要用嚴格路徑，傳 `None` 讓 QuTiP 使用自己的預設；含 TLS 的 branch helper 預設即為 `None`。Photon 層保持序列，避免單個求解短於平行派工；平行放在呼叫端的 cell 層。TLS 微擾圖可重用無 TLS 的 Floquet modes；看特定過程時指定 `branch_pairs`，不以全圖最大值代替。比 Fourier 取樣仍要控 QuTiP 容差。[Floquet 驗證](../../../../tests/simulate/fluxonium/branch/test_floquet.py)分開檢查同環境重現、strict SNR golden 與 relaxed solver 差異；strict golden 用相對容差涵蓋不同 BLAS／CPU 的捨入差，不以放寬容差掩蓋演算法變化。舊派工與容差對照見[當時的 Floquet 記錄](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/fluxonium/README.md#branch--額外模擬)。
