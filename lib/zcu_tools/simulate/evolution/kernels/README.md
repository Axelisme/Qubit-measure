# Evolution kernels

**讀者：** framework-dev、agent。查找演化算法的數值 owner，以及 kernel 與 dispatch、scheduler 的接縫。

## 算法 owner

本目錄實作各 family 的 preparation、guard certificate 與 density propagation。
每個算法將數值實作與專用 helpers 留在自己的模組。
多個算法需要同一運算時，共用其數值 owner，不呼叫另一個 kernel class 的方法。
`simulate/baths.py` 將方向率換成 population generator。
`_secular.py` 的 `SecularBathMap` 組合該 generator、逐元素相干衰減與共同浴的稀疏相干轉移。
浴映射以 `ModelSource` 與物理 flux level 為鍵，重用群組矩陣與相連區塊。`ModelSource.close()` 釋放快取。
`t4` 提供時長、H0 相位速率與含 shift 的衰減。Owner 用整疊 Padé 計算等尺寸相干區塊的矩陣指數，避免 SciPy `expm` 的三角路徑在對角近簡併時相消。
`adiabatic_map` 從同一 owner 取布居映射，並把連續 flux 的動力學相位交給 owner，與衰減及轉移一起積分。Kernel 保留端點的幾何相位。
這兩族在輸入相干造成的轉移上界不超過逐段預算的 1% 時，owner 只對相干套衰減與相位。
`period_table` 與 `shaped_sambe` 從同一 owner 取不含 Hamiltonian 相位的半步浴映射。
驅動可在段中產生相干，因此以對任意 density 都成立的轉移上界乘整段長度。只有在上界不超過預算的 1% 時，映射才省略轉移。
`shaped_sambe` 的光譜尾段沿用整段的省略決定；兩族交給 DOP853 的尾段一律含轉移。
兩族的 guard 向 owner 取最大 secular 率及轉移項對 Strang 領先缺陷的估計。
Owner 比較驅動與自由 interaction picture，以固定步長的端點積分誤差界限制驅動造成的轉移項，不改自由 Bohr 失諧項。
`period_table` 用一個載波週期作步長。`shaped_sambe` 用候選子週期長度，選滿足包絡運動與 split 門檻的最小子週期數。
每週期只有一個子週期時，保留原有凍結區塊上限。若有轉移，合併多個整週期前，用合併後的完整區塊長度重查 split。無轉移時沿用原有子週期數與區塊規則。

`floquet_period` 從同一 owner 取得 `LabBathGenerator`，用本段的 shift 建整週期、子週期與分數尾段的浴半步。無轉移時保留逐元素播放和原 split 門檻。有轉移時，guard 另查 owner 的轉移分裂估計，最多用 64 個子步。這不是整段精度證明。[整週期播放](../README.md#algorithm-ownership-and-reuse)可重用符合條件的整週期映射。

`single_tone_gate`、`multitone_gate` 和 `common_frame` 共用 `SecularBathMap.driven_half_step`。它依整段長度套用相同的 1% 省略上界。
三族經 `split_lab_bath_step` 在每個 Hilbert 子段的 unitary 前後套用浴映射。`multitone_gate` 直接在 lab 基底播放，另外兩族各提供端點的 dressed charge 或共同載波相位。
`single_tone_gate` 無轉移時沿用既有率與門檻。保留轉移時，起始段數取 4、8、16、… 中第一個能讓細格（2n 段）每步相位前進少於半圈的 n。這個條件涵蓋有轉移的相干對之間的最大 Bohr 頻差，以及保留驅動的旋轉上界。之後倍增 n，比較 n 與 2n 段對固定相干探針的末態差，直到最大元素差不超過逐段預算。這是取樣估計，不是任意 density 的誤差上界。計價、guard 與準備共用同一 gate key 的段數。找不到不超過 128 的合格段數時，guard 拒絕該族。差值非有限則直接拋出，不換路。
`common_frame` guard 仍以基步估計 dressing 和轉移分裂誤差。播放時在每個無取樣節點的區間，比較一大步和兩半步對當前 density 的差，按步長分配 1e-3 的逐段容差。有轉移也可試到基步的 32 倍。
CPU、OpenCL 的 `dop853`、`t6` 與 `flux_dop853` 從同一個 owner 取得 ODE 用的 population generator、逐元素衰減與稀疏相干轉移。
RHS 將相干轉移疊加於逐元素項。H0 旋轉座標使用轉入與轉出元素的相對相位。
`flux_dop853` 在每列固定的量化浴本徵基底積分，直接套用轉移係數，不加旋轉相位。
獨立參考解從輸入群組重建共同跳躍，不讀 owner。
`_workload_facts.py` 的 `SecularBath` 只快取 owner 的 population generator 與逐元素相干衰減，供 `single_tone_rwa` 的無轉移快路使用。
`evolution/state.py` 擁有 density 基底轉換。
`slow_envelope` 的耗散 DC 向 `secular_bath_ode` 取浴，與常數 Hamiltonian 一起組成 row-major Lindblad generator，再取矩陣指數。
非零載波的 midpoint unitary 前後各套用 owner 的 lab 浴半步。步數至少解析設定的載波網格及驅動曲率。有同浴群組時再按 owner 的 `transfer_defect` 限制整段分裂估計；接近 DC 時，自由 Bohr 項仍可能限制步長。無群組時保留布居矩陣與逐元素衰減路徑；無浴時只套用 unitary。
`_flux_expansion.py` 擁有連續 flux 的插值與 Hamiltonian 累加。
`_workload_facts.py` 的 `model_keys` 供 Dyson 與 flux DOP853 共用 flux-level／shift-content 分組。
[`_dyson_paths.py`](_dyson_paths.py) 擁有 Dyson shared path 的建構與預算剪枝。
`DysonKernel.bind_input` 直接用 `prune_dyson_paths` 剪枝；普通 batch 的路徑建構與剪枝仍在 `dyson.py`。
`_dyson_model.factor_free_modes` 從 `secular_bath_ode` 取本段的浴，分解布居與相連相干區塊的自由生成器。孤立相干仍以標量播放。`_dyson_bound.py` 使用同一浴的耗散數值；既有弱驅動門檻不變。無可用模態分解時回報數值失敗，不改用逐元素近似。
`_rwa_numeric.py` 擁有多個 RWA family 共用的 admission、retention、policy、model/WorkPlan coefficient adapter 與 facts。
`_rwa_fourier.py` 擁有 `RWACoefficients`、compiled `interaction_hamiltonian`、Fourier 係數與 omitted-edge endpoint kick 數值。
Package root 直接從 Fourier owner 匯出 record 與 assembler，`rwa_coefficients` 仍從 numeric 匯出。
公開名稱、record 欄位與數值行為不變。
`RWACoefficients.__module__` 改為 `zcu_tools.simulate.evolution.kernels._rwa_fourier`，
compiled `interaction_hamiltonian` 的 source location 也改到 `_rwa_fourier.py`。
舊 numeric owner 不留 compatibility shim。
`single_tone_rwa` 與常數雙 tone 的 `multitone_rwa` 都使用 resolved retention mask 的補集準備 kick。
`multitone_rwa` 在每個 row 端點先加總所有 tone 的 kick，再作用於 density。
末端 kick 與演化使用相同的 row duration；sampled row 不套用 kick。
`single_tone_rwa` 從 `_secular.secular_bath_ode` 取得本段的布居生成器、衰減與同浴轉移。
保留驅動圖的每個連通分量可選自己的 charge 原點。若選完原點後每條浴轉移的來源與目的 charge 差相等，`_single_tone_bath.py` 對相連的密度區塊取常數矩陣指數。
若無法消除相對相位，則用共用 DOP853 積分同一個保留 Hamiltonian 與帶相位的轉移項，不做浴分裂。
無轉移時保留現行逐元素與小區塊播放。有轉移時不按 Hamiltonian support 或小輸入相干裁剪浴。
`multitone_rwa` 在 H0 interaction picture 使用同一 owner 的 ODE 浴。
RHS 以轉移目的與來源的 Bohr 頻差計算相對相位，保留有任一浴端點的完整驅動矩形。
Phase graph 與 covariant gate builder 分別留在 `_rwa_graph.py` 與 `_rwa_gate.py`。
[`_multitone_spot.py`](_multitone_spot.py) 將通過 omission proxies 的 sampled 雙 tone 列按形狀分群。
同群的 model、列長、port、carrier、起始相位、取樣網格與切片偏移都相同。
每個 tone 的 I/Q 包絡樣本只可差一個正振幅倍率。每群抽查各 tone 振幅最大的列，重複列只比一次。
Guard 以固定 coherent 初態呼叫 `dop853.advance_endpoints` 的 DOP853 路徑，把完整 density 和 RWA 比對。
兩條方程都使用同一個已套 shift 的物理浴。Memo 鍵包含共同浴群組的端點與複數線振幅，壽命不變。
各抽查列差值須 ≤ 0.1 × budget。未通過的群先試其餘候選；沒有候選通過時，依[精度拒絕規則](../README.md#accuracy-failures-and-lifecycle)決定是否照跑。
這取代 2026-11-14 的 sampled RWA 過渡期拒收，不改 distinct-port constant pairs。
頻掃、短脈衝與相位序列案例見 [kernel 表](../README.md#kernel-summary)。

`multitone_gate` 用完整 drive 建四個 Hilbert 子段，在兩個起始相位上做 raw Fourier 展開。
`_multitone_gate_phase.py` 用一張 5×6 網格擬合係數，不按包絡形狀或虛部分類。
`_gate_endpoints.py` 以 rtol/atol 2.75e-7/2.75e-9 積分節點並做 polar retraction。
播放時，`split_lab_bath_step` 在每個 lab 基底的 Hilbert 子段前後套用半步浴映射，不加座標相位。
[Dispatch](../README.md#decision-graph) 在建構前逐 key 比價。每個冷 key 的端點和 Fourier 成本按使用次數攤提，另計 apply。
Scheduler 只建構獲選的 key。Key 不含起始相位，同一次 evolve 的不同相位群、prefix 和 worker 共用產品。
建構不跑密度精度探針。數值失敗向呼叫端拋出，不改用其他 family。

`dop853.advance_endpoints` 擁有旋轉座標 density 積分。
固定 flux 的完整 collapse operators 走 CPU DOP853。RHS 保留每個算符的 recycling 和 anticommutator；旋轉座標的兩項一起換基。
[`dop853.py`](dop853.py) 的 `cpu_dp54_rows` 同時供 CPU tableau 與計價使用。沒有顯式 collapse operators、時長 ≤10 µs 且 budget ≥1e-3 的 CPU row 使用 DP5(4)，兩個局部容差都除以三。
[OpenCL](../README.md#gpu-backend) 獨立決定裝置端適用條件。[共用 solver](_dop853.py) 提供兩套 tableau 與 controller 常數。兩種方法在各自的裝置上共用積分迴圈、RHS 與 knot 停點。
`t6` direct、period fractional tail 與 `flux_dop853` 仍用 DOP853。
局部容差不保證整條序列的最終誤差；見 [DP5(4) 精度案例](../README.md#cpu-dp54-accuracy)。
`t6` 的每一列都走 direct，不依 key 重用數選算法，也不掃描完整 acquire inventory。
Preparation 只打包 model operators；[`_t6_dispatch`](../_t6_dispatch.py) 保留 prepare-key 建構。
雙音 `floquet` 不使用 `floquet_period` 的浴半步 adapter。它在建構 [Stark frame](../README.md#algorithm-ownership-and-reuse) 時向共用 owner 取浴。
逐列預算與實際 density 放行見 [Floquet 的放行條件](../README.md#kernel-summary)。
完整 owner 對照見 [evolution README](../README.md#algorithm-ownership-and-reuse)。

## 內部接縫

`simulate.routing` 呼叫內部 [dispatch](../_dispatch.py)，由它決定適用條件、成本、嘗試順序與 builder／frame。Engine 提供執行資源，不選路。
Kernel 分開回報前置不符、精度拒及通過，並為可執行列提供 apply 所需產物。
略過精度仍保留數值建構所需的 cutoff、retention、分步、分母與 frame 檢查。
`t4`、`t6`、`dop853`、`flux_dop853`、`adiabatic_map`、`slow_envelope` 與 `multitone_gate` 沒有可分離的精度 guard。
Dispatch 合併 family 的唯讀 `RowPlan`，scheduler 在 `ApplyContext` 原樣傳遞它。
Apply 使用已決定的 plan，不依這次收到的子集重新分類。

[kernel.py](../kernel.py) 定義 `Kernel`、`Prepared`、`RowPlan` 與 `ApplyContext`。
這些型別只供 evolution 內部合作。
呼叫端從 `simulate.evolution` 取得 model source 與 timeline 型別，交給 `routing.evolve`。
若要逐段指定，用公開的 family 名稱，不匯入 kernel class。

Preparation 的持有與釋放由 evolve 的工作生命週期管理，不把 input-bound 產品留在長駐 kernel state。
Plan、guard handoff 與資源限制見 [evolution README](../README.md#row-plans-and-the-kernel-seam)。
黑盒邊界與算法內聚的決策見 [ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md)。
