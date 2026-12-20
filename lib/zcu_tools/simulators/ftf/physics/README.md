**讀者：** framework-dev、agent。從 FTF 的固定 DC 基底找到 Hamiltonian、損耗、磁通及腔場的數值入口。

# FTF 固定座標模型

此模組把 F1、SQUID coupler、F2 組成一個數值模型，輸出固定投影內的算符和按狀態排列的讀出物理量。從 YAML 接上通道、裝置及每輪快照是 [FTF 環境](../environment/README.md) 的工作。

[ADR-0071](../../../../../docs/adr/0071-coherence-units.md#共用單位契約) 定義頻率、時間與損耗的共用單位。[ADR-0072](../../../../../docs/adr/0072-module-boundaries.md) 定義 FTF 裝置模型與共用數值機制的分工。Evolution 的接縫由 [ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md) 定義；ADC 的訊號與取樣所有權見 [ADR-0094](../../../../../docs/adr/0094-simulation-readout.md)。模型何時只能算而不能保證物理結論，見 [ADR-0086〈支援格與模擬器邊界〉](../../../../../docs/adr/0086-simulator-charter.md#支援格與模擬器邊界)。

## 固定 DC 基底

[`JointParameters`](parameters.py) 指定各電路、三組有號耦合和截斷。耦合係數乘完整電荷算符，不除以 `n₀₁`。[`JointModel`](model.py) 先在 DC 點固定各電路的低能子空間，再把它們組成 F1/C/F2 乘積。加入耦合後取最低的 M 個能態。原生 `n²` 在投影前形成，不能用截斷後的 `n` 平方替代。

Fluxonium 使用固定 oscillator 座標。Coupler 使用固定的 SQUID 相位 `θ` 與 charge grid `n = −ncut…ncut`。模型忽略 loop inductance、對稱分配外磁通，不另建 loop mode。令 `f = Φ/Φ₀`、`d` 為 SQUID asymmetry，則 `H/h = 4EC(n−ng)² − EJmax cos(πf) cos θ + d EJmax sin(πf) sin θ`。靜態模型可平移 `θ`，把兩個 Josephson 項合成一個 cosine。FTF 在整個 shot 用同一座標，讓 Hamiltonian、驅動與損耗都作用於同一組態座標。模型不用不同磁通各自平移過的基底推進含時演化，也不保證任意快速磁通下的感應電壓效應。依據：使用者 2026-10-14 同意固定電路座標與固定低能投影，見 Git `f81847e65` 的〈Coupler 固定座標與固定演化基底〉。

[`JointModel.initial_state`](model.py) 在共同溫度下回傳耦合 DC Gibbs density；零溫時在精確簡併的基態間等權混合。[`JointModel.energy_prefix`](model.py) 從上限基底取能量前綴，保留原本的 DC 本徵向量相位，不重解乘積 Hamiltonian；模型用保留態重建損耗資料。要比較不同截斷的子空間，用 [`JointModel.native_embedding`](model.py) 對照相同的 native 座標，不把同號能量索引當同一態。原生算符與投影資料的快取分開；原生鍵見 [local circuit 的 native memo](local.py)，joint 投影內的 memo 見 [`JointModel`](model.py)。

## 控制算符與損耗

| 數值入口 | 用途 |
| --- | --- |
| [`JointModel.charge_operator`、`flux_operator`](model.py) | 在固定投影中取完整 `n` 或 DC 點對 `Φ/Φ₀` 的 Hamiltonian 導數。後者只供小訊號控制，公式見 [`LocalCircuit.derivative`](local.py)。複數校準如何生成 I/Q 算符見[環境的控制換算](../environment/README.md#control-conversion)。 |
| [`model_source`、`prefix_model_source`](model.py) | 交付 DC 初態、逐磁通 level 的 secular 模型和固定投影內的磁通展開。 |
| [`JointModel.numeric_model`、`fixed_numeric_model`](model.py) | 取帶時間事件的靜態控制宣告，或指定恆定磁通下的 H 與 collapse operators。兩者不做演化，也不是 `ModelSource` 的替代品。 |
| [`JointModel.rates`、`collapse_operators`、`bath_diagnostics`](model.py) | 查方向率、固定座標的 Lindblad 表示，或未能合組的同源躍遷。 |

SQUID 不套 fluxonium 的電感損耗或準粒子通道。讀出腔各自提供 weak-coupling Purcell 損耗；每腔的耦合矩陣亦供 [FTF 的色散上限檢查](../environment/README.md#physical-applicability)。固定無驅動時的共同溫度 bath 具有 Gibbs stationary state，不保證它是唯一極限。Active 躍遷若精確簡併，方向率會拒絕。這不是物理適用性的 guard；非零的小能隙不因數值通過而保證符合 secular 近似。損耗頻譜和分組見 [simulate 的電路與雜訊入口](../../../simulate/README.md#ftf-circuits-and-noise)，純退相干的 Gram kernels 與 echo characteristic rate 見 [`simulate.dephasing`](../../../simulate/dephasing.py)，不是完整的 1/f 雜訊模型。演化怎麼使用這些資料，查 [Evolution 的算法所有權](../../../simulate/evolution/README.md#algorithm-ownership-and-reuse)。

<a id="flux-pulse-evolution-and-limits"></a>

## 時變磁通與截斷

同一批點的磁通脈衝由 [`FluxTrack`](flux.py) 描述。[`flux_waveform`](flux.py) 回傳 DAC 網格上的連續波形樣本；[`schedule`](flux.py) 回傳區段中點轉成的磁通 levels。兩個函式的 docstrings 定義濾波、取整和回到 DC 的保守尾段界限。脈衝怎麼進這兩個數值入口，見 [FTF 磁通脈衝接線](../environment/README.md#flux-pulses)。

[`JointModel.flux_expansion`](model.py) 的展開只在固定投影內精確。合法 density、成功積分或單一點的維度檢查都不認證 native cutoff、local levels 或保留態的收斂。截斷與容差由使用者設定；模型不自動擴張基底或加入 sink。不保證收斂是使用者裁定，Git `f81847e65` 的〈Coupler 固定座標與固定演化基底〉沒有另記此裁定的日期。[固定 DC 磁通的歷史對照](../../../../../docs/discussions/2026-10-28-ftf-fixed-dc-flux-benchmark.md)只給界限，不是可用 excursion 或裝置 reset fidelity 的認證；如何用獨立參考解驗證見 [ADR-0096〈歷史控制與精度驗收〉](../../../../../docs/adr/0096-simulation-validation.md#歷史控制與精度驗收)。

<a id="readout-and-floquet-paths"></a>

## 讀出模型與雙頻演化入口

[`readout_model(joint, resonators)`](model.py) 回傳 DC 的 [ADC `ReadoutModel`](../../../simulate/adc/README.md#readout-model)，由環境接上實際 receiver。條件頻率的虛躍遷和取遍保留的 local product，不限於演化保留的 M 態，也不把漏出態當零色散位移。ADC 用 [`JointModel.readout_rates_per_ns`](model.py) 供給的含 Purcell 方向率算讀出事件內的跳變；矩陣軸順序見該方法。殘餘磁通和重疊控制的讀出假設見 [ADR-0094〈固定訊號契約與重現〉](../../../../../docs/adr/0094-simulation-readout.md#固定訊號契約與重現)。Flat、mux 和 shaped 的場求解入口見 [FTF 讀出與取樣](../environment/README.md#readout-and-sampling)。

FTF 的演化不另設雙頻 solver，也不向 Evolution 加入 drive-dressed bath。要追弱 probe 的 Floquet 選路，查 [Evolution kernel 表](../../../simulate/evolution/README.md#kernel-summary)。其中週期 `k=0` playback 的 [`advance_periodic`](../../../simulate/evolution/kernels/_floquet_k0.py) 用 adaptive step-doubled RK4 積分一個週期的 channel，對整週期取冪重用，再積分不足一週期的尾段。

## 光子躍遷表

[`PhotonTransitions`](photon_transitions.py) 用 DC 保留基底、共用方向浴及兩個讀出腔的 Purcell 損耗，為指定的腔建光子躍遷表。它在光子網格上算一個裸腔載波週期，同時取準能階交叉和場混態後的額外耗散。扣除的真空方向率與 ADC 用的是同一份固定 DC 模型資料。交叉附近三個光子數標準差內，同一能態對只用交叉率。表預留五個標準差，最多 1000 顆光子；超過上限只保留端點的額外耗散。較高級的表沿用同一物理鍵已有的低級格點和 Floquet 分支終點，只推進新格點。

側帶耗散以每一格點、每個浴的最大矩陣元平方為基準。低於或等於該最大值的 10⁻⁶ 的項不求浴譜；頻率差小於 20 MHz 的項和 Purcell 浴保留原本 10⁻¹² 的門檻。零頻率項由交叉模型處理，不算側帶耗散。所有浴都略過 Boltzmann 因子低於 exp(−30) 的吸收項。這些門檻是數值近似，不是任意磁通、損耗或脈衝的誤差界。

`integrated_rates` 接受各時間段、各 DC 態的平均光子數，回傳 `[起始態, 終態]` 的額外躍遷率時間積分。兩顆腔同時有光子時，先相加兩張表的積分率，再由 `transfer_from_rates` 以單一 Markov 矩陣指數求轉移機率。單腔的 `transfer` 依序做這兩步。這項近似不重算逐段量子演化、不建腔的 Fock 空間，也不含零光子時已存在的躍遷率。

### 固定損耗的磁碟表

直接建構和 `extended` 只做數值計算。固定損耗時可用 [`PhotonTransitions.cached`](photon_transitions.py) 讀取或建立指定腔的表。只查指定的光子上限（4、16、64、256、1000），不以較大的表代替，因為交叉清單可能不同。查無有效表才從傳入的低級表擴建，沒有低級表就直建。前綴須來自同一份精確 DC 投影，且建表時的數值設定須相同。截斷維度相同不代表基底相同。

[表的身分與還原](_photon_storage.py)由 FTF 定義。電路與損耗、磁通、溫度、兩顆腔和數值設定須完全相同。鍵也區分實際 DC 基底、投影耦合、浴算符、真空方向率、CPU 架構、數值函式庫及 BLAS 執行緒數。更改交叉判準、分步公式、浴譜、側帶截斷或檔案格式時，須提升 `ftf.mist` 的版本。

表只存數值陣列，含擴表所需的驅動分解與 Floquet 終點。讀回時檢查欄位、形狀、型別、格點、物理範圍與驅動基底的正交歸一性。不保存模型物件或抽樣結果。停用、目錄、清理和讀寫失敗的行為見[共用磁碟快取](../../../simulate/README.md#確定性數值的磁碟快取)。

### 光子躍遷表的適用界線

表只涵蓋保留能階間的躍遷。超過 1000 顆光子不加入新交叉或新躍遷，不模擬腔頻隨光子數改變，也不計入光子使高能階衰減變慢的部分。F1 與 F2 躍遷頻率幾乎相等的 DC 點，零光子時兩態已混合，交叉公式不適用。

建表預篩對弱光額外耗散的估計乘 14。這是 `46db098bc` 用 11 個磁通點、兩顆腔、968 格校準得到的經驗裕量，不是上界。這組格點沒有漏掉需建表的案例；其他接近單光子共振的磁通點，在極弱光下仍可能漏算。

`94555daa5` 的 Colab 格點對照用預設 FTF 的 24 個保留態。每腔用 2100.8 ns 方波和 1500 ns 殘場衰減，把 `√n̄` 格距由 0.50 減半至 0.25，量每個初態的額外離開機率。四個計算態最大差 0.34 個百分點。部分高態在受測的 900 或 1000 顆光子未達 1 個百分點的收斂門檻，最大差 4.1 個百分點，出現在 R2 的 1000 顆光子，初態為以 `|110⟩` 為主的 DC 索引 9。這是該版本的單次讀出對照，不是現行內插的通用誤差界。

<a id="cavity-drive-composition"></a>

## 腔場與分段演化的接縫

[`CavityDrive.advance`](cavity.py) 讓同一段各能態的條件場從共同的輸入場開始。它從 ADC 的二階 moments 算該段平均 Stark 位移與受驅動退相干，再選段首布居最大的能態之段末場；精確平手取最低 DC 能量。這是一條半古典腔場記憶，不描述腔與電路的量子糾纏。

FTF 將容許範圍內的負退相干率設為 0。容許範圍取按二階矩大小估計的捨入誤差與 `1e-12 ns⁻¹` 中較大的一個。長等待後，即使相對捨入項下溢，仍能消除極小的負殘差。超出容許範圍的負值交由 `SegmentShift` 拒絕。

場傳播和 flat span memo 的鍵由 [ADC 腔場數值 owner](../../../simulate/adc/README.md#cavity-span) 定義。環境如何把末場交給下一段、何時重置，以及如何回報超界，見 [FTF 腔驅動](../environment/README.md#cavity-drives)。
