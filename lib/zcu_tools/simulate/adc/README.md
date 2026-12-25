**讀者：** framework-dev、agent。準備 ADC 模型與事件、選擇 IQ 輸出，並診斷求解與快取的拒收條件。

# ADC 讀出數值

ADC 從固定 DC 模型、脈衝、樣點與已排序的古典布居產生 IQ。跨模組的[訊號與重現](../../../../docs/adr/0094-simulation-readout.md#固定訊號契約與重現)、[配窗](../../../../docs/adr/0094-simulation-readout.md#adc-plan)、[投影鏈](../../../../docs/adr/0094-simulation-readout.md#projective-chain)和 [raw 所有權](../../../../docs/adr/0094-simulation-readout.md#integrated-raw)由 ADR-0094 界定。單位與依賴方向見 [ADR-0071](../../../../docs/adr/0071-coherence-units.md#共用單位契約)及 [ADR-0072](../../../../docs/adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)。匯入 ADC 會在建立 dispatcher 前啟用[共用 Numba 快取](../README.md#numba-machine-code-cache)，該節說明跨啟動重用的條件及儲存失敗。

| 需要什麼 | 入口 |
| --- | --- |
| 按起始態分開的無雜訊均值 | [`ConditionalReadout.responses(batch)`](response.py)；單格點組的 ODE 參考入口是 `response(pulses, grid)`。 |
| 判斷逐發跳躍能續接到哪裡 | [投影鏈取樣](#projection-chain-sampling)列出自由段與窗後 MIST 的交界。 |
| 不配置逐發陣列的讀出統計 | [`PreparedStatistics`／`round_statistics`](readout_batch.py)；見[條件均值如何生成統計](#integrated-chain-statistics)。 |
| 保留跨讀出配對的逐發積分 IQ | [`PreparedRawShots`／`ADCRawShots`](raw.py)；見 [raw 的材料化、Stop 與 memo](#integrated-raw-shots)。 |
| 保留每個 ADC 樣點 | [`sample_traces`](sampling.py)；見[逐發 trace](#raw-sampling)。 |
| 不含 receiver 的腔場、光子數或二階 moments | [`cavity_fields`／`cavity_photons`／`cavity_field_average`](cavity.py)；見[腔場 span](#cavity-span)。 |

## Readout model

[`ReadoutModel`](model.py) 支援同一條雙埠傳輸線上的一或兩個腔。`frequencies_ghz` 是 `(state,cavity)` 絕對頻率，κ 內／外損耗及 `mismatch_phase_rad` 是 `(cavity,)`；單腔須明傳一個相位值，即使為零。`rates_per_ns[target,source]` 是零對角的方向率，單位 ns⁻¹。`state_labels` 定義上述態軸；例如 [FTF 模型](../../simulators/ftf/physics/README.md#readout-and-floquet-paths)用 retained DC 能階。共線輻射阻尼和散射的方程在 `ReadoutModel`；mismatch 只改該腔散射的相位，不改共享阻尼或方向率；不是全線 impedance 模型或全域訊號旋轉。不能用布居平均頻率取代逐態場。

[`ReadoutPulse` 與 `SampleGrid`](request.py) 使用 ns、GHz、radian。環境在整數域組好 ADC 格點，用 [`TimeBase.ns`](../boundary.py) 換成 ns；交給 ADC 後不重取整。讀出脈衝的 start/end ticks 各自轉 ns，不用已換算的浮點 start 加 duration 重組 end。配窗與參考時軸見 [ADR-0094〈ADC plan〉](../../../../docs/adr/0094-simulation-readout.md#adc-plan)及 [ADR-0084〈時間契約〉](../../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)。最早 pulse 開始（無 pulse 時為 0）是布居原點，場從真空起步。更早的樣點沒有物理場、不推進布居，但仍有 offset 與 noise。

[`Receiver`](model.py) 的 delay 是有限非負 ns。用 [`adc_to_device_time_ns`](_time.py) 轉成發射時間 `t−τ`，可以為負；格點原始 ADC 時間 `t` 不改。解調相位以絕對 shot time zero 為原點，頻差取 `f_demod−f_ref`。恢復延遲的旋轉座標因子後，再共軛成 microwave I+iQ，讓絕對 carrier 遇到延遲時得到 `exp(−2πi*f_abs*τ)`，只計一次 τ。Receiver 之後乘上 gain、套用相位旋轉，再加 `(2,)` offset。`(2,2)` 的 I/Q covariance 可以為零或奇異的半正定矩陣；它不隨 receiver gain、phase 或共軛而變。

### 固定接收背景

`Receiver.background(f)` 取各 incident carrier 的**絕對 GHz**，不是解調或旋轉參考頻率。每個 carrier 的 microwave I+iQ 乘自己的背景再疊加，之後只加一次 offset 與 noise；不改腔內場、Stark shift 或 noise PSD。基本式為：

```text
10**(slope_db_per_ghz * (f - pivot_ghz) / 20)
  * (1 + ripple_depth * exp(i * (2*pi*f/ripple_period_ghz + ripple_phase_rad)))
```

斜率項在 `pivot_ghz` 為 1，完整背景不一定為 1。零 depth、零 slope 且無下列延伸項時為平背景。基本欄位都須有限，`depth ∈ [0,1)`、period 為正。延伸項相乘，未給時不改基本式：

| 欄位 | 意義與單位 |
| --- | --- |
| `extra_ripples` | [`BackgroundRipple(depth, period_mhz, phase_deg)`](model.py) 的序列。每項用同一 `1+depth*exp(i*phase)` 形式；週期用 MHz、相位偏移用度。 |
| `roughness` | [`BackgroundRoughness(amplitude, correlation_mhz, seed)`](model.py) 乘 `1+z(f)`。Amplitude 是 `sqrt(E[abs(z)**2])`，非單一 I 或 Q 的 RMS。Correlation 是 ensemble 相關落至 `e^-1` 的 MHz 間距，不保證單一有限頻帶的統計量。零 amplitude 關閉擾動。 |
| `band_edges` | [`BackgroundBandEdges(low, high)`](model.py) 可只設一側；每側指定 `corner_ghz` 與正的 `rolloff_db_per_ghz`，雙側須 low < high。界內不衰減，界外 dB 與離界距離成正比。 |

Roughness 用 512 個 Gaussian spectral modes 與獨立均勻相位，從 `SeedSequence(seed, spawn_key=(0x424743,))` 建本地 PCG64。`roughness.seed` 固定線形，與 `numerics.seed`、acquire identity 和 receiver noise 無關。相同設定與絕對頻率不因掃描順序、間距或點數而變；重現仍要求相同 NumPy／數值實作。背景與 delay、mismatch 都進精確數值鍵。

### 事件順序與輸出順序

[`ReadoutEvent(pulses, grids)` 和 `ReadoutBatch`](readout_batch.py) 把同一物理事件的所有 incident carriers 和該 ADC 的觀察格點放在一起。`pulses=()` 的觀察窗只有 offset 和 noise；`grids=()` 保留事件但不產生讀出欄。即使各 ADC 都不觀察 terminal，terminal 布居仍進統計。每份 content 至少要有一個被觀察格點，各 content 的事件與逐事件 grid 數須一致。用 `content_index` 把 C-order flat points 映到去重後的 content；不同 receiver 可各自去重。跨 ADC 須同態序與方向率。

`ConditionalSums` 保留 event-major 次序與每欄的 `event_indices`。若原 trigger emission order 不同，用 `ReadoutBatch.output_order` 指定逐 content 的完整 int64 permutation，從輸出欄索引回 event-major 欄。數值仍按事件順序求解，統計、raw、trace 在輸出時才套欄序。接收雜訊跟著實體讀出，重排欄位不會重新配對雜訊。對同一 ADC 的第 `r` 個 read，各 content 須有相同的樣點數。Dense trace 與 integrated statistics 另要求該 ADC 的所有 `r` 都有相同的樣點數。資料契約見 [`ConditionalSums`／`ChannelReadout`](readout_batch.py)。

### Residual field between reads

每個讀出事件從真空開始。用 [`warn_residual_photons(batch, points=None)`](_residual.py) 在準備階段估前次物理讀出到下一次的自由衰減，不含更早讀出的累積。它用和第一個正長度 pulse 同起點的 owner tones；較早 pulse 即使在 ADC 窗內也不納入。有發射而無觀測的 event 仍算；只有 receiver 的 event 不算。相鄰兩次的 owner 脈衝重疊時不作自由衰減估計。任一固定態分支在下次讀出起點達 `0.01` 總殘餘 photons 即報 `UserWarning`，列前次事件、點號與最大值。`points` 傳原 acquire 點號；不傳用 batch row 序號。

平坦脈衝與 `PiecewiseLinearEnvelope` 有可算的末場。需要 opaque callback 的末場時，每 batch 只報一次無法估算，不呼叫 callback；最後一次物理讀出沒有下一次要估。環境在 noiseless preparation 結束前對物理線做一次診斷，例如 [FTF 在 PFB 篩選前的路徑](../../simulators/ftf/environment/README.md#readout-and-sampling)。診斷不物化 raw、不改 IQ 或演化；求解與取樣入口不自動跑它。`0.01` photons 在 χ ≈ κ/2 時約對應 `0.01` rad Stark phase，不是 IQ 誤差界。

## 條件均值與快路徑

[`ConditionalReadout.responses`](response.py) 回 `(contents, reads, states, 2)` 無雜訊離散和，可另取 `(contents, reads, states, samples, 2)` traces。不乘 sample period、不抽布居或 noise。以一個 solver 服務同次 preparation，按完整模型、脈衝與格點鍵重用；opaque callback 按物件身分且須保持 deterministic。Integrated-only sums 與 field cache 分開；跨輪若需要重用，保留確定性的 `ConditionalSums`，不跨 preparation 留 solver 或 noisy IQ。

單一 carrier 的積分求解器只保留最近一筆通過守衛的驅動解，限同一條線、完全相同的載波偏移。每窗仍檢查格點。相對首樣點、間距、樣點數、載波偏移和解調偏移完全相同時，可重用散射的幾何和，限每個求解器 64 筆。絕對相位和接收校正另算。

| 輸入 | 選路與拒收 |
| --- | --- |
| 單 flat pulse 或同起點的 flat mux | Integrated 逐 carrier 試守衛式離散和，拒收改走 constant-field 解；若 driven block 病態，保留 full block exponential，不把整組 mux 送 ODE。各 tone 保留自己的 off-step 與 ringdown。Trace 走場解。相同相對格點足夠多才共用 sampled scattering projections，否則以共用 Schur bases 逐步推進；這兩種場解不假設 rate matrix 可對角化。 |
| 精確同 start/end 和各 read 樣點的單 flat contents | Integrated 以最多 64 carriers 的 tile 共用格點與布居傳播，振幅、相位和解調可不同。分離、抵消與殘差仍逐 carrier 審查，不建 dense content×sample moment tensor。 |
| 同起點的 `PiecewiseLinearEnvelope` ＋ flat carriers | 分段線性項用 carrier-frame affine convolution，支援奇異／defective generator，只保留當前 knot 和有界 step cache（最多 128 blocks／carrier）。Flat 項仍用 constant line；affine block 非有限時用 ODE。Envelope 使用從零開始遞增的 pulse-local ns，複數值有限，末值沿用到 pulse end。 |
| 不同起點的多 pulse、opaque callback 或單格 `response` | DOP853 moment ODE。`rtol`／`atol` 是正且有限的局部數值容差，不是物理收斂門檻。無效輸入／callback 拋 `ValueError`，求解失敗或不合法 moment／布居拋 `RuntimeError`。 |

[`IntegratedLine`](_integrated.py) 用 `Q` 表 population generator、`M` 表 homogeneous moment generator，常輸入解滿足 `(M+iω)X−XQ=B`。在 M、Q 的 eigenbases，係數為 `(Um⁻¹ B Uq)_ab/(μ_a+iω−λ_b)`。格點 `tⱼ=a+jh` 上各項用 `exp(z*a)*expm1(N*z*h)/expm1(z*h)`；sampled alias 極限是 `N*exp(z*a)`。分開加 active incident、causal on-step 和反號 off-step，off-step 保留 `exp(Q*T)`。這也是[不改成連續積分的理由](../../../../docs/discussions/2026-10-18-readout-discrete-sums.md)。

兩個 eigenbasis 的 condition number 都須 `<1e4`、重建 residual `<1e-13`、譜分離 `≥1e-10`，且通過 Sylvester cancellation／residual guards。均勻性以 endpoint-fitted lattice 驗證，容差為最大絕對座標的四個 ULP 加八倍 float64 epsilon 乘 grid span；單樣點視為均勻。非均勻格點等拒收各自留在場路徑，不更動樣點、容差或演化布居。這些是離散和的放行條件，不是 IQ 的端到端誤差界。

## Cavity span

[`cavity_fields`／`cavity_field_average`](cavity.py) 用 emitted time，場是 model rotating reference 的 `sqrt(photons)`。`cavity_fields` 回 `(time,state,cavity)`，`cavity_field_average` 回期間 photon occupations 和同時刻的 field products，不作布居混合或 receiver 校正。預設真空、起始時間 0；指定 `initial_field` 時以同一 `(cavity,)` 場初始化所有態，從 `initial_time_ns` 向後推。早於起始時間的查詢拒絕，不重啟 pulse 的相位或 envelope 時鐘。Flat 用解析傳播和二階積分；小區塊有[共享積分與 augmented exponential fallback](../../../../docs/simulator-attempts/2026-11-24-adc-cavity-product-integrals.md)。Shaped 用 ODE 和收斂的 quadrature，跨 pulse boundary、envelope corner 和 decay timescale 分段。

[`cavity_photons`](cavity.py) 一次回傳 `(time,state,cavity)` 的光子數，不回傳場相位。平頂區段一次算區段內所有樣點，不逐點推進。成形 envelope 在每小段取中點作常數近似，載波相位仍連續。分段規則與初始條件見函式 docstring。[`cavity_flat_photons`](cavity.py) 批次計算各點獨立的真空起算平頂單音，結果多一個點軸。時刻可以逐點不同；若模態基底的條件數過大，沿用一般求解器。

`CavityAverageCache.average` 重用 flat 二階 moments，`span` 另回所有態的末場。兩者共用預設 64 MiB 的容量；滿額不新增、不驅逐。呼叫端序列化存取並在 owner 壽命結束清除；回傳是獨立可寫陣列。`span` 只在起始時間等於 span start、兩個求解用同一組邊界、且鍵可精確表達時共用求解。兩腔每小段最多一 active tone 且 modes 條件良好時用解析 mode integrals；其他 flat span 用一般 coherent integrator。

鍵保留模型、初場、pulse 順序、時序、carrier、phase、breakpoints 的型別與精確 bits。起點在 span end 之後或剛好相等的 pulse 振幅不區分 span keys。空 pulse tuple、早期歷史、shaped／opaque 或未證明等價的輸入不准入 span 快取。兩端須為有效 float64 查詢時間，若 rounding 使兩端重合則拋 `ValueError`。不需快取時直接呼叫場或平均 helper；[FTF 腔驅動](../../simulators/ftf/environment/README.md#cavity-drives)另說明怎麼交接末場。

## Projection readout and sampling

先依[演化的目標基底交接](../README.md#evolution-and-explicit-populations)取得布居。只有 [`normalize_populations`](populations.py) 修復布居：有限值、非空 state axis、列和在閉區間 `[1−1e-6,1+1e-6]`，才將所有負值 clipping 為零並重新歸一。這一步沒有個別負值下界，不 clipping 上界或修正超出容差的列和，也不修改輸入。形狀錯拋 `ValueError`；列檢查失敗拋 `PopulationValidationError`，`rejected_rows` 記第一項失敗規則的列數。舊有的[trace drift 與容差對照](populations.py)不是額外准入規則。

演化仍回原始 density；[數值稽核](../evolution/README.md#routing-telemetry)另報 trace drift。之後交 [`PopulationInput`](request.py)、[`ProjectionReadout` 或 `ProjectionChain`](projection.py)。它們只接受非負且符合列和容差的機率，不修復資料。`ProjectionReadout` 是 `(*point_dims,K)` outcome weights 加每事件 `(*point_dims,K,S)` populations；無投影用 `ProjectionReadout.unprojected` 構造單事件、單 outcome，不多抽 outcome RNG。有多個 outcome 時，逐發資料用獨立的亂數串抽 outcome，再按該 outcome 的條件布居分別抽各事件的起始態。

### Projection chain sampling

[`ProjectionChain`](projection.py) 收首次布居、方向率、自由時間與續接轉移表；各欄形狀、索引順序與單讀約定見 docstring。ADC 用 [`jump_transfer`](_jump_transfer.py) 算自由時間的閉式轉移，再乘續接轉移表，得到 `chain.transitions`。逐發準備要求各 ADC 模型的方向率與鏈相同。

`free_ns` 從事件的布居起點（擁有該狀態的讀出起點）算到環境提供的續算交界。交界通常是第一個控制，FTF、single 和 integer 的非零未觸發腔音也可提前交界。Single 和 integer 的腔若與電路完全解耦，腔音不提前交界。不需續算時算到下一讀起點。

FTF 或[單腔後端](../../simulators/single_fluxonium/environment/README.md#投影近似)有窗後的量測誘發態轉移（MIST）時，`free_ns` 可以在讀窗最後一個樣本結束，不必延伸到第一個控制。ADC 到此停止套用固定跳躍率，再乘環境提供的 `departures`。窗後殘光、剩餘等待與控制如何組成續接表，見 [FTF 投影續算](../../simulators/ftf/environment/README.md#projective-chain-construction)。

逐發 raw 和 trace 從路徑起點耗用這段自由時間，最多到讀窗終點。讀窗橫跨兩個 block 時，路徑可能從較早的脈衝起算，因此窗內末段的跳躍可能不續接；自由時間的總長不變。ADC 用閉式轉移補完剩餘自由時間，再抽下一讀的起始態。該次 IQ 仍用不含控制的路徑。不觀測就不抽事件內跳躍，改用整段轉移表。在相同取樣身分下，續接不改第一讀的起始態、跳躍路徑或含雜訊 IQ。最後一讀不計算續接。改換逐發表示法時，必須保留各讀配對後的 joint I/Q 分佈，不能只保留各讀的邊際。

同事件有入射場且有觀測的 ADC 共用 CTMC 路徑，讀窗內的跳躍保留腔場記憶。ADC 以 `SamplingIdentity` 的 seed 與完整 stream 作為 entropy，用用途及讀出座標派生本地 PCG64。起始態和跳躍按事件各用一串；同一事件內的所有發與點組仍共用一串跳躍亂數。接收雜訊按 ADC 編號和實體讀出各用一串。新增 ADC 若延長同事件的取樣時間範圍，或因自己的讀出內容隨點而變，把原本同組的點拆開，即使 seed 相同，原 ADC 的逐發 IQ 也可能改變，其分佈不變。範圍與分組都不變時路徑和雜訊都不變，但原本走[專用 flat chain](#integrated-raw-shots) 的積分 raw 會改走一般 observer。兩者的加總次序不同，取整前幾乎正好在 half-integer 的讀值可能差 1。後一讀改變抽樣量，不改前面讀出的亂數或任何讀出的接收雜訊。跨讀的實體狀態仍可因續接而變。相同輸入、取樣身分與數值／RNG 版本可逐位元重現，不用全域 RNG，也不保證跨版本逐發相同。

### Integrated chain statistics

把每 ADC 的 `ConditionalSums`、point 到 content 的 mapping 與 receiver 包成 [`ChannelReadout`](readout_batch.py)。`PreparedStatistics` 持有不變的準備資料，分解各 ADC covariance 一次；每次 `draw(seed=..., acquire_sequence=..., round_index=...)` 都驗證傳入的 identity，不留 counts 或 noisy IQ。一次性呼叫 `round_statistics` 走同一套驗證與抽樣；它的 docstring 列同一 seed 的統計及 raw stream suffix 和 Gaussian covariance。`ProjectionReadout` 在 C-order `(outcome, terminal state)` 上用 `weights[k]*final[k,s]` 抽共用 counts；較早讀出的 conditional means 對該 outcome 的布居取平均，不按 terminal state 改變。

`ProjectionChain` 先抽第一個事件的 multinomial occupancy，後續對各來源態用該態 count 和轉移列抽流量，再加總各目的態。 [`cumulative_count_bins`](histograms.py) 以共同累積邊界編碼每事件的邊際 histogram，可合併不同 category 數。各 histogram 的 counts 須是非負 int64，點形狀與各點總數相同，總數須為 `[0,2**63−1]` 內的整數；超界拋 `ValueError`。輸出 int64 counts／indices，寬度 `1+sum(S_e−1)` 與 reps 無關；重複邊界保留為零 count bins。

用讀出欄的 `event_indices` 與欄序選 bins 上的 `conditional_sums`。對每個 I/Q 分量，將 `state_counts * conditional_sums` 沿 bin 求和得無雜訊總值。共同 flow 保留由 occupancy 造成的 totals 關聯，但 bins 不是逐發 joint IQ，沒有 CTMC 軌跡方差或跨讀 noise covariance。計數用事件各自的派生串，mixture 的聯合計數用末讀的計數串。Gaussian noise 按 ADC 編號和實體讀出獨立派生，不消耗計數用的亂數，仍含 nearest-even shot rounding 的 variance term。取數規格與交付形狀見 [Program 的 round statistics 契約](../../program/v2/simulation/README.md#compact-timelines-and-statistics)。

## Integrated raw shots

[`PreparedRawShots(readout, batches, reps=...)`](raw.py) 保留各 ADC 的實體 `ReadoutBatch` 與 noiseless probabilities；`bind(identity)` 不抽樣、不做 solver 工作。`ADCRawShots.materialize(reps, avg_level)` 從同一取樣身分重啟各用途的 PCG64 串，每次回獨立的 `dict[channel, int64 array]`，shape `(*loop_dims, reads, 2)`。`avg_level` 指 reps 軸在 C-order 點維度中的插入處，`reps` 必須等於準備值。`simulate.rounding` 處理 nearest-even int64 和軸布局；raw 不對齊另抽的平均值。無效參數、布局、非有限 receiver output 或整數溢位拋 `ValueError`；baseline 求解失敗拋 `RuntimeError`。

`materialize_cancellable(..., cancel=...)` 只在此次借查詢：入口、各事件、各共享 ADC content 的點組後及交付前檢查；遇 Stop 拋 `simulate.boundary.Cancelled`，不回部分結果。未觀察到 Stop 時與無查詢的呼叫同 RNG、同結果。哪些 acquire 需要 raw、哪些 getter 才延遲物化，見 [Program raw materialization](../../program/v2/simulation/README.md#raw-materialization)。

要重用 deterministic raw plan，用 `RawPlanOwner.bind(prepared, identity)`。Owner 以 prepared **物件身分**只保留當批 memo。換批（即使 A→B→A）先退役舊 generation；明示 `retire()` 清除當批，下一次 bind 才建新的。每個事件的條件轉移 CDF 在同一 active generation 只算一次。已交付來源保留原輸入，退役後可重算但不回填任一 memo。直接 bind 與 trace 不用 owner。[ADR-0094〈Integrated raw〉](../../../../docs/adr/0094-simulation-readout.md#integrated-raw)說明環境退役責任。

要跨 acquire 重用事件表，環境將 `EventPlanCache(max_bytes=...)` 傳給 `RawPlanOwner(cache=...)`。未傳入或容量為零時，事件表只用當批 memo。ADC 按模型、脈衝、取樣網格、容差、路徑與模態基底的精確內容查表。只收無 envelope 的標準脈衝。Flat 路徑仍檢查模態基底。命中只取無噪音的離散和與均值或一般積分表，不帶入舊的 RawLine、跳躍、取樣流或取消查詢。已退役來源只會冷算。

同批的單 ADC flat chain 共用同一模型的[腔場矩陣與模態分解](_raw_line.py)。Detuning 的型別與位元相同才重用 driven solve，最多保留 128 組。

只有上述單 ADC flat chain 候選的共用線路能跨取數重用驅動耦合解。一般觀察器仍各自求解。固定損耗的 FTF 用 [PreparationCache.raw_plan_owner](../../simulators/README.md#preparation-cache) 把同一環境的一般成果快取傳給 `RawPlanOwner(coupling_store=...)`。線路內查無結果時，ADC 才按線路矩陣、輸入耦合、相對驅動角頻率與求解版本精確查找。版本涵蓋求解策略和安全門檻。命中時一併取出耦合解和逐態安全遮罩，不安全態仍用 phi1。換窗長或振幅不必重算。無法判等、沒傳快取或容量不足就直接求解。退役後不再查找或回填，晚完成的求解也不回填。

跳躍後殘留的腔場查 memory table。每格是從該樣點到讀窗結尾的和，以該樣點的時刻為準。求一段跳躍時，兩端都只向後衰減，所以殘留腔場這一項的誤差不隨讀窗變長而放大。准入因此不看讀窗長度，加噪後接近 half-integer 也不重算。這張表只在使用這條線的共用模態基底時重用。相鄰樣點的時間差、按原絕對時間計算的各點解調因子都須逐位相同。重用索引的鍵與表合計上限 16 MiB，滿額後新格點各自建表。

一個 waveform 的 incident／detuning bits 相同時，two-mode vacuum table 可共用關閉前完全相等的 float64 pulse age，限 4 MiB。鄰近時刻不合併，ringdown 或不匹配照原求解。Cache 不存 RNG、抽到的態、跳躍、雜訊、IQ 或 Stop query。重用不改 seeded 輸出。

| Raw 路徑 | 適用條件與 fallback |
| --- | --- |
| 專用 flat chain | Integrated `ProjectionChain`、一 ADC、每事件一個 flat tone、觀測格點存在、waiting scales 可安全預算，且一／兩個 cavity modes 不退化、不增長，基底條件數不超過 100。無跳躍取 vacuum sums；有跳躍在原始樣點做精確離散和。每事件各自抽 projection states，再按 content 順序以同一串抽 CTMC waves。各 wave 先抽等待時間再抽目的態；receiver noise 另用獨立的串。 |
| 一般 observer | Trace、outcome mixture、多 ADC／tone、shaped、未觀察、receiver-only 或專用路徑數值不安全時使用。均勻格點用 binary geometric sums，非均勻保留原座標。非均勻積分按態估算建表收益。反向傳播在安全界內時用投影前綴，否則用後綴響應，沿同一態向前傳播到兩端，扣掉終點以後的響應。不值得建表、後綴區間太短、尾項相減嚴重相消或差值非有限時，改為逐樣點求和。 |

後綴求和與逐樣點累加的浮點運算順序不同。比較兩者時先核對捨入前的 I/Q 精度。只有誤差在容許範圍內，且兩個值落在同一半整數的兩側或其中一個恰好在邊界上，才允許捨入結果相差 1。這不改變同版、同輸入與同取樣身分的重現要求。

[`_integrated_paths`](_integrated_paths.py) 的 cavity 傳播用精確 scalar 或 2×2 exponential；flat vacuum baseline 用 singular-safe phi1；超過兩態且只做 flat integrated raw 時，可[按跳躍只評估來源及目的態](../../../../docs/simulator-attempts/2026-11-24-adc-flat-jump-baselines.md)。Trace 與 sample-grid baseline 仍求所有態，shaped／opaque 的 vacuum baseline 保留 DOP853 容差。不做逐發 ODE、jump-time LUT、path-count conditioning 或截尾。

### Raw sampling

[`sample_traces`](sampling.py) 接按宣告順序的 `batches[channel]`、`readout`、`reps`、完整 `SamplingIdentity` 與正有限 solver 容差。ADC 不改 caller 給的 stream；trace 和 raw 各按取樣身分派生逐發用途，不借 compact flow 的抽樣。回 `RoundSignals`，每 ADC 是擁有的 float64 `(prod(point_dims)*reps, reads, samples, 2)`，點為 C-order、再依 shot 排序。Receiver noise 每 ADC／read／sample／shot 獨立，無 integrated rounding term。機率、率、形狀或容差無效拋 `ValueError`；baseline／field 失敗拋 `RuntimeError`，不退回只有條件均值的 trace。

單 ADC 用 [`ADC.sample` 或 `sample_windows`](sampling.py) 取一次實現的 float64 traces 和其離散和。所有窗共享一發的選態與 CTMC path，各窗的 receiver noise 各用一串。單 ADC 入口的 noise key 使用 channel 0。零方向率時各起始態的條件 traces 不經跳躍。需要多 ADC pairing 時用 `sample_traces`，不要分別抽各 ADC。
