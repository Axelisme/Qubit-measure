**讀者：** lab-author。查掃描、取數、分析與 Reset 校準的分工。

# Twotone 實驗

- 調讀出時，查[自動搜尋](#讀出自動搜尋)、[讀出最佳化](#讀出最佳化)與[讀出寫回](#讀出寫回)。
- 校準 Reset 時，從[實驗群](#reset-校準實驗群twotonereset)選流程。改提案時，讀 [Reset adapters](#reset-adapters)。
- 查等待掃描，讀 [T1 格點](#t1-格點)。高能態的分類器要求見 [Raman 與 STIRAP](#raman-與-stirap)。

## 讀出自動搜尋

共用繪圖和初始點驗證見 [support](../support/README.md#讀出搜尋的呈現)。

一般讀出的 [`twotone/ro_optimize/auto`](ro_optimize/auto/core.py) 用 g/e IQ 和計算 SNR，每個 ADC 窗用一支程式掃頻率與 gain，最後另量一次終點。分析用 Native 搜尋紀錄，格式見[存檔變更歷程](../../../docs/storage-format-history/2026-12-29-twotone-ro-optimization-native-v4.md)。

## Reset 校準實驗群（`twotone/reset/`）

各 leaf 擁有來源、純量累積與 tested-reset proposal，不在作者總覽維護第二份參數表：

| 流程 | 操作與 writeback owner |
| --- | --- |
| Single-tone | [Freq](reset/single_tone/freq/guide.md)、[Length](reset/single_tone/length/guide.md) |
| Dual-tone | [Freq](reset/dual_tone/freq/guide.md)、[Power](reset/dual_tone/power/guide.md)、[Length](reset/dual_tone/length/guide.md) |
| Bath | [Freq/gain](reset/bath/freq_gain/guide.md)、[Length](reset/bath/length/guide.md)、[Phase](reset/bath/phase/guide.md) |
| Flux | [Gain](reset/flux/gain/guide.md)、[Length](reset/flux/length/guide.md) |
| 驗證 | [Rabi check](reset/rabi_check/guide.md)、[Singleshot reset check](../singleshot/reset_check/guide.md) |

Singleshot 的初態、joint fit 與校準條件見 [Singleshot 初態](../singleshot/README.md#singleshot-initial-state)
及該節連到的 analysis owner／leaf guides。

## Reset adapters

Reset adapters 將同次 cfg／Result 配成 RunRecord，FIT 使用 explicit source 與本次 Plots。
SingleToneFreq、DualToneFreq、DualTonePower、BathFreqGain 與 BathPhase 將本次分析純量
依原順序寫到 `$qubit.ext.*`。各 default reader 從固定 capture 的 ext 建立 tested_reset
或 sweep，missing/null/invalid 沿既有 lowering 失敗。BathFreqGain 保留 resonator/rabi seed。
SingleToneFreq 只換本次 tested_reset 的 frequency，DualTonePower 只換兩 gain，BathPhase
獨立複製兩 variant，只換 max/ground 與 min/excited phase。其他完整 schema 欄位保留，
不以 ext 或舊 library module 覆蓋實測 cfg，也不加缺 ext gate。
SingleToneFreq、DualTonePower 與 BathPhase 提出 `$qubit.reset_10`、`reset_120` 或 `reset_bath`/`reset_bath_e`
固定 library key，以及可選的 `$qubit.module.reset` row。Slot 值是同份 capture 解析的具體 library key，
bath 預設 ground。Cfg 或 capture 為 None 時只保留純量，source/alias/materialization
錯誤仍傳播。三個 length adapter 無 fit，返回空 proposal collection，不提 cfg-only module。
DualToneFreq 與 BathFreqGain 不提 module。逐列 Apply 與 ledger 失敗政策由 framework owner
維持，不加聯動或跨檔交易。Dual Freq 的 adapter `run` 以 `cfg.with_updates(method="hard")`
建立實際執行的 cfg，交 core 並存入同次 RunRecord，不由 run kwargs 隱藏。

## Twotone RB 測量策略

`twotone/rb` 同時涵蓋 reference RB 與 IRB。`target_gate=None` 只跑 reference，arm 軸長度為 1；選 X90／X180／Y90／Y180 時另跑 interleaved arm，arm 0=reference、1=interleaved，使用校準 X90／X180。
兩種模式的 `RUN_SPEC` 寫 Native major 4，保存 `(seed, arm, depth)` 的平均 IQ 與三條座標，不新增逐發統計。

每個 seed／arm 一個 program，板上以 sweep index 遍歷 depth 與 reps。Host 依 seed 跑 reference，再跑可選的 interleaved，分別呼叫 `run_acquire(..., out=buffer[i, j], rounds=cfg.rounds)`。取數回傳已完成 rounds 的平均 IQ；沒有已完成 round 的格子維持 NaN。
Recovery 是 24-element Clifford group 的完整 inverse，以 6-state permutation 程式化生成 CAYLEY／INVERSE_INDEX。
`CAYLEY[i][j]` 是先 C_j 再 C_i，累積為 `acc = CAYLEY[next][acc]`，兩處註解同步維護。
Random prefix 長度與 recovery id 用 LoadValue 從 dmem 查，random 段用 register-driven repeat，固定 n="rand_len"。
空 random 序列交 LoadValue(values=[]) no-op。
Recovery 最多兩個 physical pulses，用 recovery_gate_0／1 兩個 ComputedPulse slot，共用完整 gate_pulses candidates。
不足處用 BasicGate.Id、gain=0 補位，保持 recovery 時長與 depth 無關。
Interleaved arm 與 reference 共用 random seed，每個 random Clifford 後插 target，相鄰 gates 保持分開，各算完整 inverse 並延續 virtual-Z frame。
序列表 owner 是 twotone/_rb_sequence.py。

分析只選所有 arm、depth 均為有限值的 seeds，等權平均。所有 arm 共用一條 IQ 投影軸，各擬合 A*p**depth+B。Load 拒絕多出 round 軸的資料。
Reference 回報 error per Clifford=(1-p_reference)/2；有 interleaved arm 時另報 target error=(1-p_interleaved/p_reference)/2，負值保持原值。
95% interval 對整條 seed curves bootstrap，不包含 gate-dependent／coherent noise 系統誤差。
中止保留 raw 與未完成 slot 的 NaN；少於兩個 seed 或四個 distinct depths 時分析失敗。

## CKP 與 Rabi check

CKP 從 ground／excited maps 抽 resonance traces，用 `analysis.fitting.shared` 共擬合 Lorentzian baseline、scale、width。
兩個 resonance frequency 各自 local，兩個 slope 固定零。
Chi／kappa uncertainty 從具名 global covariance 投影，包含 local frequency cross-covariance，保留完整 covariance。
Backend minimum 或 covariance 無效時 fast-fail。CKPAnalysis 只含 chi、kappa、res_freq，圖交本次 Plots。

`twotone/reset/RabiCheckExp` 保存三分支 gain sweep，run 回純 Result。
Analyze 接 RunRecord 與 None options，接受 cfg=None，回 RabiCheckFit 並發布 fit。
Reset 前分支決定共同 IQ 投影與基頻，reset-only 用同基頻，reset 後追加 Rabi 分支包含基頻與二次諧波。
半峰對峰振幅、phase、相對 contrast 與殘差只描述平均 IQ，不代表 reset fidelity。
數值由同目錄 `fit.py` 擁有，GUI 只投影純量。

## 讀出最佳化

[Readout AutoOpt](ro_optimize/auto/gui.py) 的 cfg 用連續範圍，不指定點數。[Native RunSpec](ro_optimize/auto/data.py) 保存搜尋座標、決策紀錄與搜尋和獨立補量的具名三階 IQ 總和。Analyze 需要同次保存的 cfg，並用紀錄畫 fit 圖、發布搜尋摘要，不重跑搜尋。只有補量得到有效分數時才提出最佳頻率、gain、長度與 readout_dpm 寫回。

Freq、FreqGain、Length 和 Auto 的三階 IQ 總和都用 [`labels.Prepared State`](../../../docs/storage-format-history/2026-12-30-native-fixed-dimensions.md) 標示 g、e 的準備順序。前三個實驗的 Live、Analyze 和 Labber 使用以發數正規化的矩和當次 skew penalty 算 SNR。Length 只累加完整掃描輪次。若 Result 只有分數，分析不補造總和。五個 adapter 的提案條件見[讀出寫回](#讀出寫回)。

[Power QND](ro_optimize/power/core.py) 的 `result.stats.sums` 保存同一發 R1 與 R2 的外積總和。第三維是 R1，第四維是 R2。Labber 維持原有數字特徵軸。

`PowerResult` 用 `Dim("Branch", size=8)` 要求每個 gain 都有[八個分支](ro_optimize/power/guide.md#sequence-and-key-settings)。未量到的分支保留位置，總和填 `NaN`。[存檔和讀檔時自動檢查](../../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)，直接建構時不檢查。

[GE Lookback](ro_optimize/weights/guide.md) 在固定的 RF 條件下量測 π off／on 的平均 IQ。Native 保存 `Time`、`Prepared State` 和兩條平均 trace，不存逐發資料。時間零點是 ADC 窗起點。載入後即使缺少 cfg，也能從這些量重算權重預覽。

使用者 2026-12-27 裁定，以下規則只適用於 GE Lookback 第一版：

- **擷取與擬合。** 每種準備各用一個連續 ADC 窗。超過單窗容量就報錯，不跨次觸發拼接，以免引入時間對齊誤差和漂移。每條 trace 有 N 點時，自動和手動擬合都使用 4 到 `min(64, N−1)` 個基底。基底數小於 N 才能計算 GCV。上限 64 讓分析摘要能保存重建權重所需的複數係數。
- **Analyze。** 只開放 `snr_fraction` 和 `n_basis`，讓操作員用同一份資料比較選窗門檻與擬合結果。實測差分不做平滑，因為平滑後的相鄰點共用樣本，容易讓隨機雜訊看起來像可重現的訊號。
- **Live。** 兩種準備都有資料後，才在 IQ 平面即時顯示未平滑的平均 IQ 差分 Δs（π on 減 π off）。以 ADC 取樣時間標色，讓操作員在取數途中就能看出兩條 trace 在哪些時段分開。

## 讀出寫回

twotone `ro_optimize/length` 的 GUI analyze param 對外命名為 `duration_t0`，表示
`SNR/sqrt(length + t0)` 的 duration-normalization term，不是 penalty strength；
`None` / `0.0` 是純 SNR peak，較小的正值比大正值更偏好短 readout。

twotone `ro_optimize` 的讀出搜尋（Freq、FreqGain、Length、Power、Auto）只接受 pulse readout。這五個入口的 writeback
產生兩層 readout writeback：`best_ro_freq` / `best_ro_gain` / `best_ro_length`
仍是 `$qubit.ext.best_ro_*` 的純量，不從目前表單補來源；當來源 RunRecord 的 `source.cfg` 非 None 且三個 best 值可由本次
analyze result 加上固定 capture 補齊且皆為 finite number 時，adapter 同時提出
ModuleLibrary `$resonator.readout_dpm`，並以 writeback `role_id="readout_dpm"` 標示這個
readout role proposal。有 capture 時，module 後新增 `$resonator.module.readout` row，值為該 capture 解析的最佳化 library key。Apply module 與 slot 後，後續使用該 resonator 的表單改用最佳化讀出。無 capture 時只提出 module；缺值或 non-finite 值略過 module 與 slot writeback。
`readout_dpm` 以 `source.cfg.readout` 作為 template，將 readout
`freq` 設為 `best_ro_freq`、`gain` 設為 `best_ro_gain`、
ADC window 設為 `best_ro_length`。Waveform length 比 ADC window 長 0.03 µs，
使用 `zcu_lab.templates.READOUT_LENGTH_MARGIN_US`。Trigger offset 沿用 Run snapshot。

## 掃描軸與存檔變數

CPMG 的 Native `Requested time`、`Actual time` 與 `Signal` 依 `(Number of Pi, Time point)` 對齊。分析使用量化的 `Actual time`，不以要求值替代。Labber 保留 `lengths`／`signals` 兩個通道與 inner-first 的 `Time Index`、`Number of Pi`。`lengths` 存 s。
RO Auto 保存搜尋點、IQ 總和與決策紀錄。Labber 只匯出搜尋座標和輪次，見[讀出最佳化存檔格式](../../../docs/storage-format-history/2026-12-29-twotone-ro-optimization-native-v4.md)。

Single-tone 與 dual-tone reset 的頻率掃描、dual-tone gain 掃描仍只取平均 IQ。雙音圖的陣列第一維對應 tone 1，第二維對應 tone 2；兩軸等長時也不互換。Dual-tone freq 的 host 掃描和全硬體掃描都保存同一軸序。
兩種長度掃描保存結尾讀出的具名 IQ 總和，從同批 shots 算平均與投影的 shot SEM。只有平均的資料不畫 shot SEM，不補造發數或矩。五個入口的 Native 欄位與 Labber 匯出見[單音與雙音 reset 保存格式](../../../docs/storage-format-history/2026-12-29-reset-single-dual-tone-native-v4.md)。

Bath reset freq/gain 的平均 IQ 軸序是 `(π/2 相位偏移, gain, frequency)`，相位是對 cfg 中 π/2 相位的四個相對偏移。Bath length 的軸序是 `(length, π/2 相位)`，四個相位為絕對角度。Bath phase 保存量化後的絕對相位掃描。
Flux gain/length 依 `(reset 前 π, reset 後 π, 掃描點)` 排列，兩條開關都依未施加、施加排序。Rabi check 依 `(reset 對照分支, gain)` 排列。
Bath freq/gain 仍只取平均。其他五個入口將同發 IQ 總和存為具名統計，從總和求平均；舊 Bath length 檔中只有平均的點，不補造矩。各入口的欄位見 [Reset 存檔格式變更](../../../docs/storage-format-history/2026-12-29-reset-bath-flux-native-v4.md)。

## T1 格點

[T1 的 `sampling`](time_domain/t1/core.py) 隨 RunRecord 保存。`linear` 用等距掃描，`decay` 在 start／stop 視窗內配置非等距的 expts 個延遲。硬體量化後格點重合時，擴大範圍或減少點數，不靜默減點。

一般 T1 的兩種格點都保存同發 IQ 總和，`result.stats.readout` 按名稱讀取發數、平均與矩。固定 tone T1 共用 `T1Result`，但只取平均。掃 tone T1 多存 gain 座標。Workflow 若只取平均，不補 shot 統計。

## Raman 與 STIRAP

Run 要求 centroid3。Analyze 有完整 saved cfg 與合規 counts 時，即使缺 classifier 也可出圖，型別錯誤仍拒絕。只使用計數附帶的矩陣，不從 cfg 補校準。欄位與座標見 [Raman 與 STIRAP 的 Native 格式](../../../docs/storage-format-history/2026-12-29-raman-stirap-native-v4.md)。

## 頻譜與時間掃描

TwoTone FluxDep 的 run 回傳 RunRecord，Analyze 只讀該 source。Half／integer 的選項與對齊用 [`support.flux_alignment`](../support/README.md#flux-對稱點)，和 [OneTone FluxDep](../onetone/README.md#one-tone-adapters) 相同。TwoTone Freq 的 FIT 回傳頻率與線寬及其誤差，fit 圖另交 Plots；TwoTone PowerDep 的 run 回傳 canonical records。

Freq、FluxDep、PowerDep、CKP、Dispersive、AC Stark 與 AC Stark Ramsey 用 `RUN_SPEC` 讀寫 Native major 4。獨立校準 workflow 的[頻率掃描](../../workflows/common/frequency_scan.py)沿用 Freq 的宣告。座標、單位與分支次序見 [Twotone 頻譜與診斷的保存格式](../../../docs/storage-format-history/2026-12-29-twotone-spectra-native-v4.md)。

[Gain Amp Rabi](rabi/amp_rabi/core.py) 和[校準 workflow](../../workflows/common/calibration_acquire.py) 都以 `stats=AmpRabiStats(buffer.array)` 建構 `AmpRabiResult`。從 `result.stats.iq.mean` 讀平均，從 `result.stats.sums` 讀完整總和。分析的 `skip` 不會裁切保存的資料。

TwoTone AmpRabi／LenRabi 的 run 回傳 RunRecord，FIT 以 explicit source 與 typed options 分析，結果包含 scalar 與 core fit_quality，`fit` 圖交給 Plots。校準 pulse module writeback 只從該 source.cfg 複製 qub_pulse。缺 cfg 時，AmpRabi 不提案，LenRabi 只提出 `rabi_freq`。AmpRabi 的滿刻度處理見[振幅 Rabi 寫回](../measure-authoring.md#振幅-rabi-寫回)。
AllXY、LenRabi 與固定設定 ZigZag 的新 Native 檔保存同一批 shots 的具名 IQ 總和。Live、Analyze 和 Labber 的平均 IQ 從這批總和計算，不另存平均值。LenRabi 的 const／flat-top 路徑在 FPGA 掃長度，其他可編輯長度的取樣波形由 host 逐點取數。兩條路徑都在完成一輪後才判斷是否提前停止。獨立校準 workflow 用同一個 LenRabi `RUN_SPEC` 保存，但它只取得平均 IQ，沒有 shot SEM。

ZigZag 的固定設定、頻率掃描與 gain 掃描使用不同 tag。三者的重複次數都從零開始。兩種掃描只取得平均 IQ；頻率盤上存 Hz、分析使用 MHz，gain 在盤上與分析皆用 a.u.。座標、舊檔與匯出契約見[脈衝控制的 Native 格式](../../../docs/storage-format-history/2026-12-29-twotone-control-native-v4.md)。

T2Echo／T2Ramsey 的 Form 使用具名 Input；adapter.run 將頂層 detune_ratio 轉成要求的 `cfg.detune`，並回傳同次 cfg／Result 的 RunRecord。Analysis 回傳 scalar 與 core fit_quality，並發布具名 fit。Ramsey 的操作員摘要從該次 cfg 讀 Reps × Rounds，從 Result 讀實際 detune。Ramsey q_f writeback 必須具有來源 cfg、實際 detune 與已提交的 fringe fit；canonical load 缺實際 detune 時省略此摘要行，寫回只提 t2r。

T1、T2Echo、T2Ramsey、CPMG 和帶 tone 的兩種 T1 都由 `RUN_SPEC` 讀寫 Native major 4。T2Echo 和 T2Ramsey 從同一批 IQ 總和算平均與 shot SEM。硬體量化後的 detune 在 Result 用 MHz，Native 用 Hz；未知與已知為零分開。各入口的[座標、單位與匯出選集](../../../docs/storage-format-history/2026-12-29-twotone-coherence-native-v4.md)依量測分開宣告。

CKP 的 run 配對 cfg 與純 Result 為 RunRecord，兩張 measurement 熱圖分別呈現 ground／excited。FIT 只提交 chi／kappa／res_freq scalar與具名 fit 圖，保留 chi／rf_w／readout_f writeback。
