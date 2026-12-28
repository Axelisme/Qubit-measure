**讀者：** lab-author。查逐 shot 取數、分類、分析與校準寫回。

# Singleshot 實驗

- 校準讀出時，先查 [raw IQ 與分類](#singleshot-raw-iq-與分類)，再查 [GE 寫回](#ge-寫回)。
- 驗證狀態準備，查[初態](#singleshot-initial-state)與 [Reset check](#reset-check)。
- 看壽命隨 tone 的變化，分別查 [T1 初值](#tone-t1-初值)和 [Analyze](#t1-tone-sweep-analyze)。

## T1 tone sweep Analyze

**規則。** Single-shot T1 的 Gain 與 Freq 各自分析。Gain 有 AC-Stark 係數時用 `係數 × gain²` 換成平均光子數；Freq 使用記錄的 MHz，固定 gain 不代表固定光子數。新 Gain Run 在硬體取數前拒絕負的 Start 或 Stop，保留舊 signed gain cfg 的讀取與讀出校正。這項檢查不改[表單的掃描輸入規則](../../../docs/adr/0073-measure-form-derivation.md#表單只做現成機制做得到的簡單檢查)。

熱圖與速率點使用相同的實際座標，熱圖色格以相鄰座標的中點分界，缺列不補值。兩個完整列顯示座標相同就報錯，不平均、挑列或挪動座標。要用舊 signed gain 的原座標作圖，在 Notebook 省略 `ac_coeff`；`xlabel` 只改速率軸文字。讀出校正用同次 Run 的 saved cfg。

**依據。** 使用者 2026-12-02 裁定拆 adapter 和新 Run 的 gain 限制。見[座標切分討論](../../../docs/discussions/2026-12-02-singleshot-t1-sweep-analysis-coordinates.md)；[Gain 圖](t1_tone_sweep/guide.gain.md#read-the-figures)和 [Freq 圖](t1_tone_sweep/guide.freq.md#read-the-figures)說明如何判讀。

## Singleshot raw IQ 與分類

Amp Rabi 保留硬體 gain sweep，每個 host round 取所有 gain 的 Reps 筆 raw IQ，跨 round 串接 shots。
Canonical complex128 shape 為 `(Ngain, Reps * Rounds)`，shot_indices 是 inner axis，gains 是 outer axis。
完整 round 立即更新 live populations，取消後未完成 round 保持 NaN。
Analysis 只移除完全缺失的 shot columns，部分缺失的 sweep 明確拒絕。

Len Rabi 用 host `Schedule.scan` 逐 length 取 shots，再寫入 `(Nlength, Nshot)` complex128 row。
此安排限制 FPGA raw buffer 為單一 length。Stop 保留完整 rows，其餘維持 NaN。
Amp／Len 共用 `analysis.fitting.singleshot_rabi` raw-IQ joint likelihood，各自在 core 畫 population、histogram、confusion matrix。
Amp 固定無衰減／零 phase，Initial State 描述 zero-gain 前主要狀態，支援 signed gain。
Amp 從 joint frequency 與 covariance 推導 pi／pi2 gain 與誤差，回 AmpRabiFit；Len 回 RabiJointFitSummary。
兩者 readout 診斷只讀 source.cfg，GUI 校準 writeback 共用 backend validity 與有限校準值檢查。
Analysis 不用外部 confusion matrix。舊 population-only 檔缺 raw IQ，canonical loader 明確拒絕。

Check 在 Analyze 才要求 saved cfg 的 circle／radius，只發布分類 scatter，回 None。
[AC Stark](#ac-stark) 另提供光子數座標的 population 圖。
Tone sweep 的 g／e／Other 即時熱圖放在 `measurement`，最新一列的曲線另放在 `latest`。
其餘分析沿用各自 nullable cfg 契約。
Run 用編譯後的讀出解析 `Classify`。普通 T1、固定 tone、AC Stark 與 Reset check 接受 linear、circle、centroid3，類別與讀錯機率表跟著計數存放，Analyze 不需 cfg。MIST 與 T1 tone sweep 需要 Other，使用 circle。
計數累加、正規化與讀出修正見 [Measure 分類契約](../measure-authoring.md#執行與分析契約)。
Rabi 與 Check 保留單 ADC raw IQ，Rabi 無 classifier 仍可 Run／fit。
Classifier 複數持久格式由 cfg_model 與 core complex codec 擁有。

### 校準與檢查的 Native 保存

GE、Check 和 Qutrit population 保存逐發的 complex IQ 與 shot 索引，缺測位置保留 NaN。GE 與 Qutrit population 另存固定的準備順序；準備索引不是讀出分類。Check 的分析仍用同次 Run 的 cfg 取得 circle 校準。

AC Stark 和 Reset check 保存具名 class counts、當次欄序和可用的讀錯機率表。分析不從 cfg 補校準，也不從欄數推測第三類。新寫 Native major 4，仍可 Load 原本支援的 major 3。各入口的軸、單位與舊檔限制見[格式變更條目](../../../docs/storage-format-history/2026-12-29-singleshot-calibration-native-v4.md)。

## Singleshot initial state

GE、Len Rabi、Amp Rabi 的 Initial State 只影響分析。
Radius 自動搜尋上限為 g/e 中心距離，手動分類可用更大 radius。
Raw-IQ projection likelihood 與 radius 無關，derived confusion／population 用圓內且最近中心的互斥區域。
GE `consider_other` 只控制 radius 選擇的 midpoint-other 懲罰，校正矩陣保留 isolated-other row。
數學、零座標外推與 joint likelihood 見 [analysis owner](../../../lib/zcu_tools/analysis/README.md#singleshot-初態與-joint-fit)。
操作、phase offset 與 writeback 見 [GE](ge/guide.md)、[Len Rabi](len_rabi/guide.md)、[Amp Rabi](amp_rabi/guide.md)。
一般 Len Rabi phase 見 [leaf guide](../twotone/rabi/len_rabi/guide.md)，fringe phase 見 [Ramsey](../twotone/time_domain/t2ramsey/guide.md) 與 [Echo](../twotone/time_domain/t2echo/guide.md)。

## MIST 與 T1

MIST Freq／Power／PreFreq／FreqPower 的 Result 保存具名 g／e／Other 計數。Native major 4 另存當次類別和可用的讀錯機率表；原先支援的 Native major 3 計數檔照常載入。詳見 [MIST 保存格式](../../../docs/storage-format-history/2026-12-29-mist-native-v4.md)。
這四個 MIST 與 Gain／Freq Tone sweep 都需要 g／e／Other。Linear 和 centroid3 不提供 Other，因此 Run 會在取數前停止。先做 single-shot GE circle 校準並套用 Post（含 radius）再重試。MIST 可以在沒有讀錯機率表時取數，Analyze 輸出未校正的分類比例。
其 analyze 接對應 options，允許 cfg=None，只發布 fit。Power 支援 photon 軸與 log scale，FreqPower 只提供已實作的軸選項。
單 sweep 與二維 Ground／Excited／Other 面板發布為 measurement，Population 表示 counts 正規化的三態比例。
Singleshot T1、固定 Tone 與 Gain／Freq Tone sweep 用 typed sampling，analyze 允許 cfg=None。
普通 T1 與固定 tone 接受三種 classifier，每類一欄。Result 直接放具名統計 `stats`，帶著類別名稱和讀錯機率表，用 `estimate_population(s.state)` 得到比例與誤差。兩類用兩態擬合，三類用三態擬合，見 [`fit_population_decay`](../../../lib/zcu_tools/analysis/fitting/multi_decay.py)。兩者用同一型別回傳 `decay_times`（主模在前，兩態只有一個）和同次 joint fit 的 `fit_quality`。Tone sweep 保留 host rounds 與完整 outer-row 篩選，Analyze 發布 `populations` 熱圖和只含四條速率的 `fit`。
T1／Tone 的 `measurement` 分開顯示未施加 π 與施加 π 的兩種準備，每類一欄。Tone sweep 的 `measurement` 含六格熱圖，`latest` 顯示最新掃描點的兩格曲線。

單發 Amp／Len Rabi 和四個 T1 入口新寫 [Native major 4](../../../docs/storage-format-history/2026-12-29-singleshot-rabi-t1-native-v4.md)。T1 的準備索引固定為 0（不施加 π）和 1（施加 π）；它不是量得的初態。各 T1 的 `stats.state` 提供當次的類別與條件計數。Gain／Freq tone sweep 分別保存 `Gain`／`Frequency`，仍只接受 g/e/Other 的 circle 分類。

## AC Stark

`AcStarkResult.stats` 保存 gain、frequency、class 三軸的 shots。Live 與 Analyze 各類一格。共振只從 g/e 的變化找，回傳 `AcStarkAnalysis`，供 `$qubit.ext.ac_stark_coeff` 寫回。`AcStarkExp.plot` 用 `AcStarkPlotOptions` 將同一組計數畫成光子數座標。

## Reset check

`ResetCheckResult.stats` 保存 gain、reset branch、class 三軸的 shots。三個 branch 是 reset 前、reset-only、reset 後追加 Rabi，屬獨立 preparations，不是配對 shot 軌跡。
Analyze 只畫這次讀出有的類別，不提供寫回。

**規則。** [`ResetCheckAnalysis`](reset_check/core.py) 和分析 JSON 的 `summary` 都只統計 reset-only 分支。`mean_p_e`、`max_p_e` 是平均和最高 P(e)，`worst_gain` 是最高 P(e) 對應的 gain，`n_points` 是有效點數。只有 circle 提供最大 Other 比例 `max_p_other`。沒有 Other 時，GUI 不顯示這項數值，Python 回傳 `None`，JSON 留 `null`。

**依據。** 使用者 2026-12-28 裁定。欄名沿用圖上的 P(e)，不重複實驗名稱。未計算的欄位遵循 [ADR-0092](../../../docs/adr/0092-experiment-figure-presentation.md#報告只寫本次做了什麼)。

Other 不等於校準後 leakage，population 不等於 reset-channel fidelity。

## Singleshot adapters

`singleshot/check` 仍允許 raw Run，分析才要求 saved circle 與 radius。
Amp Rabi 串接各 round 的 raw IQ，reset-check 累加各 round 的 class counts。

Singleshot Amp／Len Rabi、Check、ResetCheck、AC Stark 的 run 回傳 RunRecord，FIT 使用 explicit source／typed options／Plots，不在 GUI 數值結果保存 Figure。Rabi 保留完整 numeric fit 供共同 calibration writeback 判斷；ResetCheck 只投影 populations summary，不推導 reset fidelity。[Check 的 `CheckExp.analyze`](check/core.py) 從保存的 readout classifier 取 GE centers；[AC Stark 的 Analyze 接線](ac_stark/gui.py) 從固定參數來源取 chi／kappa／cutoff，再交 core options。
Singleshot T1／Tone／Tone sweep adapters 將同次 cfg／Result 配成 RunRecord。Analyze 使用保存的 readout 校準，向本次 Plots 發布 `fit`；Tone sweep 另發布 `populations`。[普通 T1 與固定 tone](#mist-與-t1)各自以主模的 T1 提案寫回 `$qubit.t1` 與 `$qubit.ext.t1_with_tone`。Tone sweep 不回傳數值摘要或 writeback；光子數換算參數讀取分析的固定來源。
Singleshot MIST Freq／Power／PreFreq／FreqPower adapters 將 cfg 與 Result 配成 RunRecord。FIT 使用 explicit source 與 typed options，只提交空數值結果，fit 圖另交 Plots。只有 Power 使用 ac_stark_coeff／log_scale，FreqPower 不轉交無作用的參數。

上述 MIST adapters 與 Tone sweep 從 Analyze 來源的 `RunRecord.cfg.readout` 呼叫 [`readout_confusion_matrix`](../support/singleshot/util.py)，不讀目前 point 的讀出校準。直接呼叫 core 並提供 `options.confusion_matrix` 時，caller 也須從同一來源經該 reader 取得矩陣或 `None`，不可傳未經 reader 的矩陣或使用目前 point 的值。

## GE 寫回

GE 的 FIT／post 分別發布 `fit`／`post` 具名圖，post 使用已採用的 primary FIT。

`singleshot/ge` 的 Primary 擬合 centers、fidelity、theta、threshold 與 ge_s。
Post 使用同次 Primary 產生完整校準：預設 circle 含半徑和 3×3 矩陣；linear 含角度、門檻和 2×2 矩陣。
Primary 提出只有 g/e 中心的 circle。兩階段各提出一個完整 ModuleWriteback。操作與門檻規則見 [GE guide](ge/guide.md#next-step)。
兩個提案都把 Primary 的 assignment fidelity 寫入 readout module 的 `metadata.fidelity`。
`ge_s` 只留在分析結果；兩者都不另寫 point 參數。

同批 Apply 固定 Primary→Post；分次 Apply 由最後一次完整 replacement 決定。
Post 後再單獨 Apply Primary 會把完整校準換成只有中心的 circle。需要半徑的實驗須做 circle Post。

## Rabi 校準

`singleshot/amp_rabi` 與 `singleshot/len_rabi` 保存單 ADC raw IQ，支援 Pulse 或單 tone Mux。
即時預覽使用此次 Run 的 readout 校準：linear 顯示 g／e，circle 顯示 g／e／Other，centroid3 顯示 g／e／f。Circle 缺 radius 時先做 GE Post 再 Run。
沒有 classifier 時省略 preview，仍可 Run 與聯合 fit，不先要求另一份校準。
Backend valid 且中心、radius、matrix 全部 finite 時提出一個完整 readout ModuleWriteback。
目標由 Run capture 的 `$resonator.module.readout` 解析，缺 cfg／capture 明確失敗。
Pulse 更新 `classifier`，單 tone Mux 更新 `tones.0.classifier`。
共用中立 builder 比對其餘 materialized 欄位並保留 library 原 Spec 的 waveform key。
Adapter 不重跑 fit，不直接 Apply。

`singleshot/len_rabi`在analysis pane提供`decay: bool`，預設啟用衰減包絡；
此選擇不屬於量測cfg，不改變len Rabi的raw-IQ acquisition。
`singleshot/amp_rabi`共用Len Rabi的raw-IQ joint fit，固定無衰減／零相位，提供Initial State與相同的IQ校準writeback。

## Tone T1 初值

固定 tone T1 的[寫回](t1_tone/guide.md#next-step)提供 `ext.t1_with_tone`。
三個表單用這個值作為 Stop 初值來源：[固定 tone 的 Probe exposure time Stop](t1_tone/guide.md#sequence-and-key-settings)，
以及[增益掃描的 Probe length Stop](t1_tone_sweep/guide.gain.md#sequence-and-key-settings)與[頻率掃描的 Probe length Stop](t1_tone_sweep/guide.freq.md#sequence-and-key-settings)。
在程式中搜尋 `ext.t1_with_tone` 找寫回與來源選擇，搜尋 `with_tone=True` 找表單呼叫點。
