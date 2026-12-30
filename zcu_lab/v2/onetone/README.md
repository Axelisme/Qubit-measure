# One-tone 實驗

**讀者：** lab-author。查找 one-tone 的共用表單初值、各實驗入口和 `freq` 的 Python 分析契約。

用下列 `zcu_lab.v2.onetone` registry key 找 [`zcu_lab.definitions`](../../definitions.py) 的註冊位置。各 guide 有量測序列、欄位和判讀方式。

- [`onetone/freq` 的窄掃與擬合](freq/guide.md)
- [`onetone/range_find` 的廣掃與搜尋](range_find/guide.md)
- [`onetone/power_dep` 的讀出 gain 掃描](power_dep/guide.md)
- [`onetone/flux_dep` 的 flux bias 掃描](flux_dep/guide.md)

模組遵循 [ADR-0069 的 core 與前端邊界](../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)、[ADR-0072 的實驗計算和 GUI 接線分工](../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)，以及 [ADR-0073 的通用 Form 初值契約](../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值)。

## 共用表單初值

OneTone 的 `make_form` 共用 [`zcu_lab.v2.onetone._form_shared.initial_readout_timing`](_form_shared.py) 填 `readout` Template。該函式的 docstring 列 trigger、pulse 長度的算法與無效 κ 的報錯。ADC window 沿用[Readout 範本的窗口初值](../../README.md#新建-module-的範本)，trigger 用本段的 helper 而非範本的預設值。這個 helper 不設定 post-delay。

[ADR-0072〈Mux group 是實驗室的 component 定義〉](../../../docs/adr/0072-module-boundaries.md#mux-group-是實驗室的-component-定義)也記單 resonator 的飛行時間欄位，以及為何 one-tone 不屬於優先用 readout slot 的實驗。[ADR-0073〈捕捉來源與使用時驗證〉](../../../docs/adr/0073-measure-form-derivation.md#捕捉來源與使用時驗證)說明何時重取來源、何時保留操作員的輸入。

`freq` 和 `range_find` 用 [`initial_spectrum_tree` 的 readout gain、掃描、平均與 relax delay 初值](_form_shared.py)，讀出 timing 仍由上面的 `initial_readout_timing` 設定。`range_find` 在[自己的表單](range_find/form.py)覆寫 sweep 初值；[廣掃的頻率欄位](range_find/guide.md#sequence-and-key-settings)說明要填的端點與單位。`FreqInput` 在 [`zcu_lab.v2.onetone.freq.form`](freq/form.py) 宣告，兩個實驗各自維護 cfg 與 `run`；[`freq` 的 `run`](freq/core.py) 和 [`range_find` 的 `run`](range_find/core.py) 各自建立 sweep，再安排選用的 reset、讀出和取數。[`zcu_lab.v2.onetone._shared`](_shared.py) 是不依賴 GUI 的結果與頻率格點接縫。

Mux 不走這套單 resonator 政策。`mux/onetone`、`mux/onetone_flux_local` 和 `mux/onetone_flux_global` 把 ringup 初值交給 [`mux_readout_initial`](../support/measure/mux_forms.py)。[Mux guide 的 Readout 初值](../mux/onetone/guide.md#readout-defaults-without-a-slot)說明有 slot 時保留哪些欄位，沒有時 mixer、ADC window 和 ringup 從何而來。

## `range_find` 的分析與寫回

以下分析規則只適用 `range_find`，不改 `freq` 或 Mux。[`RangeFindExp.analyze`](range_find/core.py) 使用 `zcu_tools.analysis.dips.survey_spectrum_dips` 找谷，再選要命名的谷、配名和組圖；[`range_find.gui`](range_find/gui.py) 把 Analyze 欄位交給 core，並用 Run／Load 的固定 capture 核對已配名稱的頻率順序，不從目前表單重讀。操作員能改篩選門檻；分析不為了配滿名單而自動放寬門檻，避免把雜訊送去寫回。

- Run／Load 名單初值由使用者 2026-11-16 裁定。[Analyze 的名單與門檻](range_find/guide.md#analyze-settings)列出現行初值、空名單的效果和三個門檻；[圖與摘要的讀法](range_find/guide.md#read-the-figures)說明配名和落選符號。
- [ADR-0008〈Parameter upsert〉](../../../docs/adr/0008-cfg-editor-session.md#parameter-upsert)說明哪些谷有寫回列和拼錯名稱的後果；[〈Writeback proposal 與提交〉](../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)說明 Apply 的目的地與提交邊界。
- [靜態分析討論](../../../docs/discussions/2026-12-01-range-find-static-analysis.md)記使用者 2026-11-30 至 12-01 為何取消 picker、限制門檻如何變動、選這套配名和圖例。

## `freq` 的 hanger 初值與 delay

**規則。** `freq` 使用 One pole、模型值為 `hm`、delay 自由擬合、振幅斜率開且二次相位關時，才用投影擬合。`auto` 不適用，有沒有給 delay seed 都可以。該分支不延伸至 Mux 或 power sweep。[數值入口與 delay 診斷](../../../lib/zcu_tools/analysis/fitting/README.md#hanger-投影擬合)說明輸入與失敗條件；投影路徑的 adapter 用數值工具回傳的診斷判定 delay 是否可辨識，不重判 alias。其他 One pole 路徑則檢查是否有 delay seed 或擬合格點是否非等距。

**依據。** 使用者 2026-11-30 裁定投影擬合的適用範圍與寫回分工。見[為何採用投影擬合並限制適用範圍與 delay 寫回，含舊法重播與投影重啟耗時](../../../docs/discussions/2026-11-30-onetone-hanger-projection.md)。框架的通用分工見 [ADR-0085〈實驗保留的責任〉](../../../docs/adr/0085-numerical-fitting-owners.md#實驗保留的責任)。

GUI 的 [`OneToneFreqAnalyzeParams`](freq/gui.py) 預設明選 `hm` 並開振幅斜率；Python 的 [`FreqExp.Options`](freq/core.py) 預設用 `auto` 並關振幅斜率。兩者都不擬合二次相位，並沿用[呼叫端選 pole 數、預設 One pole 的裁定](../../../docs/discussions/2026-12-04-onetone-two-pole-analysis.md#依據)。

GUI 的 [`freq.gui._analyze_options`](freq/gui.py) 從 `$resonator.ext.edelay` 預填 seed；同檔的 `_analyze` 把 GUI `edelay` 傳成 `edelay_branch_seed`。Python 的 `FreqExp.Options` 也用 `edelay_branch_seed` 給 seed。只有 One pole 能用 `edelay` 固定 delay，Two poles 不接受固定值。[Electrical delay seed](freq/guide.md#electrical-delay-seed)說明通道何時算相符和清空欄位的效果。切換 [Two poles 的擬合與判讀](freq/guide.md#fit-a-two-pole-mixture)不改 Run 或 cfg；[擬合後的判讀與寫回](freq/guide.md#next-step)列兩種模式的提案限制，以及 One pole 在掃描太窄或取樣太稀時為何拒絕線寬。

## `freq` 的 Python 分析選項

**規則。** 呼叫 `FreqExp.analyze` 時，用 `FreqExp.Options(model_type="hm", fit_bg_amp_slope=True)` 這類實驗選項，不直接傳 `ResonanceOptions`；`FreqExp.Options` 的模型、背景與 delay 欄位與 `ResonanceOptions` 同名，預設值也相同。Pole 數是實驗自己的選擇，不屬於共用擬合器的設定。[`zcu_lab.v2.onetone.freq.core`](freq/core.py) 的 `FreqExp.Options` 和 `analyze_mean_spectrum` docstring 說明 `fit_mode`、必要資料和不接受其他選項型別時的錯誤。只有舊平均 IQ 時，見[窄掃頻譜離線重分析](../../../migrations/README.md#reanalyze-mean-spectra-offline)。

**依據。** 使用者 2026-12-04 裁定。見[為何不讓實驗和共用擬合器共享選項型別](../../../docs/discussions/2026-12-04-onetone-freq-analysis-options.md)。

## freq 的統計與保存

兩種採樣都從每發積分值扣掉 QICK 的 IQ offset，再用 [product_sums](../../../lib/zcu_tools/program/README.md#reduced-acquisition) 累加完成輪。[`FreqResult`](freq/core.py) 的 `freqs` 是硬體取整後的 MHz。讀 `result.stats.iq.mean` 取平均，將 `result.stats.sums` 交給 [iq_mean_covariance](../../../lib/zcu_tools/analysis/README.md#逐點-shot-sem) 取逐點平均的協方差。廣掃 `range_find` 仍用 `signals`。

Native major 4 保存 `Frequency`（Hz）、`IQ sums` 和標示特徵欄序的 `IQ sums.Moment`，不另存平均。Save 和 Load 接受升掃或降掃，拒絕中途折返。線性掃描硬體取整後相鄰點可能相同，仍可保存；擬合要求內部點嚴格單調。Labber 的 `data` 是從總和推導的平均曲線，不能用來還原散布。舊窄掃只有平均時，請用[離線入口](../../../migrations/README.md#reanalyze-mean-spectra-offline)，不走 GUI 或 Notebook 的一般 Load。

## freq 的分析與寫回

兩種模式都去掉首尾點，用其餘實測頻率上的原始平均 IQ 減去總擬合，算一次 [J/df](../../../lib/zcu_tools/analysis/fitting/README.md#判讀成功與失敗)。One pole 按擬合的獨立實參數計數，固定 delay 不計，給 seed 仍計。Two poles 用 `TwoPoleOptions.fitted_reals`，不對個別 pole 計分。

每個擬合點都要至少三發且平均 IQ 協方差可白化。任一點不合格、自由度不足、分數非有限或雙 pole 無法拆分，摘要的 `j_per_dof` 就是 `null`。不刪點重算，不以分數選模型或決定寫回。圖題和摘要的判讀見 [Read the figures](freq/guide.md#read-the-figures)。

`onetone/freq` 的 Two poles Analyze 直接呼叫 [雙 pole 擬合](../../../lib/zcu_tools/analysis/fitting/README.md#two-pole-iq-fitting)，使用所選響應模型，或在實際擬合的 IQ 窗內由 magnitude 選模型。它發布總擬合，並且只在資料支持拆分時發布有序中心、權重與共同線寬。兩種狀態都不產生 writeback。

`onetone/freq` 的 One pole Analyze 提議 `$resonator.freq`、`$resonator.kappa` 與 `$resonator.ext.theta0`。當來源 RunRecord 的
`source.cfg` 非 None 且 `source.cfg.readout` 是 pulse readout 時，adapter 也提出
ModuleLibrary `readout_rf`，並以 writeback `role_id="readout"` 標示它是 Pulse
readout role 的 proposal；`readout_rf` 是 target name，不是新的 role id。
`readout_rf` 以該 snapshot readout 作為 template，只用擬合中心覆寫
平鋪的 `freq`，gain、waveform length/style、channels、ADC
readout length、trigger timing 等欄位都沿用 snapshot。`source.cfg is None` 或
readout 不是 pulse readout 時，module writeback graceful skip，只保留 parameter items。

`fit_bg_amp_slope` 與 `fit_bg_phase_curvature` 的 GUI 和 Python 預設值見[分析初值](#freq-的-hanger-初值與-delay)。
兩者是獨立選項。fake one-tone 的兩個選項預設都關閉。只有啟用的項才進入
raw-complex refinement；未啟用項固定為零。若 Hanger fit 的 `Qi=None`，consumer 依
`qi_status` 呈現診斷，不將它當成數字，也不因 derived Qi 不可解釋就否決整個 fit。

兩種模式都把表單的電延遲當 seed。留白時以 100 µs 為上限自動搜尋，不重讀 capture。只有 One pole 會提出 delay 寫回，依[投影路徑與 seed 規則](#freq-的-hanger-初值與-delay)判定 delay 能否寫回。等距 alias、未區分的分支或先驗衝突只移除投影擬合的 delay 提案。

One pole 的投影與非投影擬合都要求有可辨識的 saved pulse route，才提出 `$resonator.ext.edelay`。
這一列的值是 `{edelay, res_ch, ro_ch}`，因此 delay 與 route 一起接受或略過。
缺 cfg 的總和資料仍可分析，但不提出 route calibration。Worker 只產生 proposal，
`ContextService` 在 preview／Apply 後負責寫入。One pole core 若收到明確固定的 delay，不搜尋分支。

## freq 的採樣

Onetone/freq 只有一個 Linear／Homophasal 選擇，不另設 Enabled。
Linear 不提供 Homophasal 參數，轉回 core 的 homophasal=None。
Homophasal 的 r_f、rf_w、theta0 必填，分別以 resonator.freq、resonator.kappa、
resonator.ext.theta0 作初值。缺來源或無法求值時留空。
可求值但無效的值保留並顯示驗證錯誤，阻止提交，由 core 驗證，不新增 adapter 驗證。
Adapter 的 run 將頂層 sampling 輸入轉回 core 的 sampling_mode 與 homophasal，widget 不特判實驗。

## FluxDep 存檔

`onetone/flux_dep` 的 Native `data` 是 `(Nflux, Nfreq)` 複數矩陣。Fluxdep 和 Dispersive 選 `data` 與 `Flux device value` 可讀取掃描；另一軸 `Frequency` 是實測 Hz。`Flux device value` 仍用 `a.u.` 保存原數值，實驗自己的分析從 cfg 取 A、V 或裝置原生單位。

`onetone/power_dep` 的 `data` 維序是 `Power`、`Frequency`。`Power` 是實測 DAC gain（a.u.），不是瓦數。`onetone/range_find` 的 `data` 只有 `Frequency` 維。三者都保存複數平均和缺測 NaN，不增加逐發統計。Load 將 Hz 還原成 MHz。Labber 仍匯出 `data` 和原有的軸與單位。

## One-tone adapters

OneTone Freq 提供 route-qualified delay calibration 與 readout writeback；GUI 的 `edelay` 是 seed，不是固定值。兩者的入口見 [One-tone〈Electrical delay〉](README.md#freq-的-hanger-初值與-delay)。
有效 pulse-readout module 提案後，有 capture 時新增 `$resonator.module.readout` ParameterWriteback，值為同份 capture 將 `$resonator.readout_rf` 解析的具體 library key。
Apply 模組列與 slot 列後，resonator 的 readout slot 指向該 library key，不需要 `$qubit` alias。
單 qubit 表單透過 `resonator: $qubit.resonator` alias 讀取 `$resonator.module.readout`，缺 slot 時使用 readout 範本，不讀 qubit 上的舊 slot。
Capture 為 None 時保留原有 scalar 與 module 提案，alias／來源故障沿 owner 契約傳播。
OneTone PowerDep 把 SNR stop control 放進 typed cfg。
OneTone FluxDep 的 run 將同次 cfg 與純 Result 配成 RunRecord，Analyze 只讀該 source。

OneTone FluxDep 用具名 2D `measurement` liveplot。Analyze 畫 `map` 圖，half／integer 的選項與對齊用 [`support.flux_alignment`](../support/README.md#flux-對稱點)，和 Two-tone 相同。
