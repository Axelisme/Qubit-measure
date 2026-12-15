# One-tone 實驗

**讀者：** lab-author。查找 one-tone 的共用表單初值、各實驗入口和 `freq` 的 Python 分析契約。

`zcu_lab.v2.onetone` 有四個實驗。用下列 registry key 找 [`zcu_lab.definitions`](../../definitions.py) 的註冊位置。各 guide 有量測序列、欄位和判讀方式。

- [`onetone/freq` 的窄掃與擬合](freq/guide.md)
- [`onetone/range_find` 的廣掃與搜尋](range_find/guide.md)
- [`onetone/power_dep` 的讀出 gain 掃描](power_dep/guide.md)
- [`onetone/flux_dep` 的 flux bias 掃描](flux_dep/guide.md)

模組遵循 [ADR-0069 的 core 與前端邊界](../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)、[ADR-0072 的實驗計算和 GUI 接線分工](../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)，以及 [ADR-0073 的通用 Form 初值契約](../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值)。

## 共用表單初值

四個實驗的 `make_form` 都用 [`zcu_lab.v2.onetone._form_shared.initial_readout_timing`](_form_shared.py) 填 `readout` Template。該函式的 docstring 列 trigger、pulse 長度的算法與無效 κ 的報錯。ADC window 沿用[Readout 範本的窗口初值](../../README.md#新建-module-的範本)，trigger 用本段的 helper 而非範本的預設值。這個 helper 不設定 post-delay。

[ADR-0072〈Mux group 是實驗室的 component 定義〉](../../../docs/adr/0072-module-boundaries.md#mux-group-是實驗室的-component-定義)也記單 resonator 的飛行時間欄位，以及為何 one-tone 不屬於優先用 readout slot 的實驗。[ADR-0073〈捕捉來源與使用時驗證〉](../../../docs/adr/0073-measure-form-derivation.md#捕捉來源與使用時驗證)說明何時重取來源、何時保留操作員的輸入。

`freq` 和 `range_find` 用 [`initial_spectrum_tree`](_form_shared.py) 共用 readout gain 和平均次數的初值，讀出 timing 仍由上面的 `initial_readout_timing` 設定。`range_find` 在[自己的表單](range_find/form.py)覆寫 sweep 初值；[廣掃的頻率欄位](range_find/guide.md#sequence-and-key-settings)說明要填的端點與單位。`FreqInput` 在 [`zcu_lab.v2.onetone.freq.form`](freq/form.py) 宣告，兩個實驗各自維護 cfg 與 `run`；[`freq` 的 `run`](freq/core.py) 和 [`range_find` 的 `run`](range_find/core.py) 各自建立 sweep，再安排選用的 reset、讀出和取數。[`zcu_lab.v2.onetone._shared`](_shared.py) 是不依賴 GUI 的結果與頻率格點接縫。

Mux 不走這套單 resonator 政策。`mux/onetone`、`mux/onetone_flux_local` 和 `mux/onetone_flux_global` 把 ringup 初值交給 [`mux_readout_initial`](../support/measure/mux_forms.py)。若要查 group 沒有 readout slot 時的 mixer、ADC window 或 ringup 初值，見 [Mux guide〈Readout defaults without a slot〉](../mux/onetone/guide.md#readout-defaults-without-a-slot)。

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

**規則。** 呼叫 `FreqExp.analyze` 時，用 `FreqExp.Options(model_type="hm", fit_bg_amp_slope=True)` 這類實驗選項，不直接傳 `ResonanceOptions`；`FreqExp.Options` 的模型、背景與 delay 欄位與 `ResonanceOptions` 同名，預設值也相同。Pole 數是實驗自己的選擇，不屬於共用擬合器的設定。[`zcu_lab.v2.onetone.freq.core`](freq/core.py) 的 `FreqExp.Options` 和 `FreqExp.analyze` docstring 說明 `fit_mode`、必要資料和不接受其他選項型別時的錯誤。

**依據。** 使用者 2026-12-04 裁定。見[為何不讓實驗和共用擬合器共享選項型別](../../../docs/discussions/2026-12-04-onetone-freq-analysis-options.md)。
