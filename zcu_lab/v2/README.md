**讀者：** lab-author、agent。找實驗入口、判定程式應放在哪一層，並查共用工具與分析規則。

# v2 experiments

## Reading routes

| 要做什麼 | 入口 |
| --- | --- |
| 新增實驗或改取數 | [擴充教學](../tutorial/README.md)走完新增流程，再從[實驗寫法指南](experiment-style.md)取範本；[Experiment authoring](experiment-authoring.md#寫法慣例)查 cfg、分析與保存寫法。 |
| 接 Measure 表單、Analyze、寫回 | [Measure authoring](measure-authoring.md) 的預演、固定來源與寫回；[GUI contracts](gui-contracts.md) 的 adapter hooks 與 capability。 |
| 設計 live plot 或 Analyze 圖 | [實驗呈現規則](figure-style.md) 的軸、色與誤差棒；下文的[即時圖工具](#即時圖工具)提供 artist 更新。 |
| 掃單 resonator | [One-tone 家族](onetone/README.md) 列出 registry 入口與共用表單。 |
| 配對兩顆 qubit、校準 CZ | [Two-qubit bring-up](two_qubit/guide.md) 的位置綁定和校準路線；從[實驗清單](#two-qubit-實驗清單)選入口。 |
| 保留多類 herald 的結果 | [名稱帶 `_heralded` 的 two-qubit 實驗](#保留多類-herald-的實驗)列入口、分析目標與共用工具。 |
| 量不依賴 classifier 的 T1 | [T1 covariance](twotone/time_domain/t1_cov/guide.md) 用雙發讀出的矩；[Readout chain T1](chain/t1/guide.md)（New Tab → chain → t1） 不需要 qubit drive。 |
| 不等熱平衡就校準 π 與 π/2 gain | [Readout-chain amplitude Rabi](chain/amp_rabi/guide.md)（New Tab → chain → amp_rabi）掃驅動 gain，擬合讀出對之間的轉移機率。 |
| 不等熱平衡就校準 π 與 π/2 長度 | [Readout-chain length Rabi](chain/len_rabi/guide.md)（New Tab → chain → len_rabi）掃 const 或 flat_top 的總長，擬合讀出對之間的轉移機率。 |
| 不等熱平衡就量 T2* 和 Ramsey 條紋 | [Readout-chain Ramsey](chain/t2ramsey/guide.md)（New Tab → chain → t2ramsey）掃兩個 π/2 脈衝之間的等待。 |
| 不等熱平衡就量 T2 echo | [Readout-chain echo](chain/t2echo/guide.md)（New Tab → chain → t2echo）在 π 脈衝前後各掃一半等待。 |
| 量冷 qubit 的 T1 和 X180 翻轉機率 | [Readout-chain X180 T1](chain/x180_t1/guide.md)（New Tab → chain → x180_t1）在每對讀出前打 π 脈衝並掃等待。 |
| 用讀出重複性調增益、長度或頻率 | New Tab → `chain` → `ro_optimize`。[Power](chain/ro_optimize/power/guide.md)、[Length](chain/ro_optimize/length/guide.md)、[Frequency](chain/ro_optimize/freq/guide.md) 只把掃描軸獨立成欄位；其他設定跟著所選 Readout 模組。各 guide 說明選點和寫回流程。 |
| 一次搜尋讀出頻率、增益與窗長 | [`chain/ro_optimize/auto`](chain/ro_optimize/auto/guide.md) 用連讀重複性；[`twotone/ro_optimize/auto`](twotone/ro_optimize/auto/guide.md) 用 g/e IQ 分離 SNR。Agent 可用 [`readout_tune_auto`](../recipes/README.md#讀出調參) 跑讀出鏈。 |
| 檢查固定長度下的頻率 × gain 全圖 | [`chain/ro_optimize/freq_gain`](chain/ro_optimize/freq_gain/guide.md) 用連讀重複性掃兩軸。完成單軸與 auto 後，用於檢查邊界或可疑的峰、初看新樣品，或有時間看全圖時。Agent 可用 [`readout_tune_freq_gain`](../recipes/README.md#讀出調參)。 |
| 改完怎麼驗收 | [Lab 離線驗收](../README.md#實驗定義的離線驗收) 的 Run、Analysis、Save 與表單快照。 |

## 套件邊界

實驗目錄的 `core.py` 擁有 cfg、Result、量測與分析政策。`gui.py` 用 Adapter 值接 Form、固定來源與寫回；core-only caller 不載入 GUI 附件。通用取數放在 [`zcu_tools.experiment.v2.runtime`](../../lib/zcu_tools/experiment/v2/runtime/README.md)；取數程式的宣告與量化查 [Program v2](../../lib/zcu_tools/program/v2/README.md)。

方向由 [ADR-0069〈核心與前端〉](../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)及 [ADR-0072〈實驗計算與 GUI 接線〉](../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)管轄，`.importlinter` C15 擋 core 直接或間接依賴 GUI framework。重載與固定 support 的範圍見[作者的重載規則](measure-authoring.md#實驗重載)。測試框架接縫不 import `zcu_lab`，實驗定義改動走[離線 probe](../README.md#實驗定義的離線驗收)。

實驗作者選擇擬合的資料、參數和 covariance，將 `fit_quality` 附在摘要。數值可用 [`compute_fit_quality`](../../lib/zcu_tools/analysis/fitting/README.md#fitting-helpers) 計算。框架不靠該欄位重判接受或寫回，見 [ADR-0085〈實驗保留的責任〉](../../docs/adr/0085-numerical-fitting-owners.md#實驗保留的責任)。分析的原生回傳值交給 [Measure 摘要驗證](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)，不在 adapter 另寫 serializer。

Gain 和 Freq 掃描各有自己的 Exp、Cfg、Native tag 及 GUI／MCP registry key，不用共用舊 tag 猜掃描軸。從 [`singleshot.t1_tone_sweep`](singleshot/t1_tone_sweep/__init__.py) 和 [`twotone`](twotone/__init__.py) 查 Notebook imports；用各變體的 `AXES_SPEC` 查存檔軸。頻率座標在 Native 用 Hz，在 Result 和圖用 MHz。對舊檔先按 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)分清結果 tag 與 cfg 相容性，再選入口。變體拆分的理由見[掃描身分裁定](../../docs/discussions/2026-12-02-native-sweep-identity-and-selective-read.md)。

## 取數路徑分流慣例

當 delay 機制或 module 組合不同，讓 `run` 做共同前置與分派。各私有 `_run_*` 方法各自建 buffer、`Schedule` 和 program，即使共用同一種硬體迴圈也不把兩條流程混寫。只差掃描座標時可用一條路徑；若保留已分開的路徑，在原處寫理由。各路徑回傳同一種 Result，軸順序和 shape 不依路徑改變。

例如 [`LenRabiExp.run`](twotone/rabi/len_rabi/core.py) 讓 const／flat_top 走 FPGA sweep，其他可調長度的取樣波形由 host 逐長度取數。兩條路徑都不接受原生 arb 資產。看 Result 與部分取數的處理時，從該 core 的 `LenRabiResult` 和兩條取數路徑讀，不從函式名 `_run_for_arb` 推定可用的波形。

## 即時圖工具

[`zcu_lab.v2.support.live`](support/live.py) 提供 `live_line`、`live_errorbar`、`live_scatter` 和 `live_heatmap`。工具只修改傳入 axes 上的 artists，`set` 回傳變動的 artists，不切執行緒、不 refresh、不持有 `Plots` 生命週期。顯示後用 [`@plots.on_plot_thread` 更新 artist](../../lib/zcu_tools/plotting/README.md#原生-matplotlib-更新)；實驗內的呼叫順序見[實驗繪圖步驟](experiment-authoring.md#圖的建立顯示與更新)，分工見 [ADR-0072〈即時圖工具與機制〉](../../docs/adr/0072-module-boundaries.md#即時圖工具與機制)。

誤差棒缺值時可傳 NaN，點仍保留。`live_heatmap` 各欄必須共用 `ys`；若逐欄使用不同 delay grid，參考 [CPMG 的 `_count_map`](twotone/time_domain/cpmg/core.py)。作者自行設定軸、標記和歷史線。圖形呈現邊界由 [ADR-0092](../../docs/adr/0092-experiment-figure-presentation.md#繪圖與限制) 管轄。

## 讀出搜尋的呈現

[`zcu_lab.v2.support.auto_search`](support/auto_search.py) 用同一個搜尋時刻畫分數切面、路徑和每輪分數，並從該狀態產生摘要及短標籤。`draw_auto_search` 重畫 caller 提供的 axes，建圖、軸名與圖例位置仍由各實驗負責。`initial_point` 檢查三個起點欄位是否全填且在範圍內；全空時由粗看選起點。表單的範圍與起點預設值見 [Measure domain support](support/measure/README.md#其他表單初值)。

一般讀出的 [`twotone/ro_optimize/auto`](twotone/ro_optimize/auto/core.py) 用 g/e IQ 和計算 SNR，每個 ADC 窗用一支程式掃頻率與 gain，最後另量一次終點。分析用 Native 搜尋紀錄，格式見[存檔變更歷程](../../docs/storage-format-history/2026-12-17-ro-optimize-auto-search.md)。

## 讀出鏈實驗的位置與名稱

**規則。** 振幅 Rabi、長度 Rabi、Ramsey、echo、X180 T1 與 T1 六個讀出鏈實驗放在 `chain/`。目錄、registry key 與存檔 tag 相同，例如 `chain/t1`；MCP recipe 名稱以 `readout_chain_` 開頭，例如 `readout_chain_t1`。讀出調參的 tag（`readout_tune_*`）不在這條規則內。

**依據。** 使用者 2026-12-17 裁定。

## 讀出鏈的 IQ 正規化

T1 與脈衝讀出鏈用第一輪第一個掃描點的第一個 cycle（16 發）當參考。讀出調校用第一輪第一格的前四個五發區塊，不足四個就用該格全部。這裡的 cycle 或區塊是 [`ReadoutNormalizer`](../../lib/zcu_tools/analysis/readout_normalization.py) 的 repetition，不是轉移統計用的兩發區塊。每發 IQ 在累加前用同一中心、尺度正規化，公式及零尺度的失敗條件見[分析工具的契約](../../lib/zcu_tools/analysis/README.md#49-維讀出鏈統計)。

Readout auto tuning 以粗看第一格的前四個五發區塊為參考，搜尋各輪與終點補量沿用同一中心和尺度。

檔案不保存參考中心或尺度。T1 與脈衝讀出鏈的 `readout.centers_iq` 與 `readout.noise_sigma` 是本次量測的相對值，不可跨次比較，見[存檔格式紀錄](../../docs/storage-format-history/2026-12-13-readout-normalization.md)。

### 讀出鏈的共用取數與位數

[`chain.cycle`](chain/cycle.py) 把實驗提供的操作與兩次相同讀出排成八段 cycle。它接收各實驗已量化的掃描座標，負責正規化、逐輪累加及即時相關圖。各實驗仍決定掃描軸和操作。

[`chain.figures`](chain/figures.py) 把結果框的值取三位有效數字，標準誤寫到同一位，太小會顯示零。標準誤大於值的絕對值時，改由標準誤的三位有效數字決定末位；若非零值會剩不到兩位，只有值多寫到兩位。超出一般十進位顯示範圍時用科學記號。寫回與 MCP 保留原始數值。

### 脈衝讀出鏈的分析圖

讀出鏈家族提供 [`draw_pulsed_chain_fit`](chain/figures.py) 作為可選工具。它畫從 g 開始的轉移機率，每個掃描點附固定讀出參數下的標準誤，擬合線畫在點上。縱軸固定 −0.05 到 1.05，結果框及圖例分別在圖外右上和右下。從 e 開始的轉移也參與擬合與 `J/dof`，但不畫在圖上。

每個實驗在自己的 `core.py` 選擇是否使用這個版面。要自訂時，可以用 [`draw_chain_transitions`、`place_chain_result_box` 與 `place_chain_legend`](chain/figures.py) 組圖，也可自行安排各部分的位置。

振幅與長度 Rabi 使用 [`draw_rabi_markers`](chain/figures.py) 以深灰虛線標 π、點線標 π/2，並各畫 ±1 標準誤的陰影帶。橫軸納入掃描範圍外的標線。圖例標出「π」與「π/2」，數值留在結果框。

### T1 讀出鏈的圖例與結果框

**規則。** 分析視窗為 12 × 9 in。上排整列畫讀出對相關，右上是結果框，壽命與熱布居以值 ± 一個標準誤顯示，位數沿用[讀出鏈的共用規則](#讀出鏈的共用取數與位數)。圖例緊接結果框下方，依序列 `Measured`、`Model fit`，以及有畫出的 `T1 decay alone` 或 `T1b decay alone`。結果框或圖例會蓋到資料時，才提高 y 軸上緣，直到兩者都和資料留出空隙。單一衰減虛線與 `Model fit` 的最大差不到拉高前 y 軸高度的 1% 時，省略虛線及其圖例。量測圖沒有結果框，圖例放右上。

下排左格從 g 開始，右格從 e 開始。各格畫等待後的布居，g 藍、e 紅、f 綠。點與擬合線同色；為了讓密集取樣時仍看得出線，點、誤差棒與圖例標記的不透明度設為 0.35，擬合線維持不透明。兩格共用 y 軸，以兩格點和線的範圍為準，上下各留 10% 空間；誤差棒超出格邊就裁掉。兩格共用一列布居圖例，放在上排 x 軸標籤與下排之間。三格的擬合線都畫在點和誤差棒上方。不畫從 f 開始的布居，因為這類起點少，估計的散布太大。

**依據。** 使用者 2026-12-12 裁定結果框與圖例的位置和順序，2026-12-17 裁定三格版面與 ± 標準誤，並在看過分析圖後裁定上排避讓、下排縮放、擬合線置頂、省略近重合虛線與共用布居圖例，並裁定調淡下排的點、誤差棒與圖例標記。實作見 [Readout chain T1 core](chain/t1/core.py)。

## 振幅 Rabi 寫回

[讀出鏈](chain/amp_rabi/guide.md#next-step)、[TwoTone](twotone/rabi/amp_rabi/guide.md)與 [Mux](mux/amp_rabi/guide.md)的振幅 Rabi 都保留完整的擬合圖與數值。擬合 gain 大於滿刻度（1）時，不提出對應的脈衝和 slot。`ext.pi_product` 仍用擬合的 π gain 乘原脈衝長度，π gain 超過滿刻度時會附註。Mux 分別判斷每個 qubit。

## T1 tone sweep Analyze

**規則。** Single-shot T1 的 Gain 與 Freq 各自分析。Gain 有 AC-Stark 係數時用 `係數 × gain²` 換成平均光子數；Freq 使用記錄的 MHz，固定 gain 不代表固定光子數。新 Gain Run 在硬體取數前拒絕負的 Start 或 Stop，保留舊 signed gain cfg 的讀取與讀出校正。這項檢查不改[表單的掃描輸入規則](../../docs/adr/0073-measure-form-derivation.md#表單只做現成機制做得到的簡單檢查)。

熱圖與速率點使用相同的實際座標，熱圖色格以相鄰座標的中點分界，缺列不補值。兩個完整列顯示座標相同就報錯，不平均、挑列或挪動座標。要用舊 signed gain 的原座標作圖，在 Notebook 省略 `ac_coeff`；`xlabel` 只改速率軸文字。讀出校正用同次 Run 的 saved cfg。

**依據。** 使用者 2026-12-02 裁定拆 adapter 和新 Run 的 gain 限制。見[座標切分討論](../../docs/discussions/2026-12-02-singleshot-t1-sweep-analysis-coordinates.md)；[Gain 圖](singleshot/t1_tone_sweep/guide.gain.md#read-the-figures)和 [Freq 圖](singleshot/t1_tone_sweep/guide.freq.md#read-the-figures)說明如何判讀。

## Mux readout 與表單初值

完整 tone 清單、`participants` 的選取與 lowering 規則見 [ADR-0079〈固定具名元素與參與清單〉](../../docs/adr/0079-form-field-transitions.md#固定具名元素與參與清單)，readout 路由與資料軸見 [ADR-0074](../../docs/adr/0074-flat-readout-module.md)。

[Measure support 的 Mux 表單](support/measure/README.md#mux-表單初值)說明固定 capture、`$participants`、group tone 初值與 one-tone spectroscopy 的 ringup 例外。Mux two-tone spectroscopy 的[表單](mux/twotone_spectrum/form.py)另用固定 relax delay，不讀 T1。接線、功率與 timing 要由操作員核對，初值不是硬體安全保證。

單 resonator 的 `range_find` 與 `freq` 各有 core cfg；共用的是頻率格點和表單起始樹。掃描入口、初值、搜尋與寫回分工見 [One-tone 家族](onetone/README.md#共用表單初值)。Mux 的頻率掃描改用選定 tones 共用的 MHz offset；在 [Mux one-tone guide](mux/onetone/guide.md)查初值與分析來源，逐 tone 寫回的配對與缺資料行為查 [`mux.onetone.gui`](mux/onetone/gui.py)。

## Two-qubit 實驗清單

`qubit1`、`qubit2` 是位置，不是元件名。[Mux 綁定驗證](support/measure/README.md#mux-綁定驗證)說明完整 group 如何驗證、如何在 ref／inline lowering 後核對 tone 數。操作員仍須按 [Two-qubit guide](two_qubit/guide.md#bind-qubit-positions-and-readout-tones) 核對接線及 tone 順序。FTF 控制鏈能執行不表示實機校準或 fidelity 已驗收。

下表是普通入口。除了 Two-qubit single-shot GE 保存逐 shot IQ，其餘都保存兩個位置的 9 格終端聯合計數。要篩單一初態，或保存多類 herald 計數，先看[保留多類 herald 的實驗](#保留多類-herald-的實驗)選對入口。

| 實驗 | Registry key／guide |
| --- | --- |
| Two-qubit single-shot GE | [`two_qubit/singleshot_ge`](two_qubit/singleshot_ge/guide.md) |
| Conditional phase | [`two_qubit/conditional_phase`](two_qubit/conditional_phase/guide.md) |
| Chevron | [`two_qubit/chevron`](two_qubit/chevron/guide.md) |
| Conditional spectroscopy | [`two_qubit/conditional_spectroscopy`](two_qubit/conditional_spectroscopy/guide.md) |
| Conditional spectroscopy vs. coupler bias | [`two_qubit/conditional_spectroscopy_flux_dep`](two_qubit/conditional_spectroscopy_flux_dep/guide.md) |
| Constructive phase | [`two_qubit/constructive_phase`](two_qubit/constructive_phase/guide.md) |
| CZ amplitude | [`two_qubit/cz_amplitude`](two_qubit/cz_amplitude/guide.md) |
| Idle ZZ | [`two_qubit/idle_zz`](two_qubit/idle_zz/guide.md) |
| Idle ZZ vs. coupler bias | [`two_qubit/idle_zz_flux_dep`](two_qubit/idle_zz_flux_dep/guide.md) |
| Local Z | [`two_qubit/local_z`](two_qubit/local_z/guide.md) |
| Paired RB／IRB | [`two_qubit/rb`](two_qubit/rb/guide.md) |

### 保留多類 herald 的實驗

只想篩選單一初態時，用普通實驗的 herald reset。此時 herald 分類只用來篩選，不保存成結果。兩種 `keep` 的格式和 Mux 條件見 [Program 的 Herald resets](../../lib/zcu_tools/program/v2/modules/README.md#herald-resets)，操作見 [Two-qubit guide](two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)。

要分析多個初態時，選名稱帶 `_heralded` 的入口。它們直接取得 herald 與終端分類，不在 reset 階段丟掉其他初態。Native 保存每個已量座標的 81 格聯合計數：兩次讀出各有兩個 qubit，每個位置各分 g、e、Other。不保存逐 shot IQ。Herald Other 留在資料中，不進主估計；終端 Other 與缺類的處理查各 guide。

| Registry key／guide | 分析入口 |
| --- | --- |
| [`two_qubit/conditional_spectroscopy_heralded`](two_qubit/conditional_spectroscopy_heralded/guide.md) | Herald 後輪替四種 X mask，按 herald ⊕ mask 分四組，各擬合一個谷。 |
| [`two_qubit/conditional_spectroscopy_flux_dep_heralded`](two_qubit/conditional_spectroscopy_flux_dep_heralded/guide.md) | 同樣分四組，掃 coupler bias，四張熱圖共同找 integer 與 half flux。 |
| [`two_qubit/conditional_phase_heralded`](two_qubit/conditional_phase_heralded/guide.md) | 同樣分四組，target 從 e 開始的組把 X/Y 反號後合併，找每個 CZ 條件相位 180° 的頻率。 |
| [`two_qubit/local_z_heralded`](two_qubit/local_z_heralded/guide.md) | 同樣分四組，target 從 e 開始的組把 X/Y 反號，另一顆在 e 的組每個 CZ 扣 180°，共用斜率算出兩顆的 local Z 修正。 |
| [`two_qubit/rb_heralded`](two_qubit/rb_heralded/guide.md) | 同樣分四組，各看是否回到自己的起點，每條曲線共用衰減速率，算出 CZ fidelity。 |

用相同合成終端計數對照普通與 heralded 分析，只能核對計算，不能證明實機採集或準備等效。

要從 MCP 執行 recipe，查 [`two_qubit_rb_heralded`](../recipes/two-qubit-guide.md#two_qubit_rb_heralded) 或 [`two_qubit_conditional_phase_heralded`](../recipes/two-qubit-guide.md#two_qubit_conditional_phase_heralded) 的輸入與報告。Recipe 報告與實驗的主估計不一定列相同的分類欄位。

何時另開 heralded 實驗、何時只用遮罩，見 [ADR-0093〈保留獨立 heralded 實驗的條件〉](../../docs/adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)。

### Two-qubit 共用規則

各實驗保有 cfg、Result、取數政策、Analyze、圖與 Form，普通版和 heralded 版也不互相 import。Core 與 Measure 接線依 [ADR-0072〈實驗計算與 GUI 接線〉](../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線) 分工。只有 two-qubit 實驗用的工具放在家族的私有模組，例如[Conditional phase](two_qubit/_conditional_phase.py) 與 [Local Z](two_qubit/_local_z.py) 兩版共用的分析、[RB](two_qubit/_rb.py) 兩版共用的序列平均、[目標態與沒被驅動時的終端結果](two_qubit/_target_state.py)、[四張熱圖共同對齊 coupler flux](two_qubit/_coupler_alignment.py)、[掃 bias 的圖用的單位與掃描前的值](two_qubit/_coupler_bias.py)和[標題的值與誤差取相同小數位](two_qubit/_value_text.py)。其他共用工具在 `zcu_lab.v2.support`：

- [分類校準與計數](support/paired_counts.py)處理 paired 分類，不讀 alias。兩顆 qubit 的 3×3 矩陣由 `qubit_confusions` 取得；修正後的比例用 `joint_populations`，四種 X mask 合併用 `heralded_populations`，誤差用同名的 covariance 函式。擬合單一終端結果的標準誤用 `outcome_fit_errors`。
- [Ramsey 相位](support/paired_ramsey.py)給 target 的 P(e) − P(g) 權重，並由 X、Y 投影算相位的變異。哪些組要反號由各實驗決定。
- RB 的編排從[序列](support/paired_rb_sequence.py)和[排程](support/paired_rb_scheduling.py)查起；[paired RB analysis](support/paired_rb_analysis.py) 宣告 Notebook 也可 import 的 `RBOptions` 與 `RBEstimate`。
- [相位迴歸工具](../../lib/zcu_tools/analysis/fitting/README.md#phase-regressions)提供斜率單位與週期代表值。
- [Measure support 的 Mux 綁定](support/measure/README.md#mux-綁定驗證)驗固定表單 capture 和兩個位置。Readout 初值、是否要求 `$coupler` 及 gate 接線由各 leaf `form.py` 選擇，不共用整張 Form 工廠。改固定支援模組前查[重啟與重載邊界](measure-authoring.md#實驗重載)。

### Two-qubit 持久名稱

- **校準來源。** `aliases.yaml` 把 point 的位置綁到實際元件。CZ gate 的 library key 與 slot 由 [Measure 支援的 CZ gate](support/measure/README.md#cz-gate)產生。手動保存與重測 Local Z 見 [Two-qubit guide](two_qubit/guide.md#save-the-coupler-gate-and-remeasure-local-z)。
- **Native 軸和變數。** 以 [Idle ZZ 的 `AXES_SPEC`](two_qubit/idle_zz/core.py) 查 `sums` 和終端分類軸。Native tag 和 registry key 同名。以 `heralded/local_z` 存的檔案見[改名紀錄](../../docs/storage-format-history/2026-12-21-heralded-local-z-tag.md)。

## Mux flux maps

要選 local 或 global 掃描，先分清是各 participant 的 DC 線還是 group 線：

| 掃描 | Local | Global |
| --- | --- | --- |
| 掃讀出頻率 | [`mux/onetone_flux_local`](mux/onetone_flux_local/guide.md) | [`mux/onetone_flux_global`](mux/onetone_flux_global/guide.md) |
| 掃 drive 頻率 | [`mux/twotone_flux_local`](mux/twotone_flux_local/guide.md) | [`mux/twotone_flux_global`](mux/twotone_flux_global/guide.md) |

用各 guide 查外層 DC 與內層頻率設定。Analyze 以原始 `tone` index 選 participant，校準目的地由[固定來源的 Fluxdep writeback](support/measure/README.md#fluxdep-writeback)決定。Native 保留 tone-major IQ；Labber 匯出按第一軸分成各 tone 的二維 logs，讀取端不重組，見 [Labber 的維度限制](../../lib/zcu_tools/datafile/README.md#labber)。

## Mux qubit numeric cores

Mux drive scan 用 [`RangeCfg`](../../lib/zcu_tools/program/v2/sweep.py) 表示各 tone 的端點，點數由實驗共用。各參與 tone 的座標依點配對，不取 Cartesian product。座標與 IQ 陣列按 `tone_indices` 對應原始 tone 位置；partial IQ 的 NaN 不當成已取數。查各 core 的 cfg、`run` 與 `AXES_SPEC`。例如 [`prepare_frequency_scan`](mux/twotone_spectrum/core.py) 和 [`prepare_amplitude_scan`](mux/amp_rabi/core.py) 準備每 tone 的量化格點，不執行取數；[Mux GE guide](mux/singleshot_ge/guide.md#read-the-figures) 分開說明 Live 的 probe row 與 Analyze 的準備態配色。[GE 共用模型診斷](../../lib/zcu_tools/experiment/README.md#ge-模型診斷)說明診斷圖，名稱由各 core 決定。Lab 的無 GUI 數值 helpers 不經 `support/measure/` 取得資料。

## 序列與量化入口

- 要看普通 T1、固定 tone 或 gain sweep 的量測序列，分別查 [`T1Exp`](twotone/time_domain/t1/core.py)、[固定 tone](twotone/time_domain/t1/t1_with_tone.py)及 [tone gain sweep](twotone/time_domain/t1/scan_t1_with_tone.py)。
- AC Stark 的 [spectroscopy](twotone/ac_stark/guide.md) 和 [Ramsey](twotone/ac_stark_ramsey/guide.md) 是不同入口；[ZigZag core](twotone/zigzag/core.py) 另有 register loop 序列。
- [Actual detune](support/detune.py) 說明 Ramsey／Echo 的 MHz 計算、`time_scaler` 與量化失敗。

## 實驗角色與 device 操作

實驗用具名 cfg 選 driver，Device 層不解讀 qubit、flux 或 RF 角色。[`zcu_lab.v2.support.device`](support/device.py) 集中這些操作：`check_flux_unit` 比對 Info 的單位、不讀硬體；`set_flux` 在寫入前拒絕單位或模式不符，不換算、不切模式或自動開 output。RF 使用 `set_rf_frequency`（Hz）、`set_rf_power`（dBm）和 `set_output`，不把換算藏在 driver 呼叫中。支援的 driver、錯誤與 Stop 行為以各 helper docstring 為準；取數時的 device snapshot 見 [Device 層](../../lib/zcu_tools/device/README.md#實驗控制與-acquisition-snapshot)。

[`zcu_lab.v2.support.flux`](support/flux.py) 則用 caller 提供的校準 frame 與讀值做座標投影，不查裝置。表單初值、picker 與寫回各自選來源和讀取時點，見 [Measure support 的 flux 入口](support/measure/README.md#flux-form-defaults)。
