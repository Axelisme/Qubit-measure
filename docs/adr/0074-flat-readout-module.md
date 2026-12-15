---
status: accepted
---

# 0074 — Readout 模組的設定與校準

## Readout 擁有 generator 與 ADC 配置

**規則。** `readout/pulse` 直接擁有 generator、ADC 和 waveform 的配置，不把 Pulse 或 DirectReadout 當子模組。兩端共用一個高階頻率，不提供純 ADC 模組、Direct 範本或獨立的 ADC 頻率；舊 `onetone/sa` 同時退役，不留相容入口。Readout 可以引用 waveform，不引用 Pulse；Reset 的 Pulse 引用不變。

**依據。** 使用者 2026-10-15 裁定。讓 generator 與 ADC 在同一個 module 設定，免除重複的頻率與通道配置，Pulse 與 Mux readout 也用同一種所有權。退役 `onetone/sa` 的變更見 Git `d8c3c9541`。模型欄位、單位和引用見 [cfg_model 的 Readout 模型](../../lib/zcu_tools/cfg_model/README.md)，巢狀 ramp 引用見 [`FlatTopWaveformSpec`](../../lib/zcu_tools/cfg_model/waveform.py)；可設定的參數名與拒絕條件見 [native readout module](../../lib/zcu_tools/program/v2/modules/readout.py)。

## Mux readout 保存有序 tones

**規則。** `readout/mux` 共用 generator 和取數時間窗。Tone 順序決定資料軸；顯示 label 與 ADC 編號都不重排資料。Lab adapter 要從 mux group 建初值時，讀這次固定 capture。已有 readout slot 時是否引用或複製，由實驗決定，見 [Lab 的 Mux 表單初值](../../zcu_lab/v2/README.md#mux-readout-與表單初值)。Form 可逐欄編輯固定槽位，但不猜硬體與校準值；core 仍接收普通的 tone list，不擴充 `InputPolicy`。

**依據。** 使用者 2026-10-20 同意由 group 建可逐欄編輯的固定清單，2026-10-21 的紀錄確認用固定 model-list，歷程見 Git `2277294b9`。Mux 設定與不提供 module 原生 sweep 是 agent 選擇，使用者 2026-11-18 過目但未裁定。配置限制見 [cfg_model README 的 mux readout 欄目](../../lib/zcu_tools/cfg_model/README.md)；Form adapter 的[固定元素宣告](../../lib/zcu_tools/gui/form_adapter/README.md#固定元素宣告)與[原生 model lists](../../lib/zcu_tools/gui/form_adapter/README.md#native-model-lists)說明固定範圍和編輯入口。元件順序的 lab 契約見 [ADR-0072〈Mux group 是實驗室的 Component 定義〉](0072-module-boundaries.md#mux-group-是實驗室的-component-定義)。

## Classifier 隨 readout 保存

**規則。** 校準跟 library readout module 一起保存。Pulse readout 和每個 mux tone 可以沒有 classifier。Readout 宣告與播放不分類；消費端從此次 run 的 cfg 取校準，不查 live library。舊 point 的 `readout_cal` 不讀、不寫、不遷移；以 readout 重做相應校準。Writeback 核對捕捉目標及非更新欄位，不猜目標；已存 classifier 不隨其他欄位改動自動清除，也不含可供比較的校準時設定。更換設定後由操作員重做相應校準。

**依據。** 使用者 2026-10-29 裁定，見[分類校準的儲存位置取捨](../discussions/2026-10-29-readout-classifier.md#考慮過的選項與比較)。校準隨 readout 保留，不另建實驗儲存。當時新增 `classifier` 只改 cfg 內容，不升 `data.h5` 的容器版本。是否需要在取用時比對校準設定還不確定，使用者選擇先不做。各分類器的局部類別軸是 agent 選擇，使用者 2026-11-18 過目但未裁定；這不影響 [ADR-0093](0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)的取數軸分工。型別、矩陣方向與 IQ 座標見 [cfg_model README 的 ReadoutClassifier 欄目](../../lib/zcu_tools/cfg_model/README.md)，按 ADC 取校準和分類邊界見 [Program readout](../../lib/zcu_tools/program/v2/modules/README.md#readout-configuration)。GE 仍可分開 Apply，但最後套用的完整提案生效；[Measure writeback 的 GE 提交順序](../../lib/zcu_tools/gui/app/measure/writeback/README.md#complete-module-proposals)有例子。早期討論所說的順序無關已不適用。早期的取數入口也已由下文的原生 QICK projection 分工取代。

**規則。** `analysis.singleshot` 負責 GE 的 confusion 與 population correction 數值，lab 決定分析選項、圖和寫回的校準提案。對 Raman／STIRAP，Run 要求指定 ADC 的 centroid3；Analyze 讀已分類計數，只用合法 saved cfg 的矩陣。無校準或矩陣不可用時仍可報分類比例；不放寬錯型、未知 ADC 或非法 cfg。兩階段都不用模擬真值。對其餘輸入都有效的已分類 counts，若保存矩陣奇異或原本有效的點解出非有限值，記一次警告，整次 Analyze 採既有的無矩陣路徑。原有的擬合、摘要及寫回提案沿用該路徑，不因此新增提案；正常無矩陣不警告。缺點或缺 SEM 不單獨觸發這個退路。Raman／STIRAP 的 centroid3 校正結果以 preparation label 為座標，不是能量態純布居，也不是 readout fidelity。

**依據。** 使用者 2026-11-23 裁定，見[奇異矩陣視同沒有](../discussions/2026-11-23-singular-matrix-as-absent.md)與[Raman／STIRAP 的 Run 和 Analyze 分界](../discussions/2026-11-23-classified-raman-stirap-analysis.md)。GE 的數值 owner 見 [Analysis 子模組](../../lib/zcu_tools/analysis/README.md#子模組)，lab 的校準提案見[〈執行與分析契約〉](../../zcu_lab/v2/measure-authoring.md#執行與分析契約)，品質判準見[〈Readout 分析與 writeback〉](../../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)。取數時分類及遮罩見 [ADR-0093〈Shot sums 與 heralding〉](0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)。

## 原生 QICK projection 的 readout 與 caller 分工

**規則。** 普通 `acquire` 保留原生 IQ 和 QICK projection；呼叫端明填原生 `threshold`／`angle`，並對 ADC 順序、覆蓋範圍與校準是否適用負責。Readout 不翻譯 classifier、不補缺參數，也不在校準不足時自行退回普通 IQ。原生 projection 的 IQ 表示見 [Native acquisition](../../lib/zcu_tools/program/README.md#native-acquisition)；普通 `acquire` 不接 host 分類或 herald 選項；原生 threshold 不與 [逐 shot 遮罩](0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)並用。

**依據。** 使用者 2026-10-29 裁定保留等效 IQ，使原有 IQ 分析可以讀 0 到 1 的結果；使用者 2026-10-31 裁定由實驗呼叫端手動傳參。[當時由 module 產生 acquire options 的方案](../discussions/2026-10-29-readout-classifier.md#結論)不是現行 QICK projection 的契約；10-31 移除沒有 caller 的轉譯 helper，避免模組替實驗選擇通道、參數或退回 IQ，見 Git `dda262afd`。

## Owner 不變，caller 不重建舊配置

**規則。** `cfg_model` 擁有持久 Spec、驗證與引用展開；`program` 擁有 native 轉換、QICK 宣告與排程；`resources` 擁有 library 文件與 I/O。`gui.form_adapter` 從實驗 cfg 與持久 Spec 推導 Form，Library entry 表單仍歸 session。Program 可重用 Pulse 播放，呼叫端不組裝另一份 ADC cfg，也不查全域 library。不為了復原舊配置另建 registry、factory 或跨 owner resolver。

**依據。** 沿用 [ADR-0072 的模組定位](0072-module-boundaries.md#模組定位)、[ADR-0065 的 Measure 固定來源與 Run 交接](0065-cfg-editing.md#固定來源與-form-library-key)與 [ADR-0073 的 Form 推導](0073-measure-form-derivation.md#form-的形狀與初值)。局部硬體接線見 [Program readout](../../lib/zcu_tools/program/v2/modules/README.md#readout-configuration)。

## 高階頻率與低階 words 分開

**規則。** Pulse readout 只收一個語意頻率，Mux 則每個 tone 各有一個。Program 各按 generator 和 ADC 的 mixer／downconversion 規則編碼，不把成對 register words 暴露成兩個 cfg 頻率。

**依據。** 沿用使用者 2026-10-15 的[單一 Readout 頻率](#readout-擁有-generator-與-adc-配置)。[Readout table sweeps](../../lib/zcu_tools/program/v2/modules/README.md#readout-table-sweeps)說明 QICK 逐點更新這對 words 的接縫。當時模擬的 accumulated、raw 與 decimated 共用平鋪的讀出 plan；這次變更只改表示，不改數值單位或物理模型。現行讀出 plan 的分工見 [ADR-0094〈ADC plan〉](0094-simulation-readout.md#adc-plan)。

## 表單與持久資料

**規則。** Form 直接編輯平鋪 Readout，通道必填、不推導。Library 只在容器結構改變時升版，不因 module 或 waveform 欄位形狀改變而升版。舊 nested Readout 與 Direct 條目由作者按 library key 重建，不加相容讀取。實驗 cfg 是否升 major 與宿主 wire 版號及 GUI revision 分開，由各 owner 按自己的契約決定。歷史 Run 的 cfg 不可用時如何保留有效資料，見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

**依據。** 使用者 2026-10-15 裁定：改 module 不等於改容器。Readout 平鋪改了實驗 cfg，沒有改 Library、Parameter、Native 或 ledger 的外層格式。現行容器另因 `gates` 分區改版，見[存檔格式變更歷程](../storage-format-history/2026-12-05-cz-gate-module.md#module-library-21)。Form wrapper 與 waveform 引用見 [Form adapter](../../lib/zcu_tools/gui/form_adapter/README.md)。

## Shot sums 與 heralding

取數時分類、reducer 與 Result 的分工移見 [ADR-0093〈Shot sums 與 heralding〉](0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)。

### 選用校正後的 IQ 矩

如何留在普通 QICK 平均的零點移見 [ADR-0093〈選用校正後的 IQ 矩〉](0093-acquisition-reduction-and-masks.md#選用校正後的-iq-矩)。

### Herald reset 與逐 shot 遮罩

共用 readout 與取數層的遮罩消費移見 [ADR-0093〈Herald reset 與逐 shot 遮罩〉](0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)。

### 保留獨立 heralded 實驗的條件

單類篩選和保留多類計數的分界移見 [ADR-0093〈保留獨立 heralded 實驗的條件〉](0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)。
