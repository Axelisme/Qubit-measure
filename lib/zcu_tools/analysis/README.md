**讀者：** lab-author、framework-dev。按資料型別選分析入口，並判斷結果能否用於校準。

# `zcu_tools.analysis`

分析核心接收陣列或具名數值型別，不管理前端 widget、Run 或寫回。[ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位) 說明框架與 lab 的依賴方向。

## 子模組

| 手上的資料 | 數值入口 |
| --- | --- |
| 讀出鏈的 IQ 與分輪總和 | 修改統計或擬合時，讀[讀出鏈分析](readout_chain/README.md)的配對規則與擬合裁定。 |
| 單條衰減、振盪或 IQ 共振曲線 | [Fitting](fitting/README.md)，含共用參數及多條曲線 |
| 磁通掃描的頻譜 | [Fluxdep](fluxdep/README.md)，含座標整理、拾點與能譜參數搜尋 |
| One-tone 色散掃描 | [Dispersive](dispersive/README.md)，含電延遲前處理與候選參數分數 |
| MHz 掃描上的幅度谷 | [`dips.find_spectrum_dips` 或 `survey_spectrum_dips`](dips.py)。前者依深度／寬度排序；後者可按 SNR、寬度和間距篩選，並回報落選與掃描端的診斷。 |
| IQ 或已分類的計數 | [`singleshot`](singleshot.py) 做 g/e、g/e/other 或 g/e/f 分析；shot moments 的誤差見下節。[`readout_classes`](readout_classes.py) 記錄一個讀出分成哪幾類和校準的讀錯機率表。 |

`analysis.fitting` 不會載入 fluxdep 互動 picker，無須 QICK。[`AnalysisFailed`](failure.py) 代表數值工具已辨識的分析失敗；不從任意 `ValueError` 或 `RuntimeError` 的訊息猜分類。各工具說明哪些狀況會給此錯誤。[ADR-0095 的 Analyze 例外邊界](../../../docs/adr/0095-workflow-recipe-cooperation.md)說明 recipe 如何接到原因並決定是否繼續。

**GE 校準。** 從擬合後的 `GECalibration` 和 g/e 準備 shots 呼叫 [`calibrate_circle` 或 `calibrate_linear`](singleshot.py)，取得可直接保存的 classifier。兩種都扣除擬合出的準備混合。Linear 沿用 Primary 的投影邊界，必要時翻轉方向，嚴格高於門檻才算 e。`calc_confusion_matrix` 仍提供 circle 的半徑與診斷，Mux GE 繼續使用。

**三態分類。** [`analyze_reference_iq`、`classify_reference_iq`](singleshot.py) 分別從參考 IQ 訓練、套用固定的 g/e/f 中心。中心與新資料須用相同 ADC 單位。若已在 Run 保存 `Centroid3Classifier`，用 `analyze_centroid3_iq`（raw IQ）或 `analyze_centroid3_populations`（已正規化 fractions），不重新訓練。反解用 prepared rows／measured columns；未截斷的校正值可為負或大於 1，其座標是準備標籤，不是潛在能階布居。奇異矩陣不能用來校正。兩次以上獨立讀出的聯合計數用 `correct_joint_counts`，每個類別軸各用自己的矩陣，不裁切。

`Centroid3Summary` 供摘要保存 training confusion、condition number 與最小 singular value；沒有套用矩陣時三欄都為 null。若用 `correct_populations`，預設裁切，顯式 `clip=False` 才保留線性解。`fallback_on_nonfinite=True` 時，只要任一原本有限的點反解為非有限值，就整批保留原分類；呼叫端應按是否實際套用矩陣選誤差與圖名。[ADR-0074〈Classifier 隨 readout 保存〉](../../../docs/adr/0074-flat-readout-module.md#classifier-隨-readout-保存) 指定 Analyze 讀哪一份校準。

## 逐點 shot SEM

[`shot_uncertainty`](shot_uncertainty.py) 估計實際保留 shots 的點平均抽樣誤差。不估輪間散布、RB seed 散布或擬合參數誤差。純平均 IQ 沒有逐發散布，不能估 shot SEM。取數與分析的分工見 [ADR-0093〈Shot sums 與 heralding〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)；單讀出六欄順序見 [Program〈Reduced acquisition〉](../program/README.md#reduced-acquisition)。

| 要估什麼 | 入口 |
| --- | --- |
| 固定或逐點 IQ 投影的點平均 | `iq_shot_sem`：投影的樣本標準差除以 √N。 |
| IQ 均值共變異或實數函數的誤差 | `iq_mean_covariance` 給均值的 2×2 共變異，即樣本共變異除以 N；`propagated_iq_shot_sem` 用逐點梯度累加獨立 shot 組對變異的貢獻。 |
| 平均 IQ 的幅值與校正相位 | `iq_magnitude_sem` 和 `iq_phase_sem` 使用原始平均的 I,Q 協方差。相位以弧度表示，傳入固定仿射校正後相對於圓心的 IQ 及校正乘數。導數未定的點回傳 NaN。 |
| g/e/f 等分類比例 | `class_probability_covariance`；對角線開根號就是比例的抽樣 SEM。比例為 0 或 1 時 SEM 為 0，不代表信賴區間。 |
| 矩陣校正後的比例 | `corrected_population_sem` 傳遞抽樣誤差，視校正矩陣為已知；算不出有限結果時回傳 NaN 並警告，不另設近奇異門檻。 |
| 聯合計數的加權和相除，例如合併數組 shot 後的條件機率 | `count_ratio_covariance`，各組 shot 獨立，同一組 shot 算出的比例含相關。計數經 `correct_joint_counts` 修正時，先用 [`measured_count_weights`](singleshot.py) 把權重換回實測計數，再傳入未修正的計數。 |

少於兩發或缺測時該點誤差未定，無效計數會報錯。IQ 矩估計用實收 shot 數給共同的捨入容差，只將容差內的負中心量歸零；通過原始矩檢查不代表每個投影都可估。中心量超界或估計溢位會拋 `IQCovarianceError`，與不合法輸入分開。誤差不可估不代表原觀測值無效。容差的由來見[加總 IQ 矩的捨入討論](../../../docs/discussions/2026-11-23-shared-iq-rounding.md)。

## 雙讀出矩的自校準

[`cov_transfer.selfcal_transfer`](cov_transfer.py) 接收每點兩次讀出的 float64 `(N, 6, 6)` 外積總和，從共用 IQ 中心與 Gaussian 寬度估計狀態聯合機率。結果含轉移矩陣、狀態改變機率及辨識診斷，不分類 shots、不擬合延遲曲線。輸入的特徵排列見 [Program〈Reduced acquisition〉](../program/README.md#reduced-acquisition)。

## Readout QND 指標

[`readout_metrics.readout_metrics`](readout_metrics.py) 接收單一 gain 的 `(8, 6, 6)` sums，兩個特徵軸分別是 R1、R2，各用 [Program 的六欄順序](../program/README.md#reduced-acquisition)；branch index 是 `prepare_pi*4 + r1_on*2 + middle_pi`。結果比較 R1 開與關的保持率、QND 與翻轉率，也回報 SNR、Gaussian 分離保真度、熱布居及 covariance 保持率檢查。

各值無單位、不裁切；缺 shots 或分母退化時，受影響的欄位為 NaN。需核對 [`ReadoutMetrics` 的模型和欄位條件](readout_metrics.py)，不能把推估值當成已修正 leakage 的機率。此工具不分類也不選 gain。

## 五發讀出調參

[`readout_tuning`](readout_tuning.py) 累加五發一塊的二階矩。`score_readout_tuning` 估計相鄰相關平方 r²、每發保持率 λ、單發可靠度 R；現有 sums 不足以估計這些分數的抽樣誤差。`analyze_readout_tuning` 沿掃描軸平滑 log r²，無效格不參與平滑或選點。呼叫端決定是否採用建議點。核對分數曲線與選點索引時，見[五讀窗掃描的參考資料](../../../tests/analysis/readout_tuning_data/README.md)。

## 讀出參數搜尋

[`zcu_tools.analysis.readout_search`](readout_search.py) 依批次的 ln 分數搜尋讀出頻率、gain 與長度。
模組提出下一批座標並記錄選點；取數與終點補量由呼叫端負責。
修改搜尋門檻時，讀[雜訊與門檻](readout_search.md#雜訊與門檻)。初始點、搜尋框與模擬核對範圍按需查閱[讀出參數搜尋](readout_search.md)。

## Singleshot 初態與 joint fit

[Raw IQ 的 `fit_rabi_joint`](fitting/README.md#單發-iq) 同時估計 Rabi 布居及讀出分布。`initial_state` 選脈衝前主要是 g 或 e，不保證初態是純態，也不把第一個掃描點當初態。

[`RabiJointFitResult`](fitting/singleshot_rabi.py) 的 `initial_populations` 是 pulse 前，`zero_length_populations` 是模型在零座標的外推。自由 phase 用 radians，限制為 ±π/2；phase 非零時兩個布居不同。未啟用 decay 時包絡為 1，`t_r=None`。結果保持物理 g/e 順序。GE 的 acquired rows 按 probe off/on 保存，分析才依初態映射 g/e；每列的 confusion 診斷使用該列估出的 preparation populations。校準有效性與寫回邊界見 [Fitting〈單發 IQ〉](fitting/README.md#單發-iq)。

## 多 device flux 座標

[`analysis.flux`](flux.py) 只做座標數學。輸入是 `FluxFrame`、`DevicePeriod` 與各儀器的原生值；flux 和 offset 用 Φ0，period 用帶符號的儀器值／Φ0。[ADR-0082〈Component 保存 offset 與 signed periods〉](../../../docs/adr/0082-component-flux-frame.md#component-保存-offset-與-signed-periods) 是符號、解算式與缺值政策的依據。

| 要算什麼 | 入口 |
| --- | --- |
| 用已讀裝置值求 flux | `flux_from_device_values` |
| 固定其他裝置，求一台在目標 flux 的讀值 | `device_value_at_flux`，half 傳 0.5，integer 傳 0；不使用所選裝置目前的值。 |
| 用目標 flux 扣除各裝置貢獻求未約化 offset | `offset_for_flux` |
| 從單次掃描的 half 與 period 大小校準一台裝置 | `calibrate_device`，依已存的 period 與 offset 定方向及整數分支。只回傳該裝置的 signed period、新 offset 與可供比較的候選 offset，不修改輸入。 |
| 同時求多台裝置的原生值 | `solve_device_values`，須明填 frame 中其他裝置的固定值。 |

[`require_matching_device_unit`](flux.py) 要求字串完全相同，`None` 只當 `native`；聯立求解用這條規則。[`require_compatible_device_units`](flux.py) 按 [ADR-0072 的分析單位相容規則](../../../docs/adr/0072-module-boundaries.md#裝置快照與分析投影)處理未記錄的標籤。空值 `None` 也表示未記錄。兩個入口都不換算。

[`select_fixed_flux_values`](flux.py) 驗證所掃裝置與軸單位，接著只取 frame 所需的其它固定值，回傳值與按 0 計入的儀器名。Fluxdep 的[多譜推導](fluxdep/flux_frame.md#推導-predictor-flux-frame)以相容規則比對參與推導的軸與 snapshot，不核對 component 寫回單位。[Resources 的 record 換算](../resources/record_table/README.md#作者-flux-換算)負責從保存資料取得這些輸入。

## FAST-DRAG 設計

[`fast_drag.design`](fast_drag.py) 接收時長、載頻、諧波數及避開窗。載頻為 0 時，窗填帶正負號的頻率偏移。設計未達驗收會拋 `AnalysisFailed`，不回退為 cosine；β 到界，或至少兩個諧波且最高階權重的絕對值最大時，`warning` 提醒檢查避開窗以外是否有強的一光子躍遷。`evaluate` 的評分只比較形狀，不是漏出機率；[`spectrum` 與 `render`](fast_drag.py) 提供 dBc 與圖，`sample_waveform` 給正規化 IQ。資產註冊用 [resources 的 FAST-DRAG 公式資產](../resources/waveform_assets.md#fast-drag-公式資產)；GUI 操作見 [FAST-DRAG 設計指南](../../../docs/fast-drag-guide.md)。

### β 草稿的決策

**規則。** `design` 與 I 權重一起搜尋 β。這個 β 只供上機前起草波形，實際值由 CZ 校準前的 β sweep 決定。這個 sweep 尚未實作。設計器不讀量測，也不啟動校準。固定 β = 0 的替代方案在模擬中漏出較高。

**依據。** 使用者 2026-12-02 裁定。見 [FAST-DRAG 設計的 β 比較與前置校準](../../../docs/discussions/2026-12-02-fast-drag-designer.md)。
