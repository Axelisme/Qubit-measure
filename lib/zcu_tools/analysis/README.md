**讀者：** lab-author、framework-dev。按資料型別選分析入口，並判斷結果能否用於校準。

# `zcu_tools.analysis`

分析核心接收陣列或具名數值型別，不管理前端 widget、Run 或寫回。[ADR-0072〈模組定位〉](../../../docs/adr/0072-module-boundaries.md#模組定位) 說明框架與 lab 的依賴方向。

## 子模組

| 手上的資料 | 數值入口 |
| --- | --- |
| 單條衰減、振盪或 IQ 共振曲線 | [Fitting](fitting/README.md)，含共用參數及多條曲線 |
| 磁通掃描的頻譜 | [Fluxdep](fluxdep/README.md)，含座標整理、拾點與能譜參數搜尋 |
| One-tone 色散掃描 | [Dispersive](dispersive/README.md)，含電延遲前處理與候選參數分數 |
| MHz 掃描上的幅度谷 | [`dips.find_spectrum_dips` 或 `survey_spectrum_dips`](dips.py)。前者依深度／寬度排序；後者可按 SNR、寬度和間距篩選，並回報落選與掃描端的診斷。 |
| IQ 或已分類的計數 | [`singleshot`](singleshot.py) 做 g/e/other 或 g/e/f 分析；shot moments 的誤差見下節。 |

`analysis.fitting` 不會載入 fluxdep 互動 picker，無須 QICK。[`AnalysisFailed`](failure.py) 代表數值工具已辨識的分析失敗；不從任意 `ValueError` 或 `RuntimeError` 的訊息猜分類。各工具說明哪些狀況會給此錯誤。[ADR-0095 的 Analyze 例外邊界](../../../docs/adr/0095-workflow-recipe-cooperation.md)說明 recipe 如何接到原因並決定是否繼續。

**三態分類。** [`analyze_reference_iq`、`classify_reference_iq`](singleshot.py) 分別從參考 IQ 訓練、套用固定的 g/e/f 中心。中心與新資料須用相同 ADC 單位。若已在 Run 保存 `Centroid3Classifier`，用 `analyze_centroid3_iq`（raw IQ）或 `analyze_centroid3_populations`（已正規化 fractions），不重新訓練。反解用 prepared rows／measured columns；未截斷的校正值可為負或大於 1，其座標是準備標籤，不是潛在能階布居。奇異矩陣不能用來校正。兩次以上獨立讀出的聯合計數用 `correct_joint_counts`，每個類別軸各用自己的矩陣，不裁切。

`Centroid3Summary` 供摘要保存 training confusion、condition number 與最小 singular value；沒有套用矩陣時三欄都為 null。若用 `correct_populations`，預設裁切，顯式 `clip=False` 才保留線性解。`fallback_on_nonfinite=True` 時，只要任一原本有限的點反解為非有限值，就整批保留原分類；呼叫端應按是否實際套用矩陣選誤差與圖名。[ADR-0074〈Classifier 隨 readout 保存〉](../../../docs/adr/0074-flat-readout-module.md#classifier-隨-readout-保存) 指定 Analyze 讀哪一份校準。

## 逐點 shot SEM

[`shot_uncertainty`](shot_uncertainty.py) 估計實際保留 shots 的點平均抽樣誤差。不估輪間散布、RB seed 散布或擬合參數誤差。純平均 IQ 沒有逐發散布，不能估 shot SEM。取數與分析的分工見 [ADR-0093〈Shot sums 與 heralding〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)；單讀出六欄順序見 [Program〈Summed acquisition〉](../program/README.md#summed-acquisition)。

| 要估什麼 | 入口 |
| --- | --- |
| 固定或逐點 IQ 投影的點平均 | `iq_shot_sem`：投影的樣本標準差除以 √N。 |
| IQ 均值共變異或實數函數的誤差 | `iq_mean_covariance` 給均值的 2×2 共變異，即樣本共變異除以 N；`propagated_iq_shot_sem` 用逐點梯度累加獨立 shot 組對變異的貢獻。 |
| g/e/f 等分類比例 | `class_probability_covariance`；對角線開根號就是比例的抽樣 SEM。比例為 0 或 1 時 SEM 為 0，不代表信賴區間。 |
| 矩陣校正後的比例 | `corrected_population_sem` 傳遞抽樣誤差，視校正矩陣為已知；算不出有限結果時回傳 NaN 並警告，不另設近奇異門檻。 |
| 聯合計數的加權和相除，例如合併數組 shot 後的條件機率 | `count_ratio_covariance`，各組 shot 獨立，同一組 shot 算出的比例含相關。計數經 `correct_joint_counts` 修正時，先用 [`measured_count_weights`](singleshot.py) 把權重換回實測計數，再傳入未修正的計數。 |
| X、Y 平均值的向量長度 | `contrast_shot_sem`；呼叫端須確認兩組 shot 平均值獨立，函式不估交叉共變異。長度恰零時用較大的投影 SEM。 |

少於兩發或缺測時該點誤差未定，無效計數會報錯。IQ 矩估計用實收 shot 數給共同的捨入容差，只將容差內的負中心量歸零；通過原始矩檢查不代表每個投影都可估。中心量超界或估計溢位會拋 `IQCovarianceError`，與不合法輸入分開。誤差不可估不代表原觀測值無效。容差的由來見[加總 IQ 矩的捨入討論](../../../docs/discussions/2026-11-23-shared-iq-rounding.md)。

## 雙讀出矩的自校準

[`cov_transfer.selfcal_transfer`](cov_transfer.py) 接收每點兩次讀出的 float64 `(N, 6, 6)` 外積總和，從共用 IQ 中心與 Gaussian 寬度估計狀態聯合機率。結果含轉移矩陣、狀態改變機率及辨識診斷，不分類 shots、不擬合延遲曲線。輸入的特徵排列見 [Program〈Summed acquisition〉](../program/README.md#summed-acquisition)。

## Readout QND 指標

[`readout_metrics.readout_metrics`](readout_metrics.py) 接收單一 gain 的 `(8, 6, 6)` sums，兩個特徵軸分別是 R1、R2，各用 [Program 的六欄順序](../program/README.md#summed-acquisition)；branch index 是 `prepare_pi*4 + r1_on*2 + middle_pi`。結果比較 R1 開與關的保持率、QND 與翻轉率，也回報 SNR、Gaussian 分離保真度、熱布居及 covariance 保持率檢查。

各值無單位、不裁切；缺 shots 或分母退化時，受影響的欄位為 NaN。需核對 [`ReadoutMetrics` 的模型和欄位條件](readout_metrics.py)，不能把推估值當成已修正 leakage 的機率。此工具不分類也不選 gain。

## 49 維讀出鏈統計

[`ReadoutNormalizer`](readout_normalization.py) 接受 `(掃描點, repetitions, 每次 repetition 的讀數, 2)` IQ，固定首輪首點參考批的 IQ 中心與 RMS 尺度，不旋轉 IQ。[Lab 的參考批規則](../../../zcu_lab/v2/README.md#讀出鏈的-iq-正規化) 說明 repetition 的取數意義。統計與擬合不另做正規化。

[`readout_chain_round_sums`](readout_chain_stats.py) 按等待點加總一輪的統計量。T1 統計區塊是兩發讀出，不是參考批的 16 發 cycle。相鄰配對可以跨 cycle，不跨等待點或輪；區塊與配對的計數各自相加。用 [`readout_chain_correlation`](readout_chain.py) 看無因次相關，可指定同一投影軸比較另一組 sums；相關不是激發態布居。

[`fit_readout_chain_t1(waits_us, sums)`](readout_chain_t1.py) 分別接收 µs 等待時間和 `ReadoutChainSums`。共用結果型別 `FittedValue`、`FDetection`、`ReadoutChainReadout`、`ReadoutChainStatus` 在 [`analysis.readout_chain`](readout_chain.py)。等待須有限且非負，至少兩點為正。不要求遞增或等距，可有重複點。第一段從統計量估計共用讀出參數與各等待點的轉移機率。第二段以轉移機率擬合鬆弛曲線。兩態第一段的第二次求解若殘差超過檢測線，就重做三態第一段，不考慮兩態有沒有收斂。`f_detection` 保留兩態的殘差與檢測線。`status` 指出回報兩態或三態，`converged` 表示該模型的四次求解是否全數收斂。任一段數值失敗會指出模型及階段；三態失敗不退回兩態。

壽命與熱布居各回報估計值 ± 一個標準誤。三態依熱布居由大到小命名 g、e、f；布居相關振幅較大的模態叫 T1，另一個叫 T1b。`t1b_share` 是 T1b 在兩個模態的絕對振幅總和中所佔的比例。三態圖在份量至少 5% 時畫較慢模態的虛線。`f_visibility` 是 f 的 IQ 中心到 g–e 線段的最短距離，單位為單軸雜訊的標準差。`j_per_dof` 是第二段每自由度的殘差，用來判斷鬆弛曲線與轉移機率是否相符。

第一段按取數順序傳遞每輪的起始布居，所有等待點的權重都用該段的有限長度與起始布居計算。第二段先用各點自身的標準誤擬合，再在曲線上重算權重，納入不同轉移機率之間的共變異與共用讀出參數的不確定度。未收斂時仍回報估計值與標準誤；掃描無法分辨的方向會得到很大的有限標準誤。

`plot` 的相關點是量到的相關，加上熱起點曲線與有限段模型值之差。等待遠長於 T1 時兩個模型值都趨近 0，點就是量到的相關。誤差棒的算法與缺值見 [`ReadoutChainT1PlotData`](readout_chain_t1.py)。轉移機率的點在與最終曲線一致的讀出參數下重新線性估計，不裁切到 0–1。曲線的等待軸從實測最短到最長；點保留取數順序。

兩種 Rabi、Ramsey 與 echo 都讓 g/e 翻轉機率的上下限由資料決定。不完美的脈衝可改變振幅與收斂值，不必由頻率或壽命補償。上下限不回報，也不是脈衝保真度。

[`fit_readout_chain_amp_rabi(gains, sums)`](readout_chain_pulsed.py) 接收至少四點有限且嚴格遞增的 gain，允許負值。它用同一套兩段擬合回報 π／π/2 gain 與標準誤。三態時對每個不受驅動的態假設各做第一次曲線求解，優先取收斂且殘差最小者，再做一次聯合加權求解。未收斂仍回報數值；三態數值失敗不退回兩態。圖用的逐點機率只回報從 g 開始的那列。

[`fit_readout_chain_len_rabi(lengths_us, sums)`](readout_chain_pulsed.py) 用相同的兩段擬合，接收至少四點有限、非負且嚴格遞增的總脈衝長度（µs）。它擬合單指數衰減與固定相位，回報含上升下降沿修正的 π／π/2 長度及 Rabi 頻率，附各自的標準誤。π/2 長度取非負的第一個相位週期。

[`fit_readout_chain_ramsey(delays_us, sums)`](readout_chain_pulsed.py) 接收至少四點非負、有限且嚴格遞增的等待，回報 T2* 與含施加斜坡的正條紋頻率。T2* 直接由條紋包絡的總衰減率擬合。三態的等待模型只用 f 的平衡布居和一個共用的成對弛豫率描述 f 的變化。脈衝將 g/e 混合，資料無法定出其熱布居比，因此固定為 3:1。三態模型算出的轉移機率小於 0 時取 0，再把該列歸一化成總和 1；沒有負值的列不改動。

[`fit_readout_chain_echo(delays_us, sums, ramp_mhz=...)`](readout_chain_pulsed.py) 接收至少四點有限、非負且嚴格遞增的總等待（µs），用實際相位斜坡（MHz）固定條紋頻率。斜坡未知時報輸入錯誤。三態沿用 Ramsey 的等待模型，在 π 交換前後各算一半熱弛豫。T2 echo 直接由條紋包絡的總衰減率擬合，並附標準誤。

[`fit_readout_chain_x180_t1(delays_us, sums)`](readout_chain_pulsed.py) 接收至少四點有限、非負且嚴格遞增的等待時間（µs）。它擬合 X180 的 g/e 翻轉機率和熱弛豫，以擬合後的熱布居命名 g 和 e。T1 取從熱平衡打一次 X180 後，e 布居中振幅最大的衰減模態。三態且有零等待時，另外回報第一段的 g → f 機率及包含讀出不確定度的標準誤，不用圖上固定讀出參數的誤差棒。

### 讀出鏈只用兩段擬合

**規則。** T1 與之後的脈衝讀出鏈先不假設衰減曲線，估出讀出參數與每個等待點的轉移機率，並在這一步決定用兩態或三態；之後才用物理曲線擬合這些機率。不保留直接從統計和擬合的做法，也不提供切換或退回。一開始就套曲線時，曲線沒有涵蓋的因素會被其他參數吸收，甚至被當成 f 態。先做不依賴曲線的擬合較穩健，曲線不合時也能從 `j_per_dof` 和逐點的機率看出來。

代價是三態需要更多平均才有同樣的精度。用同一批模擬資料比較 `a2412263c` 的直接擬合與 `284e5bb28` 的兩段擬合，每個場景 20 份：依回報的 T1 標準誤換算，三態（V = 0.85 與 1.2）的平均次數中位要 1.5 倍，兩態幾乎相同。衰減改成 exp[0.5(e^(−t/10 µs) − 1) − t/50 µs] 時，直接擬合 20 份全部誤報 f 態，兩段擬合全部維持兩態，`j_per_dof` 中位 4.7。

**依據。** 使用者 2026-12-16 裁定只用兩段擬合，2026-12-17 補充理由與代價。

### 第一段保留 0–1 限制

**規則。** 第一段求解時，每點的轉移機率始終限制在 0–1，交給第二段的也是這個結果。不為了讓 `j_per_dof` 更接近 1 而放開限制，也不改用 log-odds 這類把 0 移到無窮遠的參數。

f 的訊號弱時，這個限制也在幫忙定出 f 的 IQ 中心。從有限制的解出發、放開限制再解一次，160 份模擬 T1 中有 2 份的 f 中心跑到錯的位置，第二段因此完全不合。Log-odds 在機率接近 0 時導數趨近 0，求解器走不動。

代價是 `j_per_dof` 可能偏低。不可能發生的轉移，例如 Rabi 的 g → f，真值是 0；雜訊讓估計值約一半該略小於 0，卻都停在 0，曲線看起來就比實際更合。以 `c01051155` 擬合模擬資料，每點 80,000 個區塊，每組 12 份：三態 Rabi 的 `j_per_dof` 平均是 0.85–0.95，兩態是 0.96–1.01；π 長、π gain 與 T2 看不出偏差。

**依據。** 使用者 2026-12-18 裁定，適用於六個讀出鏈實驗，長期有效。

### 輪首與跨點相關的限制

**規則。** 輪首是每一輪開始的那一刻。分析不要求輪首是熱平衡，也不要求各輪的輪首相同。下一點接著前一點結束時的態，但權重只算同一點內的共變異數，不算兩點之間的相關。

第一段把輪首布居當成共用參數擬合。期望和對輪首布居是線性的，擬合出的值就是各輪的平均。所以輪間不等待、每輪都從 e 出發或各輪不同，都不會讓轉移機率、T1、T2、π gain 與 π 長偏移，標準誤也不變。

忽略跨點相關的代價很小。以 `3f5590806` 計算六個實驗的兩態與三態模擬場景，每點共 80,000 個區塊：每點每輪 8,000 個區塊時，上述主量的標準誤最多差 0.003%；80 個區塊（Reps 10）時最多差 0.3%。

Reps 1 不在這個範圍，標準誤最多差 1.9%。若讀出引起的躍遷又很少、每輪都從 e 出發，求解器可能停在錯的解；模擬的 X180 T1 因此偏了 3.1 個標準誤。

這些結論的前提是 g、e、f 的布居承接全部記憶，而且每輪的轉移機率相同。量測途中 T1 或頻率漂移、讀出腔殘留光子、漏到 f 以外的能階，都沒有算在內。

**依據。** 使用者 2026-12-19 裁定維持現有的權重與模型，只寫明限制。適用於六個讀出鏈實驗，長期有效。

### 五發讀出調參

[`readout_tuning`](readout_tuning.py) 累加五發一塊的二階矩。`score_readout_tuning` 估計相鄰相關平方 r²、每發保持率 λ、單發可靠度 R；現有 sums 不足以估計這些分數的抽樣誤差。`analyze_readout_tuning` 沿掃描軸平滑 log r²，無效格不參與平滑或選點。呼叫端決定是否採用建議點。

## 讀出參數搜尋

[`zcu_tools.analysis.readout_search`](readout_search.py) 依批次的 ln 分數搜尋讀出頻率、gain 與長度。
模組提出下一批座標並記錄選點；取數與終點補量由呼叫端負責。
初始點、框、判斷門檻與模擬核對範圍見 [`readout_search` 參考](readout_search.md)。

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

[`select_fixed_flux_values`](flux.py) 驗證所掃裝置與軸單位，接著只取 frame 所需的其它固定值，回傳值與按 0 計入的儀器名。Fluxdep 的[多譜推導](fluxdep/README.md#推導-predictor-flux-frame)以相容規則比對參與推導的軸與 snapshot，不核對 component 寫回單位。[Resources 的 record 換算](../resources/record_table/README.md#作者-flux-換算)負責從保存資料取得這些輸入。

## FAST-DRAG 設計

[`fast_drag.design`](fast_drag.py) 接收時長、載頻、諧波數及避開窗。載頻為 0 時，窗填帶正負號的頻率偏移。設計未達驗收會拋 `AnalysisFailed`，不回退為 cosine；β 到界，或至少兩個諧波且最高階權重的絕對值最大時，`warning` 提醒檢查避開窗以外是否有強的一光子躍遷。`evaluate` 的評分只比較形狀，不是漏出機率；[`spectrum` 與 `render`](fast_drag.py) 提供 dBc 與圖，`sample_waveform` 給正規化 IQ。資產註冊用 [resources 的 FAST-DRAG 公式資產](../resources/waveform_assets.md#fast-drag-公式資產)；GUI 操作見 [FAST-DRAG 設計指南](../../../docs/fast-drag-guide.md)。

### β 草稿的決策

**規則。** `design` 與 I 權重一起搜尋 β。這個 β 只供上機前起草波形，實際值由 CZ 校準前的 β sweep 決定。這個 sweep 尚未實作。[CZ optimize](../../../zcu_lab/v2/two_qubit/cz_optimize/guide.md) 在已校準的 CZ 上把 β 和另外五個座標一起搜尋，不能代替它。設計器不讀量測，也不啟動校準。固定 β = 0 的替代方案在模擬中漏出較高。

**依據。** 使用者 2026-12-02 裁定。見 [FAST-DRAG 設計的 β 比較與前置校準](../../../docs/discussions/2026-12-02-fast-drag-designer.md)。
