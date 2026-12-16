# `zcu_tools.analysis` 模塊重點文檔

**讀者：** framework-dev。分析核心、純數值工具與前端 adapter 的分工速查。

`zcu_tools.analysis` 放置不依賴 notebook widget 或 Qt widget 的分析核心。各 notebook
與 GUI 套件只負責把使用者事件、圖表容器、與 workflow 狀態轉成這裡的純函式或互動狀態機呼叫。

Package root 在 caller 選用 `fluxdep` 時才載入它。直接使用 `analysis.fitting` 不載入
fluxdep 的互動 line picker，也不要求 QICK。

`spectrum.py` 提供兩個分析 GUI 共用的原始頻譜資料型別，以及 Hz→GHz 與座標遞增排序。
其中 `fluxs` 是座標軸，不是 flux 校正參數。

`dips.py` 的 `find_spectrum_dips(freqs, magnitude, options)` 接受 MHz 與 magnitude，
以兩端中位數直線去背景，回傳依 depth / FWHM 降冪排列的 `SpectrumDip`。
`DipFinderOptions` 預設 prominence 雜訊倍率 5、FWHM 上限 25 MHz、
最小間距 1 MHz，`max_dips=None` 保留全部符合條件的谷。
FWHM 使用半 prominence 的插值寬度，至少為谷兩側頻率步進的平均。
函式先剔除過寬的谷，再依分數貪婪套用間距與數量上限。
它不命名元件、不讀寫資料，也不畫圖。

`survey_spectrum_dips(freqs, magnitude, min_snr=..., max_fwhm=..., min_separation=...)`
接受 MHz 與 magnitude，依序用 SNR、FWHM（MHz）和間距（MHz）篩選谷。
`DipSurvey` 依 SNR ÷ FWHM 排列全部通過的候選。診斷 `rejected` 每個門檻最多列三個落選谷，依 SNR 降冪排列。
`DipGate` 與 `DipEdge` 是回報使用的門檻與掃描端型別。
結果也回報雜訊估計。任一端的三個樣本中，若有去背景後的幅值低於 `−min_snr × 雜訊尺度`，就標記該端。

`failure.AnalysisFailed` 表示數值 owner 已辨識的無法產出分析結果，與任意程式錯誤分開。
Experiment 公開同一型別。Analyze 例外未被 recipe 攔截時，recipe 失敗並保留錯誤診斷。
分類範圍由各數值 owner 文件列明，不以 ValueError／RuntimeError 的文字猜測。

## FAST-DRAG 設計

[`fast_drag`](fast_drag.py) 依 ADR-0072 擁有求解、數值診斷與共用 renderer，不讀寫檔案，也不依賴 Qt。
以時長、載頻、1–7 個諧波及避開窗建立 `DesignRequest`。
`design` 聯合搜尋 I 權重與 β，β 的絕對值不超過時長。N = 1 時，I 維持 cosine，只搜尋 β。
載頻設為 0 時，避開窗填帶正負號的頻率偏移。一光子窗的功率上限是同 I 面積、β = 0 的 cosine 窗功率乘以 10^(−0.2/10)。
當 β 達搜尋邊界，或 N ≥ 2 且最高階權重的絕對值最大時，`DesignResult.warning` 提醒能量可能移到避開清單外。
求解未通過驗收時拋出帶原因的 `AnalysisFailed`，不回退成 cosine。

`sample_waveform` 在呼叫端指定的時間點計算 I、Q 與模長，並以連續波形的峰值正規化。要註冊[公式資產](../resources/waveform_assets.md#fast-drag-公式資產)，呼叫端將時長與係數交給 resources，由它產生與渲染 recipe。

`evaluate` 回傳評分及依輸入順序排列的各窗 dBc，
`spectrum` 則回傳指定 RF 座標的 dBc。dBc 以該波形同階的載頻功率為參考。
`render` 在呼叫端的三個 axes 上畫波形、包絡頻譜與包絡平方頻譜。
I 權重總和非正時評分未定義，仍可取樣與畫圖；評分只用來比較形狀，不是漏出機率。

### β 草稿的決策

`design` 與 I 權重一起搜尋 β，輸出的 β 只是上機前的草稿。上機後以掃 β 的實驗校準決定實際值。例如設計器給出 β = −7 ns，operator 註冊資產後，在 CZ 校準前先掃 β，再以量到的值為準。這條只約束設計器輸出的用途：`design` 不讀量測資料，也不自動跑校準；掃 β 的步驟屬於 CZ 校準路線，目前尚未實作。固定 β = 0 的替代方案在模擬中漏出較高，比較與數字見[討論紀錄](../../../docs/discussions/2026-12-02-fast-drag-designer.md)。使用者 2026-12-02：「那不然这样吧，就恢复贝塔。但实验上的话，应该还是要加一个扫贝塔的前置校准，也就是这个计算机生成的波形应该只是一个草稿的感觉。」

## 逐點 shot SEM

[`shot_uncertainty`](shot_uncertainty.py) 從保留 shots 的 IQ 總和或分類計數估計抽樣誤差。`iq_shot_sem` 接收
ADR-0074 的單次讀出 IQ 總和 `[N, ΣI, ΣQ, ΣI², ΣIQ, ΣQ²]`。它取指定 IQ 投影的樣本標準差，再除以 √N。
I/Q 投影權重可固定或逐點給定。`propagated_iq_shot_sem` 用逐點梯度將獨立 shot 組的 IQ 平均傳遞到一個實數觀測量。
它保留每組的 I/Q 共變異，加總各組的一階變異，再開根號。
`iq_mean_covariance` 用同一組總和算 I、Q 的 2×2 樣本共變異矩陣，再除以 N。例如，MIST 用它計算共用掃描參考後的差值共變異。
只存平均 IQ 時，缺少逐發的散布資訊，無法估計 shot SEM。
`class_probability_covariance` 用保留 shots 的 one-hot 樣本共變異除以 N 估計平均機率的共變異。
對角元素開根號就是各類的二項 SEM。比例為 0 或 1 時樣本變異數為 0，不代表信賴區間。
`corrected_population_sem` 視讀出校正矩陣為已知，用其轉置的逆傳遞 shot 共變異，取對角元素開根號。
它不估計校正矩陣本身的誤差。算不出有限 SEM 時以 NaN 回傳並記錄警告；接近奇異不另設門檻。
兩者都以實際保留的 shots 為分母，不估計輪間散布、RB 的 seed 散布或擬合參數誤差。
少於兩發或缺測（NaN）時，該點誤差未定。負、非整數、無窮計數及其加總溢位會報錯。
[Summed acquisition](../program/README.md#summed-acquisition) 在取數時以
[`AdditiveShotReducer.add`](../program/shot_processing.py) 累加各完成輪的原始矩，分析時才中心化。
兩個 IQ 估計入口用同一個有上限的原始六矩捨入界。界線取決於實收 shot 數，不用名目 Reps × Rounds。
容差內的負中心量可歸零，不截斷小的正估計。矩陣修復與直接投影的檢查不同，同一組矩通過原始矩檢查不保證任意投影可估。
超界中心平方和或交叉共變異與估計溢位會拋出 `IQCovarianceError`（`ValueError` 的子型別）。
無窮矩等不合法輸入不屬於這類估計失敗。
`readout_metrics.first_read_contrast` 保留 R1 均值距離，只省略該點不可估的 SEM 並記錄原因。
MIST Live／Analyze 也保留有限距離，只省略依賴不可估共變異的棒，不替換參考。
`contrast_shot_sem` 將獨立 X／Y 投影的平均值抽樣誤差傳遞到向量長度。恰零時取兩個投影 SEM 的較大者。

## 雙讀出矩的自校準

[`cov_transfer.selfcal_transfer`](cov_transfer.py) 接收兩次讀出的 float64 `(N, 6, 6)`
特徵外積總和。它從共用的 IQ 中心與 Gaussian 寬度估計狀態聯合機率，回傳轉移矩陣、
狀態改變機率及辨識診斷。它不分類，也不擬合延遲曲線。總和格式見 ADR-0074。

## Singleshot 初態與 joint fit

`analysis.fitting.singleshot_rabi` 以共同 PCA 軸與固定 histogram bins，joint-fit raw IQ
的 readout-transition 分布及 Rabi population。Likelihood、backend validity 與候選選擇
由 [fitting](fitting/README.md#fitting-helpers) 擁有。數值選項與參數形狀見
[singleshot_rabi](fitting/singleshot_rabi.py)。

模型為 `p_inf + (p_e0 - p_inf) * exp(-t/t_r) * cos(omega*t + phase)`。
不啟用 decay 時包絡為 1，`t_r=None`。`initial_populations`／`p_e0` 是 pulse 前的狀態，
`zero_length_populations` 是模型在零座標的外推值。Phase 非零時兩者不同。
Phase 以 radians 保存。Caller 可在圖上轉成 degrees。

`initial_state` 選 ground 或 excited，描述 pulse 前的主要狀態，不保證純態，
也不以第一個非零掃描點代替初態。Rabi 將 pulse 前 excited population 限制在所選半區間，
對 pooled histogram 的兩個方向分別擬合，依有效性及 likelihood 選候選。
`max_calls` 限制每個方向的 Migrad budget，兩個方向都會評估。
自由 phase 限制在所選初態方向的 [-π/2, π/2]，baseline 同時限制振幅方向，
使非負座標的 population 維持 [0, 1]。這個 offset 不辨識跨半週期的未知 rotation。
Population、centers 與 confusion matrix 保持物理 g/e 順序。

GE 的 acquired rows 是 probe off/on。分析按 initial_state 映射主要 g/e 順序，不改持久資料。
Confusion diagnostic 使用各自 refined 的 preparation populations，不以第一列推定第二列。
兩組 refinement 從 joint fit 的同一組 seeds 出發，避免分析順序影響結果。

Optimizer 不收斂時不以 initial guess 當校準。實驗 caller 只有在 backend valid、
centers／radius／confusion matrix 有限時才提出校準。
實驗的 acquisition、圖形與 writeback 仍由各 leaf 擁有，不由數值分析決定。

## 49 維讀出鏈統計

[`ReadoutNormalizer`](readout_normalization.py) 收 `(掃描點, repetitions, 每次 repetition 的讀數, 2)` 的 IQ。第二軸是取數的重複次數：T1 每次是一個 16 發的 cycle，調校每次是一個五發區塊。它用第一輪第一點前 `reference_reps` 次（不足就用該點全部）估計 IQ 平均與純量 RMS 距離。此後每發都減去同一平均並除以同一尺度，不旋轉 IQ。尺度為零或非有限時拋出 `ValueError`。見 [lab 的取數規則](../../../zcu_lab/v2/README.md#讀出鏈的-iq-正規化)。

統計量與擬合函式使用呼叫者提供的讀值單位，不自行正規化。
[`readout_chain_round_sums`](readout_chain_stats.py) 讀入一輪的 IQ，按等待點累加 49 個和。
T1 的每個統計區塊有兩發讀出，不是用來估計正規化參考的 16 發 cycle。相鄰配對跨 cycle，但不跨等待點或輪。區塊數與配對數分別計數，各輪的和與計數都直接相加，不保留單發 IQ。

分析庫內部的[讀出鏈模型](_readout_chain_model.py)收讀出窗參數、每點讀對之間的轉移矩陣和輪首布居，不知道 T1 如何參數化等待。它按量測順序傳遞布居，以倍增法算 49 個有限段期望和，並對同一計算做前向微分得到 Jacobian。它也算從輪首布居出發的零等待有限段共變異數，或用 GTH 穩態算長程共變異數。兩者都不以穩態取代有限段期望。

[`readout_chain_correlation`](readout_chain_t1.py) 用各等待點的區塊數加權合併雙發共變異，取 IQ 投影軸。
它把等待前後讀對平均的投影共變異除以讀對平均的投影變異，得到量測圖的無因次相關 `r(τ)`。
可指定同一軸比較另一組和。計算不需擬合，相關不代表激發態布居。

[`fit_readout_chain_t1`](readout_chain_t1.py) 接收 `ReadoutChainT1Sweep` 的等距 µs 等待軸和上述累加統計量，至少需要三個正等待點。
擬合先按動差階數縮放殘差，第二步用第一步的模型估計共變異數，固定權重白化殘差。兩態若含等待 0，該點用從熱布居開始的一輪有限段共變異數。各輪視為獨立，按各維的區塊數或配對數換成平均值的共變異數。正等待和三態各點仍用長程共變異數。
若兩態未收斂且含等待 0，先只擬合正等待。若這次收斂，就以它為起點，用全部等待重做兩步擬合，並重估權重。只有全段的兩步都收斂才採用；重試超時、數值失敗或未收斂時保留首份兩態估計與未收斂旗標。正等待的 J 不參與檢測，也不比較不同權重的 J 來選解。
選定的兩態 J 超過卡方檢測線才擬合三態。兩態（含重試）和三態共用執行緒 CPU 時限。
兩態和三態的每個擬合步驟，以及區間搜尋觸發的每次重擬合，最多評估殘差 500 次。評估額度用完且未達收斂條件時，該步標記為未收斂。
三態數值失敗或超時時，回報兩態與 `three_state_failed`。`converged` 表示回報模型的第一步與最後一次精修都收斂。重擬合成功後，用重擬合的收斂結果取代原第二步。
只有回報三態時，`two_state_converged` 才記錄觸發升階的兩態擬合是否收斂，其餘為 `None`。

擬合不限熱布居順序，擬合後才按布居由大至小命名 g、e、f。兩態只回報一個時間常數。三態按熱起點讀對之後的同態布居相關振幅命名，大者為 T1，另一個為 T1b，另回報 T1b 佔絕對振幅總和的份量。

每輪區間搜尋固定第二步權重、布居標籤和時間常數的特徵值分支。準則差 1 給雙側 68% 區間。一側確定開放時，用準則差 2.71 重找另一側，回報 95% 單側界。

三態的區間搜尋記下每個端點試步的有限 J，即使試步被拒絕或時間常數分支退化也算。
若最低試步比擬合值低超過 0.001，就從該點用原權重與參數範圍重新擬合。用新擬合的參數重新標籤、選特徵值分支、重算所有區間。最多重擬合三次，合計另有 60 秒執行緒 CPU 時限。重擬合超時或數值失敗時，保留上一組擬合與區間。
布居以 log-odds 求端點，避免在接近零時試步飽和。可行點碰到 log-odds 箱界可判定布居的開界。端點數值失敗或兩側都開放時，只回報點估計。
e/f 布居差在準則差 4 的下端不大於 0，或該端數值失敗時，回報標籤警告。T1、T1b 的任一回報端點若和點估計的振幅排序不同，另回報順序旗標。

擬合輸出熱起點模型線和重畫的量測點。T1b 份量達 5% 時，另給較長模態的單獨曲線。誤差棒傳遞逐點長程共變異數，算不出共變異數時省略誤差棒。
輸入不符契約時拋 `ValueError`。首次兩態擬合數值失敗，或取得首份兩態估計前超時，拋 `AnalysisFailed`。

## 五發讀出調參

[`readout_tuning`](readout_tuning.py) 從五發一塊的 IQ 累加 56 個數，跨塊與跨輪可直接相加。這些總和只到二階矩，不足以估計分數的抽樣誤差。
`score_readout_tuning` 從單輪或多輪的總和估計相鄰讀出相關平方 r²、每發保持率 λ 和單發可靠度 R。
`analyze_readout_tuning` 沿掃描軸平滑 log r² 並選點。無效格的 r² 為 0，不參與平滑或選點。
選點與平滑曲線供 caller 顯示，不由分析模組寫回設定。

## Readout QND 指標

`readout_metrics.readout_metrics(sums)` 分析單一 gain 點的
`(8, 6, 6)` shot sums，回傳 frozen `ReadoutMetrics`。
兩個 feature 軸依序是 R1、R2 的 `(1, I, Q, I², IQ, Q²)`。
Branch index 是 `prepare_pi*4 + r1_on*2 + middle_pi`。

SNR、Gaussian 分離保真度與熱布居共用 R1 開、中間 I 的兩製備校準。
保持率、QND、向上／向下翻轉率與中間 π 未作用比例各有 `_on`、`_off` scalar 欄位。
`retention_from_covariance` 用同一校準兩分支的 R1–R2 covariance 檢查保持率。
所有欄位都無單位，不裁切到物理範圍。
缺少 shots 或退化分母使依賴該資料的指標為 NaN，shape 錯誤拋出 ValueError。
模型假設與各欄位的 NaN 條件見函式及結果型別的 docstring。
本模組不分類、不修正 leakage，也不選 gain。

## 多 device flux 座標

`analysis.flux` 擁有線性 flux 數學，不讀 component、record 或檔案，也不畫圖。
`DevicePeriod(period, unit="native")` 保存帶號、有限且非零的儀器值／Φ0。
`FluxFrame(offset, devices)` 保存所有儀器輸出為 0 時的 flux，以及每台儀器的 period。
Offset 以 Φ0 表示，不做 mod 1。空 devices mapping 表示固定 flux。
建構時複製 mapping，各儀器使用自己的原生單位，不換算單位。

Device keys 與投影入口的 `device_name` 共用 `cfg_model.validate_device_name`。
它拒絕 ASCII 點號、空字串與全空白，其餘名稱原樣保留。
Boolean 不算數值。無效 offset、period、unit 或使用中的值會拋出 ValueError。
值的錯誤會指名儀器。

- `flux_from_device_values(frame, values)` 計算 `offset + Σ value / period`。
- `device_value_at_flux(frame, values, device_name=..., flux=...)` 固定其他儀器，求選定儀器達到目標 flux 的值。Half 取 flux=0.5，integer 取 flux=0。
- `offset_for_flux(devices, values, flux=...)` 由目標 flux 扣除各儀器貢獻，反解 offset。

三個入口都將沒有值的儀器視為不貢獻，忽略未校準的額外儀器。
投影不使用選定儀器的當下值。輸入保持不變。
Record 到這些型別的轉換由 resources 負責，Notebook 副軸使用同一投影入口。

- `solve_device_values(frames, targets, device_names=..., fixed_values=...)` 依 ADR-0082 的 flux 公式，聯合求解多台儀器的原生值；未求解但出現在 frame 的儀器須明填固定值，目標不做 mod 1。

`require_matching_device_unit(device_name, actual_unit, expected_unit)` 集中儀器單位的精確比對。
缺單位以 None 表示，視為 native；native 只等於 native，mA 與 A 不換算。
不符時 ValueError 指名儀器與兩個單位。Caller 先選出真正用於換算的值，
再傳入單位字串；本函式不讀 snapshot 或依賴 device。
Dispersive Load、切換 predictor 與 Fluxdep Notebook 的對齊初值共用 `select_fixed_flux_values`。它確認掃描儀器在 predictor 中，再向呼叫方讀其他儀器的記錄值，回傳固定值和當 0 的儀器名。掃描軸與採用的固定值都用 `require_compatible_device_units` 比對。Fluxdep 載入不比對單位；匯出 predictor 時，只比對參與 frame 推導的掃描軸與 snapshot 單位。選填的 component 寫回不比對單位。

`require_compatible_device_units("coil", "A", "native")` 用於接受未記錄單位的分析。
`None`、空白、`native` 與 `a.u.` 都相容。兩個有記錄的單位必須完全相同；
例如 `"A"` 和 `"V"` 不相容，會拋出指名儀器與兩個單位的 `ValueError`。
函式不換算單位，也不改變聯立求解使用的精確比對規則。

## 子模組

[Program V2 取數](../program/v2/README.md#取數與-readout-observation) 的 `shot_sums` 等 reducer 產出 sums 與 moments，不估計不確定度。
例如，[雙讀出矩自校準](#雙讀出矩的自校準)用外積總和估計狀態改變機率。T1 covariance 分析再用這些機率擬合延遲曲線，由 [fitter](fitting/README.md#named-fitting-results) 回傳參數與標準誤差。

- `fluxdep/`：Flux-Dependence Analysis 的選點、filtering、line selection、one-tone peak detection
  共用 kernel。`fluxdep/models.py` 擁有頻譜校正／點位資料、transition 型別與能譜到躍遷頻率的共用轉換；
  `fluxdep/search.py` 負責共用 database search。`fluxdep/flux_frame.py` 從已對齊的譜推導 predictor 的 offset 與 signed periods，並可將結果換算到 component 已有的方向。分析工作檔由 [`resources.fluxdep_session_file`](../resources/fluxdep_session_file.py) 讀寫。
  診斷圖由 plotting 提供，顯示與 export workflow 由 notebook/GUI adapters 管理。
- `dispersive/`：色散分析的前處理、electrical-delay refinement 與 auto-tune 數值核心；契約見 [dispersive README](dispersive/README.md)。
- `fitting/`：擬合模型、shared/fixed fitting、singleshot 與 resonance fitting。契約見 [fitting README](fitting/README.md)。

`singleshot.py` 擁有純數值 shot 分類、Rabi 分類比例及 confusion-matrix correction。
`GECalibration` 保存原始 IQ 座標的 g/e centers、(2,2) preparation populations 與 sigma。
`calc_confusion_matrix` 用明填的 radius 與 consider_other 計算 g/e/other diagnostic；
radius=None 時由 `optimize_ge_radius` 選半徑。選項預設值與畫圖留在實驗。QICK raw buffer 的 accumulator normalization 留在 caller 的實驗 helper；本模組不讀 program metadata。

`analyze_reference_iq` 只收三組 acquired IQ 與準備標籤。它與 centroid3 processor 共用 `utils.shot_classification.nearest_centroid3` 的 g/e/f 最近中心與等距規則。前半訓練 nearest-centroid classifier 與 confusion matrix，後半獨立計算 raw/corrected fractions 與準備標籤錯誤率。最小分離度是最近兩個中心的 IQ 距離除以共用等向 σ。σ² 為 pooled training covariance 的 trace/2；σ 必須為正且有限。矩陣品質由 training confusion 的 condition number 與最小 singular value 表示。Correction 回到準備標籤座標，保留負值與大於 1 的值，不推論參考態純度。`correct_populations` 的既有預設仍 clipping；caller 可用 `clip=False` 保留線性解。

Lab 的 saved-matrix reader 把奇異矩陣當成缺席並記一筆 warning。`correct_populations(..., fallback_on_nonfinite=True)` 在裁切前檢查反解。只要一個原本有限的分類點解成非有限值，就記一筆 warning 並回傳整份原分類陣列，與沒有矩陣時相同。原先缺測的點不算反解失敗。Caller 用物件身分判斷是否實際套用了矩陣，再選用對應的 shot SEM 與圖名。

`classify_reference_iq(signals, centroids)` 將固定三中心套用到任意 scan axes 加最後 shot axis 的 acquired IQ，輸出 scan axes 加 g/e/f fraction axis。它也使用共用 nearest kernel。中心與 IQ 使用相同 ADC 單位，不重訓、不修正。Exact ties 歸最低 label。Caller 用 `correct_populations(..., clip=False)` 套用 reference training confusion；結果仍是 preparation-label 座標，不是 latent energy-state population。

`analyze_centroid3_populations(populations, calibration)` 接收已正規化的 g/e/f fractions 與 caller 從 saved run cfg 取得的 `Centroid3Classifier`。它回傳 `Centroid3IQAnalysis`，包含 raw/unclipped corrected fractions、training confusion 副本及其 condition number/minimum singular value。它保留任意 scan axes，依 prepared rows／measured columns 解矩陣，singular matrix 拋出 LinAlgError。這個入口要求 caller 提供校準；Raman 和 STIRAP 的 saved-counts Analyze 另走可選校正，只共用數值 solver。
`analyze_centroid3_iq(signals, calibration)` 先以 saved centers 分類 acquired IQ，再呼叫同一個 population 入口。兩個入口都不讀 library、Form、program 或硬體，不重新訓練校準，也不重宣告數值結果型別。
完整的 `Centroid3IQAnalysis` 留給 caller 畫 raw／unclipped corrected fractions。
`summarize_centroid3(result)` 產生 `Centroid3Summary`，複製 3×3 training confusion，保留 condition number 與 minimum singular value，不重算分析。超出 float64 範圍的診斷值記為 null，原分析結果不變。摘要大小不隨 scan axes 或 shot 數成長，供實驗回傳與 recipe 解碼。
`Centroid3Summary.from_applied_matrix` 描述這次實際套用的矩陣。沒有校正時，矩陣、condition number 和最小 singular value 都是 null。TypeAdapter 可解碼 null 或重建有限的 float64 3×3 matrix；矩陣內的 null、非有限值與錯 dtype 或 shape 仍拒絕。Saved cfg 不變。

Raman 與 STIRAP 的 saved-counts Analyze 經由 [`correct_saved_centroid3`](../../../zcu_lab/v2/support/singleshot/centroid3_analysis.py) 做選用校正，矩陣由 [`centroid3_confusion_matrix`](../../../zcu_lab/v2/support/singleshot/util.py) 從 saved cfg 讀取。Run lookup 與 Analyze 的 cfg 邊界見 [ADR-0074〈Classifier 隨 readout 保存〉](../../../docs/adr/0074-flat-readout-module.md#classifier-隨-readout-保存)。
