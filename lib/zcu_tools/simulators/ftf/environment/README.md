**讀者：** framework-dev、agent。組裝 FTF 環境，沿取數流程找控制、讀出、重用及診斷的接點。

# FTF 模擬環境

[`zcu_tools.simulators.ftf.environment.ftf`](runtime.py) 接受 `FTFSettings` 或模型 YAML 路徑，以及呼叫端提供的 `soccfg`。工廠建立一份 `SimulationEnvironment`。它按 `dc_bias.sources` 的名稱建立固定 V/A 的 `FakeDevice`，以同名作為重接位址，並在建構時套用初值。回傳前若建構失敗，工廠關閉已建立的 devices；若清理也失敗，兩個錯誤都保留。回傳後的資源交付及關閉見 [Simulators〈Environment ownership〉](../../README.md#environment-ownership)。

用 [FTF 啟動方式](../../../../../zcu_lab/simulation_envs/FTF/README.md) 建工作副本、從 GUI 或 Notebook 接線。用 [FTF YAML 欄位指南](../../../../../zcu_lab/simulation_envs/FTF/field-guide.md) 填設定，用 [FTF config](../config/README.md) 查驗證錯誤。框架如何隔離裝置模型見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../../../../../docs/adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)；獨立板卡和環境工廠的邊界見 [ADR-0097〈Python 是環境入口，preset 的 YAML 是參數〉](../../../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。

<a id="workers-and-engine-budget"></a>

## 執行資源與選路入口

- 從 Program 追到模型，讀[控制轉換](#control-conversion)和 [FTF 固定座標模型](../physics/README.md)。
- 查 ADC 路由、取樣與近似，從[讀出與取樣](#readout-and-sampling)開始。要追跨次讀出的布居，讀[腔驅動與投影續算](#cavity-drives)。

`ftf` 的 `workers` 是環境內 Evolution 的平行寬度，直接呼叫預設為 1。GUI、Notebook 怎麼留 CPU 給主機，見 [lab 的 workers 設定](../../../../../zcu_lab/simulation_envs/README.md#workers-與-startup-preparation)；平行和 BLAS 限制見 [Evolution 的執行契約](../../../simulate/evolution/README.md#accuracy-failures-and-lifecycle)。

`families` 限制 FTF 交給 Evolution 的 spans，含第一個控制或非零探測音起的投影續算。兩者都沒有的讀出間隔不走選路。未知名稱在建構時拒絕。FTF 不提供每段指定算法的工廠參數。候選、guard 及沒有可用算法時如何處理，見 [ADR-0078 的 Evolution 邊界](../../../../../docs/adr/0078-evolution-module-boundary.md)和 [Evolution〈Decision graph〉](../../../simulate/evolution/README.md#decision-graph)。哪些機制值得加入、哪些條件只保證能算，見 [ADR-0086](../../../../../docs/adr/0086-simulator-charter.md#支援格與模擬器邊界)。

<a id="startup-preparation"></a>

### FTF 的背景編譯

啟動、等待與失敗處置見 [Simulators〈Background compilation〉](../../README.md#background-compilation)。若 FTF 是該 Python 程序第一個啟動編譯的環境，且 `families` 允許 `dop853`，也會嘗試替 `retained_levels` 編譯 DOP853 和 DP5(4) 的 OpenCL 程式。沒有可用裝置或維度不受支援時略過這項。其他維度需要時再編譯。

<a id="round-pacing"></a>

### 每輪補等

`ftf` 的 `time_scale` 可覆寫 `numerics.time_scale`，它預設為 1。補等預算、設為 0 的效果與中斷時的回傳見 [Program〈Round pacing〉](../../../program/v2/simulation/README.md#round-pacing)。用來推進漂移的時鐘見[每輪 DC 與每次取數的損耗](#acquisition-clock-and-loss-drift)。

<a id="acquisition-clock-and-loss-drift"></a>

## 每輪 DC 與每次取數的損耗

[`FTFSource.snapshot`](runtime.py) 在每輪讀取 DC bias 電源的當下值，驗證固定單位與限值，不重新套 startup 初值。Source 綁定的是建構時的 driver 身分，裝置在 session registry 改名或斷開後不因此換成另一台。每輪快照何時擷取、哪些真值可以讀，見 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)。Shot 初態及 DC 基底見 [FTF 固定座標模型](../physics/README.md)。

[`FTFAcquisitionOptions`](acquisition.py) 經 `ftf` 或 `FTFSource` 的 `acquisition=` 傳入。`clock=None` 由環境建立一個時鐘；不要在獨立環境間共用注入的時鐘。補等為零時，[完成輪次結算的時間餘額](../../../program/v2/simulation/README.md#completed-round-credit)會計入損耗更新的時間。固定 seed 並不固定兩次取數間的牆鐘間隔。

[`FTFCoherenceDrift`](drift.py) 第一次採用 chip 初值，後續在 begin 按模擬經過時間更新各迴路的獨立 log-OU streams。FTF 將該次固定損耗寫入有效設定，重建物理資料並清除舊 preparation；所有點和輪使用同一份損耗。直接用 `open_acquire` 而未先 begin 時，FTF 也只抽一次。可漂移哪些欄位由 [FTF config](../config/README.md#欄位與驗證入口) 定義。

啟用漂移時，每次寫 `f1`、`coupler`、`f2` 三筆私有 JSONL，coupler 的 `q_ind`、`xqp` 為 `null`。欄位見 [`FTFCoherenceDrift.sample`](drift.py) 和共用的 [`write_truth`](../../single_fluxonium/environment/drift.py)。`truth_log=None` 寫入 `~/.local/state/zcu-tools/simulation/ftf/<session>/truth.jsonl`；相對的自訂路徑以當前工作目錄解析。新環境開新 session。關閉漂移不寫檔；啟用時 I/O 失敗在建 request 前傳回。真值記錄的使用限制見 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)，它和 [routing telemetry](#routing-telemetry) 是不同的開關。

<a id="control-conversion"></a>

## 從編譯控制到數值輸入

[`plan_template`](template.py) 以[從 Program 分離出的控制時間線 template](../../../program/v2/simulation/README.md#numeric-contract-and-extension-points)、該輪快照、原 request 的 `time_base` 及 `soccfg` 交付 `FTFTemplatePlan`。它可以借用 `FTFSource.model_facts` 提供的 `FTFModelFacts`，但完整設定、快照和數值 revision 必須符合。Source 只留最近一份 facts。這份 facts 持有 DC 模型的物理輸入，不包含演化結果或 ADC 求解器。

[`FTFSource.photon_tables`](runtime.py) 替一份 facts 借用 R1、R2 的光子躍遷表。第一次有讀出需要查表時，FTF 才組出兩腔的[光子模型](../physics/README.md#光子躍遷表)，同一份 facts 之後沿用。表由[環境的準備快取](../../README.md#preparation-cache)保存。損耗固定時另讀寫磁碟，啟用漂移時不讀寫，理由見 [ADR-0078 的 MIST 例外](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。

FTF 使用呼叫端同一份板卡設定建立 SoC，並依 ADC 的多相濾波器組（PFB）選 mux carriers。若要更換板卡能力，建立新環境。板卡要覆蓋模型綁定的 DAC 和 ADC；`SimulationSoc` 診斷超出板卡的通道，未綁定的 generator 或 receiver 不進數值執行。Drive 和 fast-flux generator 只宣告 DAC，只有 pulse 與 mux 讀出路徑綁 ADC。查 [SimulationSoc 的通道路由契約](../../../program/v2/simulation/soc.py)及[板卡通道與模型設定對照](../../../../../zcu_lab/simulation_envs/FTF/field-guide.md#generatoradc-與-entry-接線對照)。

一般 drive、讀出及 ADC grid 用 [共用 planner 的 tick 與 phase 換算](../../README.md#shared-readout-planning)，不對齊快磁通的 2 ns 格點。`drive_sources` 把複數校準 `c` 和編譯後的 envelope `z` 接成 `Re(c*z) = Re(c) Re(z) − Im(c) Im(z)`。所選算符是 [FTF 固定 DC 的完整電荷或磁通導數](../physics/README.md#控制算符與損耗)；`operator: flux` 不會啟動快磁通的濾波或 Hamiltonian 展開。單位與時基見 [ADR-0071](../../../../../docs/adr/0071-coherence-units.md#共用單位契約)及 [ADR-0084〈時間契約〉](../../../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)。

<a id="flux-pulses"></a>

### 快磁通脈衝

`plan_template` 將 `flux_lines` 綁定 generator 上的事件轉成 `FluxTrack`。各線的有號 gain 校準、延遲與濾波進 [FTF 的磁通波形與 level 算法](../physics/README.md#flux-pulse-evolution-and-limits)。快磁通的脈衝端點各自取最近的 2 ns，平手取偶數。規劃器同時交付延遲後的脈衝端點、envelope knots、實際波形的平台邊緣及投影起點。平台邊緣以插值波形為準，避免把實際變動併進整段常值 hold。

理想恆幅 baseband、零 `tau_ns` 且無 distortion 的線路可以省略連續波形；有濾波、幅度隨時間變化或非零 carrier 時提供連續波形。以 [Evolution 的選路圖與各 family 條件](../../../simulate/evolution/README.md#decision-graph) 判讀快照與序列怎麼演化，FTF 不另設 sudden／adiabatic 開關。不論尾段是否回到 DC，末端 ADC 仍用快照 DC 的模型。

<a id="reset-interpretation"></a>

#### 判讀 park reset

比較 park hold 時先關閉損耗漂移。從 [`JointModel.eigensystem`](../physics/model.py) 的 park 能量算 Gibbs 權重；兩態、恆定 park 時，用該點的雙向 `rates_per_ns` 算 `T1 = 1 / (rates[0,1] + rates[1,0])`，包含 Purcell。大能隙不代表較短 T1。濾波尾段可改變布居，不能計作一整段固定 park 時間。要檢查恆定 hold，先讓磁通穩定在 park；要用 DC 讀出，比較前也要讓磁通回到 DC。

[合成 reset 測試](../../../../../tests/simulators/ftf/environment/test_flux_reset.py) 透過 `plan_template` 檢查常值 hold 及 step 與 ramp 的差別，不認證 ramp 的物理絕熱性或裝置 reset fidelity。

<a id="readout-and-sampling"></a>

## 讀出與取樣

同次 acquire 的 templates 只能使用 pulse 或 mux，不能混用兩個讀出 generator；`plan_template` 也拒絕同一 template 混用。混用的 `ValueError` 指出兩個 generator。Pulse 路徑每點只允許一個 terminal pulse；整份 template 都沒有 active readout pulse 時，以各點第一個 receiver trigger 作演化終點。只有部分點缺 terminal pulse 會拒絕。Mux 允許 1 至 8 個共起點的相干 tones，共用兩個物理 resonator，不把 tone 配給特定 resonator。

FTF 在第一個 terminal carrier 的旋轉座標建讀出模型，carrier 在 PFB 篩選之前選定。ADC 解調仍用絕對時間；頻率取自 [Program〈ADC 路由與頻率〉](../../../program/v2/simulation/README.md#adc-路由與頻率)。`phase_reference_ticks` 如何帶入共用相位，以及如何換成 pulse-local phase，見 [`readout_plan` 的相位轉換](../../readout_plan.py)。每個 mux ADC 按 event 用 [Program 的 `pfb_channel`](../../../program/v2/mocksoc.py) 選入同頻帶 tones；同一 event 的 grids 跨 PFB channel 會拒絕。離開頻帶的單一 carrier 也不例外。共同平移 pulse 和 grid 不改單一 in-channel carrier 的條件 IQ 中心；同頻帶其他 carrier 的有限窗 leakage 仍可隨起點變化。選頻是理想頻帶選擇，不含 FIR 響應、濾波器 transient 或防混疊響應。合法 receiver-only 事件或 mux 同頻帶沒有 carrier 時，仍保留 read column，輸出只有 receiver offset 和 noise。配窗、早窗與 block pulse 聯集見 [ADR-0094〈ADC plan〉](../../../../../docs/adr/0094-simulation-readout.md#adc-plan)和[共用 planner 的布局限制](../../README.md#shared-readout-planning)。

`FTFReadoutPlan` 按 Program 宣告順序交付每個 ADC 的 batch，不按通道排序，也不新增 tone 軸。即使沒有 ADC 觀測 terminal，FTF 仍演化到其起點。沒有觀測的 event 怎麼保留在同一條 event 軸上，見 [ADC 讀出模型](../../../simulate/adc/README.md#readout-model)。跨 template 若投影次數或任一 ADC 的逐 event grid 數不同，FTF 在演化前報兩份 template 和布局，不只比對總讀數。

規劃器把恆定讀出 envelope 併入複數振幅，非恆定的取樣點交給 ADC `PiecewiseLinearEnvelope`。同起點 flat mux 可用逐 carrier 的解，不一律走 DOP853；積分及 decimated 的快路徑、分段線性輸入與一般場求解的條件見 [ADC 讀出模型](../../../simulate/adc/README.md#readout-model)。接收器的白雜訊 PSD 以 ADC²·ns 表示；以 sample period `dt_ns` 除 PSD 得各 I/Q 分量的變異數，I 與 Q 獨立，receiver gain 不縮放 noise。

<a id="compact-statistics"></a>

Integrated 交付 `RoundStatistics` 和 `RawShots`。要從 compact bins 取得各 read 的無雜訊總和，或要保留逐發 herald／terminal 配對，先查 [ADC chain 統計的兩種粒度](../../../simulate/adc/README.md#integrated-chain-statistics)。簽名、保留輸入與延後 materialization 見 [ADR-0094〈Integrated raw〉](../../../../../docs/adr/0094-simulation-readout.md#integrated-raw)及 [Program 的統計交付](../../../program/v2/simulation/README.md#compact-timelines-and-statistics)。

<a id="known-approximations"></a>

### 讀出近似的適用範圍

FTF 用 PFB 篩選前的物理 tones 呼叫 [ADC 殘場診斷](../../../simulate/adc/README.md#residual-field-between-reads)。讀出真空起算與殘場警告的取捨見 [ADR-0094〈Projective chain〉](../../../../../docs/adr/0094-simulation-readout.md#projective-chain)；跨投影視窗選用一個 owner state 的規則見 [〈ADC plan〉](../../../../../docs/adr/0094-simulation-readout.md#adc-plan)。兩種近似的固定條件 I/Q 對照見[裝置時間配對的量測範圍](../../../../../docs/discussions/2026-11-21-ftf-readout-device-time-pairing.md#留下的問題)；那些數字不是硬體誤差，也不量後窗讀到前窗 pulse 聯集的效應。

微波 DAC 依 [Program 的 normalized gain](../../../program/v2/simulation/README.md#output-amplitude-scale) 線性作用。模型不含 DAC sinc 衰減、Nyquist images、跨 Nyquist zones 的增益變化或輸出壓縮。因此不會看見 image 落在相鄰躍遷帶來的激發，也不能用它驗證這些效應造成的 Rabi、CZ 增益校準偏移。損耗漂移不提供取數內的 TLS switching、頻率跳變、額外損耗或 TLS 引發的 I/Q 跳變；普通 bath 的假設見 [FTF 損耗模型](../physics/README.md#控制算符與損耗)。對機制的支援聲明查 [ADR-0086 的機制標籤](../../../../../docs/adr/0086-simulator-charter.md#機制標籤)，不從一次模擬能跑推定。

<a id="cavity-drives"></a>

## 腔驅動與投影續算

有觸發的非終端讀出開始於投影。沒有觸發的前段腔脈衝驅動腔並引發 MIST，不做投影。投影時間與分類由 [ADR-0094〈Projective chain〉](../../../../../docs/adr/0094-simulation-readout.md#projective-chain)及[共用 planner](../../README.md#shared-readout-planning) 定義。`FTFTemplatePlan.projective_reads` 只規劃時間、pulses 和觸發，不算 density。

<a id="projective-chain-construction"></a>

[`evolve_projection_chain`](cavity.py) 將首次讀出起點的 DC 布居交給 ADC。兩次讀出之間，FTF 取[第一個控制時刻](../../../simulate/evolution/README.md#public-entry-points)與第一個非零未觸發腔音起點中較早的一個作交界。兩者都沒有時，交界就是下一讀起點。在交界前，FTF 用 ADC 的跳躍率閉式解與觸發讀出的 MIST 推進布居，不送選路。若磁通在讀出起點尚未回 DC，續算從該起點開始，自由時間為零。

交界早於下一讀時，FTF 用交界布居套 `projection_weight_floor`。保留的 DC 能態各從 rank-1 density 續算到下一讀。略過的列使用單位矩陣，設零門檻則保留全部態。不需續算的間隔不套門檻。每個點獨立選態，同一投影層每次從各點取一個待算 span，不要求起訖相同。同維度的列交給同一次 `routing.evolve`。下一段沿用各自的 density 與末場。只在這次 evolve 內共用 gate。FTF 將自由時間與交界後的轉移列交給 [ADC 投影鏈](../../../simulate/adc/README.md#projection-chain-sampling)，由 ADC 計算整段的表並在逐發路徑接續跳躍。FTF 不用 IQ 分類來定態。終端單讀若遇非法布居，記 `FTFNumericUse.rejected_rows` 並拋 `PopulationValidationError`。

固定初態和未剪枝的轉移列時，各層 `ftf.projection_identity_weight` 的和是剪枝所致路徑總變差的上界。不需續算的間隔貢獻為零；此界不含求解或 I/Q 模型誤差。見[投影 floor 的總變差界](../../../../../docs/discussions/2026-11-17-projection-markov-chain-readout.md)及 [FTF 同模型 floor 對照](../../../../../docs/discussions/2026-11-22-ftf-projection-weight-floor.md#markov-接替後驗的是什麼)。

每次投影將腔場重設為真空。到交界前，FTF 對每個 DC 態推進自己的腔場。這假設自由時間內腔場一直看見該態，不依逐發跳躍重算。交界後，FTF 按 Evolution 的 spans 交接 density 與[選出的末場](../physics/README.md#cavity-drive-composition)，每個 span 只通過一次。段平均 Stark 位移與退相干交給 `SegmentShift`，演化空間不加腔 Fock 態。無投影、無前段腔驅動的 template 走整批演化。

一次 composition 配一個 512 MiB 的 `CavityAverageCache`，供平坦脈衝的 moments 與所有態的末場共用。不另為投影 nodes 設 memo；退離 composition 就清除。鍵、准入和 shaped span 的求解由 [ADC cavity span](../../../simulate/adc/README.md#cavity-span) 定義。512 MiB 及兩路共用由 designer 代裁，使用者未覆核，見[以命中率與 RSS 取捨容量的對照](../../../../../docs/discussions/2026-11-21-projective-span-reuse.md#結果)。其中的歷史前綴數字不能當現行 Markov nodes 的容量量測。

FTF 依[續算維度](#dimension-selection)分組，以 row ID 對回能態，不依 Evolution 回傳順序。`NoValidKernel` 訊息附原點、絕對 span、事件和拒絕的能態；其他演化錯誤保留型別並加上下文。停止或失敗都不發佈部分 preparation。逐列對照見 [FTF capture](#debug-capture)。

### 讀出的 MIST

FTF 用 [`cavity_photons`](../../../simulate/adc/README.md#cavity-span) 取得各 DC 態的兩腔光子數，再查[光子躍遷表](../physics/README.md#光子躍遷表)。單次讀出也算，並按 [ADR-0094〈Projective chain〉](../../../../../docs/adr/0094-simulation-readout.md#projective-chain) 的共同窗分配轉移。成形讀出的 MIST 只用合成脈衝驗過。光子上限和適用 DC 點見[光子躍遷表的適用界線](../physics/README.md#光子躍遷表的適用界線)。

觸發讀出和未觸發的腔音共用按場振幅變化細分的中點積分，取點保留脈衝邊界和觸發讀出窗中點。從真空起算的觸發讀出若全部是同時開關的平頂音，且任兩音間距至少為最寬腔線寬的 100 倍，才考慮拆音。在每個取樣格點、DC 態與腔中，除最強音外的場振幅合計須不超過 0.5；符合時各音的腔場獨立求解，再合計光子數。其餘多音情況保留拍頻網格；帶殘場的段不拆音。一個區間的場在兩端都高於查表上限，且超出的幅度大於或等於場變化時，不因該場再細分；跨過上限的場照常細分。兩腔的額外積分率先相加，再轉成 MIST 的轉移矩陣。觸發讀出窗前半的轉移進入當次起始布居；窗後的轉移和剩餘自由等待合併到續接列。交界之後，Evolution span 內的探測音和讀出殘場一起計入 MIST，即使該段沒有新的腔音。FTF 在段末轉移布居，相干項乘對應兩態留存機率乘積的平方根。

一次 preparation 內，相同頻率、振幅大小、脈衝長度和相對積分邊界的真空起算平頂單音共用 MIST 轉移矩陣。平移時間和旋轉共同相位不改光子數。這份最多 256 筆的快取在 preparation 退出時退役，不包含 ADC 抽樣或噪聲。同一計畫中，脈衝長度與相對讀出窗中點相同的終端平頂單音可分批求解。每點使用自己的取點網格，並獨立判定是否需要查表；結果不受同批其他點或掃描順序影響。批次可保留最多 256 筆轉移矩陣，下個讀出計畫或 preparation 退出時丟棄。

完整 Run 的 MIST 成本包含建表、光子數積分和查表，不能用單次查表或抽樣時間代替。比較方式見 [ADR-0086〈成本關與數值精度〉](../../../../../docs/adr/0086-simulator-charter.md#成本關與數值精度)。

歷史實測分別見[弱光預篩與格距誤差](../mist-evidence.md#弱光預篩與格距)、[拆音的布居差](../mist-evidence.md#拆音近似)與[完整 Run 成本](../mist-evidence.md#完整-run-成本)。

### Stark 反序警告

Stark 位移若反轉相鄰能態，FTF 繼續原色散計算並保留態的順序。FTF 只檢查交給 Evolution 演化的段，因此讀出間有非零探測音時，從探測音起點起也檢查。交界前的自由等待不檢查。只看實際有布居的能態：倒序的兩態中，至少一個在該段起點或終點佔 1% 以上才算。能態和布居都取該段磁通下的能量本徵態，磁通脈衝期間不同於 DC 能態；投影續算時按各 node 的權重加總；段中途短暫超過、兩端都低於 1% 的情況不警告。取數結束時，每個這樣的能態對發一個 `UserWarning`，帶兩態的最大布居、第一個點和段及受影響的總點、段數；跨 rounds 或 nodes 重遇同一段只計一次。警告的 gain 倍率上限保持所有腔驅動 gain 比例和已觀察的腔場歷程不變。Stark 反序警告只標示色散計算的適用界線，不啟用、停用或判定 MIST。警告而不拒絕、只涵蓋交給演化的段，裁定見 [ADR-0094 的 Stark 警告依據](../../../../../docs/adr/0094-simulation-readout.md#adc-plan)。

<a id="physical-applicability"></a>

### 色散光子數警告

[`FTFPhotonMonitor`](photon_limits.py) 用 R1 和 R2 的耦合矩陣分別檢查腔驅動、herald 和終端讀出。它用 PFB 篩選前的物理 tones，並取脈衝起點的布居，不用測得的 IQ 決定是否警告。每個腔的耦合矩陣是三個完整電荷算符按該腔的校準係數加權。公式、`c_k` 校準值、1% 布居門檻與 gain 建議的定義見 [Simulators〈Dispersive readout photon limit〉](../../README.md#dispersive-readout-photon-limit)。這個警告用單 tone 穩態近似，不合計多 tone 或殘場，也不修正結果；弱色散模型不認證硬體讀出 fidelity。

<a id="dimension-selection"></a>

## 維度選擇與重用

`retained_levels` 是 joint basis 上限。少於 8 條 timeline、上限不超過 12，或任一 template 有投影或前段腔驅動，整批不跑 pilot，批次維度用上限。不依實驗名字選維度。

投影後，FTF 在交界按起始態另選續算維度。[選維估計](_projected_levels.py)用整段控制估計捨去高能階造成的相位差、直接激發與損耗。從 12、16、20 中挑能容納起始態、低於上限且估計誤差不超過 `max(1e-3, projection_weight_floor / 交界布居)` 的最小維度。這是估計，不是誤差上界。找不到候選、磁通偏離 DC、脈衝跨過交界、驅動有非零正交校準、包絡有虛部，或要疊加的同頻音相位參考不同時，用上限。每段有 Stark 反序，或截點兩側的能隙改變達該段驅動失諧量的一半時，從該段起改用上限。每段回傳的 density 先補零到上限，再套用 MIST。若布居進入原先捨去的能階，後續 span 改用上限。

[`pilot_dimension`](dimension.py) 從第一輪找 drive 面積經算符矩陣元素加權後最大的點；平手取對最強基態躍遷的 detuning 較大者，再取 C-order 首點，即最後一軸變化最快時最早的點。上限解給出最小候選 `k ≥ 12`，其捨去的任一 density entry 不超過 `5e-4`。

令上限維度為 `M`，上限 pilot 秒數為 `c`，剩餘 `T−1` 條 timeline 由 `W` 個 workers 做 `R = ceil((T−1)/W)` 波。若 `R × (1−k/M) × c` 未嚴格大於驗算成本 `(k/M) × c`，保留上限。若值得驗算，只在補零後的最大逐元素差不超過 `1e-3` 時採用 `k`。這只驗 pilot，不認證其他掃描點。縮減模型用 [`prefix_model_source`](../physics/model.py) 將原初態投影至能量前綴後正規化。驗算結果不進輸出；首輪保留 pilot 的上限解，其他點用所選維度。後續輪若 DC 改變，全部點用已選的維度和新的 DC 重解，不重跑 pilot；DC 不變則[沿用首輪](#preparation-reuse)。ADC 一律看上限基底，小矩陣先補零。

<a id="preparation-reuse"></a>

### Preparation 的壽命

`open_acquire` 建固定 request 的 session。快照不變時，後續輪沿用首輪的 noiseless preparation，包括 pilot 的上限解，不為了統一維度而重解。這由使用者 2026-12-24 裁定。每輪仍抽新樣本。Session 換批或結束就退役當批 [ADC raw plan memo](../../../simulate/adc/README.md#integrated-raw-shots)，即使關了 telemetry 和 capture 也一樣。延後 raw 可用保留輸入重算，不回填退役的 memo。

FTF 的[共用準備快取](../../README.md#preparation-cache)可跨 acquire 保留首輪 split 或 full batch。另有 256 筆的維度 LRU；沒有找到完整準備時，若維度仍命中，就重跑 full batch、略過 pilot。這時 pilot 點和其他點一起用所選維度解，數值可能和首輪略有不同，屬於 [ADR-0094〈固定訊號契約與重現〉](../../../../../docs/adr/0094-simulation-readout.md#固定訊號契約與重現)接受的小誤差。快照、物理／數值 revision 或 Engine 更換，準備失敗、準備途中取消或關閉時，清空兩份快取。已開 session 的後續輪換 DC 仍保留該 session 維度；新 acquire 則按當前內容決定。

[`FTFSource.envelope_encoder`](runtime.py) 只為不可變脈衝 envelope 保留內容指紋，不取代對借用陣列的重讀。位元組計量、SHA256 鍵與停用 residency 的行為見 [`EnvelopeEncoder`](preparation.py)。用於[旋轉波近似（RWA）探針](../../../simulate/evolution/README.md#workplan-and-cache-ownership)的 memo 在該次 preparation 結束、失敗或取消時退役，不成為跨 acquire 的快取。直接呼叫 source 需自行序列化，透過 binding 呼叫由 binding 負責。

<a id="cooperative-stop"></a>

## Stop 與診斷

FTF 在建各投影轉移層及推進一個 span 的各 node 前查 Stop。收到取消不回傳部分 preparation。[ADR-0097〈FTF Stop 用合作式檢查點，設計上 5 秒內〉](../../../../../docs/adr/0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)區分設計目標和延遲保證，並指向 Program 已完成輪次及 ADC required raw 的交付規則。Cold raw 從第一個 event check 到第一個 point-group check 的區段仍可能超過目標；單點對照不能外推到多點或更多 nodes。

<a id="debug-capture"></a>

### Debug capture

由 `numerics.debug_capture` 開啟，不需要同時開 telemetry。[Simulators〈Debug capture〉](../../README.md#debug-capture) 定義 manifest 的格式、有效設定與失敗時的記錄。FTF 在 `metadata.ftf.projective_spans` 用 Engine `capture_id` 查一次合批的 `round_index`、總列數 `size` 和設定的 `floor`。`nodes` 用十進位字串的 Engine row ID 查 C-order `point`、絕對 `span_ns`、來源 `event_index`、DC 能態 `state` 和交界權重 `weight`。首次投影前，event 與態都是 `null`，權重為 1。

求解成功時，`planning_cpu_s` 對應 [Routing telemetry](../../../simulate/evolution/README.md#routing-telemetry) 的 `frontend_cpu_s`。`families` 按算法列同名的 `prepare_cpu_s` 和 `apply_cpu_s`。診斷時即使未開 JSONL 也收集這些數字。用 [Engine capture](../../../simulate/evolution/README.md#engine-capture) 的 `routes`、`gate_plays` 和 `gate_build_cpu_s` 查實際選路、gate 用量和建 gate 時間。自由時間沒有 Engine capture。Row ID 可能在不同 span 或輪次重現，先查 capture ID；重用 preparation 不新增 evolve 的記錄。

<a id="routing-telemetry"></a>

### Routing telemetry

`numerics.telemetry.enabled` 預設開啟；`directory` 未設定時寫 project root 的 `.sim_telemetry/`，指定的相對路徑在建環境時解析。[Simulators〈Acquire telemetry〉](../../README.md#acquire-telemetry) 定義 JSONL 欄位、保留上限、失敗行與延後 raw 的附加列。FTF 的 numeric template 沒有 experiment 名稱，摘要不從控制事件或 caller 推測。彙整數次 acquire 的耗時、family 使用與估計誤差，見 [routing telemetry 分析工具](../../../../../tools/simulation-run.md#routing-telemetry-analysis)。FTF 的 `model_wall_s` 含完整模型、縮小維度的模型，以及挑 pilot 點時先建的 DC `SecularModel`；`evolve_wall_s` 含 pilot、腔場分段與投影續算的 Evolution 呼叫；`readout_wall_s` 含腔場傳播、布居轉換、ADC preparation 與取樣。不重算的重用不增加演化 wall；匯總仍記新抽樣和重用的邏輯列，不把邏輯列當新 kernel 計算。

`extras` 記整批的維度決定，不逐輪改寫。投影後各批續算的實際維度要查 [Engine capture](#debug-capture)。`ftf.selected_dimension` 可在選擇未完成時為 `null`。`ftf.dimension_reused` 表示沿用之前同內容選出的維度，不代表這次沒有演化。`ftf.pilot_point` 是整個 C-order acquire 的索引；`ftf.pilot_drop` 看被捨去的最大 entry；`ftf.pilot_error` 看補零的驗算和上限解。未驗算時 error 是 `null`，價格不足和誤差過大可用 `ftf.pilot_verify_price_skipped` 區分。價格欄位對應[維度選擇](#dimension-selection)的候選、實測上限耗時、工作波數、估計驗算成本與可省時間；`ftf.pilot_wall_s` 含在 pilot 上花的時間，與 `model_wall_s`、`evolve_wall_s` 有交集，不另加到總 wall。其餘欄位鍵見 [runtime 的維度 telemetry](runtime.py)。

用 C-order 點與邏輯事件轉移索引最新成功 preparation 的陣列，最後一項對應通往 terminal 的轉移。`ftf.projection_continued_states` 計實際續算的來源態。`ftf.projection_identity_weight` 加總控制開始時以 identity 代替的來源權重。無控制的間隔兩者都是零。兩者不計首次投影前的演化或半古典腔場 branches。終端單讀或沒有成功求解時兩陣列為空；重用沿用原診斷值。

<a id="projective-migration-evidence"></a>

### 驗證範圍

[FTF 投影鏈遷移對照](../../../../../docs/discussions/2026-11-22-ftf-projective-markov.md#量到什麼還缺什麼)區分縮樣的密度／讀出布居對照、獨立解覆蓋及尚未驗證的跨版本逐發分類與歸約前 compact 統計。Floor 0 是無 floor 近似的對照，不是獨立解。開發時用 [FTF 測試接縫](../../../../../tests/simulation.md#ftf-numeric-and-acquisition-tests)定對照層級；精度和完整 Run 的驗收另見 [ADR-0096](../../../../../docs/adr/0096-simulation-validation.md)。
