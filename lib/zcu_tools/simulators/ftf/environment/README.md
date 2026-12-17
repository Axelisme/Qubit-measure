**讀者：** framework-dev、agent。組裝 FTF 環境，沿取數流程找控制、讀出、重用及診斷的接點。

# FTF 模擬環境

[`zcu_tools.simulators.ftf.environment.ftf`](runtime.py) 接受 `FTFSettings` 或模型 YAML 路徑，以及呼叫端提供的 `soccfg`。工廠建立一份 `SimulationEnvironment`。它按 `dc_bias.sources` 的名稱建立固定 V/A 的 `FakeDevice`，以同名作為重接位址，並在建構時套用初值。回傳前若建構失敗，工廠關閉已建立的 devices；若清理也失敗，兩個錯誤都保留。回傳後的資源交付及關閉見 [Simulators〈Environment ownership〉](../../README.md#environment-ownership)。

用 [FTF 啟動方式](../../../../../zcu_lab/simulation_envs/FTF/README.md) 建工作副本、從 GUI 或 Notebook 接線。用 [FTF YAML 欄位指南](../../../../../zcu_lab/simulation_envs/FTF/field-guide.md) 填設定，用 [FTF config](../config/README.md) 查驗證錯誤。框架如何隔離裝置模型見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../../../../../docs/adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)；獨立板卡和環境工廠的邊界見 [ADR-0097〈Python 是環境入口，preset 的 YAML 是參數〉](../../../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。

<a id="workers-and-engine-budget"></a>

## 執行資源與選路入口

`ftf` 的 `workers` 是環境內 Evolution 的平行寬度，直接呼叫預設為 1。GUI、Notebook 怎麼留 CPU 給主機，見 [lab 的 workers 設定](../../../../../zcu_lab/simulation_envs/README.md#workers-與-startup-preparation)；平行和 BLAS 限制見 [Evolution 的執行契約](../../../simulate/evolution/README.md#accuracy-failures-and-lifecycle)。

`families` 限制 FTF 交給 Evolution 的所有 spans，含投影續算；未知名稱在建構時拒絕。`history` 可借用同一個 `RoutingHistory` 跨模型重建，FTF 關閉時不清除借來的 history。取數結束後才清它；清除不重設抽樣或時鐘。FTF 不提供每段指定算法的工廠參數。候選、guard 及沒有可用算法時如何處理，見 [ADR-0078 的 Evolution 邊界](../../../../../docs/adr/0078-evolution-module-boundary.md)和 [Evolution〈Decision graph〉](../../../simulate/evolution/README.md#decision-graph)。哪些機制值得加入、哪些條件只保證能算，見 [ADR-0086](../../../../../docs/adr/0086-simulator-charter.md#支援格與模擬器邊界)。

<a id="startup-preparation"></a>

### FTF 的背景編譯

啟動、等待與失敗處置見 [Simulators〈Background compilation〉](../../README.md#background-compilation)。若 FTF 是該 Python 程序第一個啟動編譯的環境，且 `families` 允許 `dop853`，也會嘗試替 `retained_levels` 編譯 DOP853 和 DP5(4) 的 OpenCL 程式。沒有可用裝置或維度不受支援時略過這項。其他維度需要時再編譯。

<a id="round-pacing"></a>

### 每輪補等

`ftf` 的 `time_scale` 可覆寫 `numerics.time_scale`，它預設為 1。補等預算、設為 0 的效果與中斷時的回傳見 [Program〈Round pacing〉](../../../program/v2/simulation/README.md#round-pacing)。用來推進漂移的時鐘見[每輪 DC 與每次取數的損耗](#acquisition-clock-and-loss-drift)。

<a id="acquisition-clock-and-loss-drift"></a>

## 每輪 DC 與每次取數的損耗

[`FTFSource.snapshot`](runtime.py) 在每輪讀取 DC bias 電源的當下值，驗證固定單位與限值，不重新套 startup 初值。Source 綁定的是建構時的 driver 身分，裝置在 session registry 改名或斷開後不因此換成另一台。每輪快照何時擷取、哪些真值可以讀，見 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)。Shot 初態及 DC 基底見 [FTF 固定座標模型](../physics/README.md)。

[`FTFAcquisitionOptions`](acquisition.py) 經 `ftf` 或 `FTFSource` 的 `acquisition=` 傳入。`clock=None` 由環境建立一個時鐘；不要在獨立環境間共用注入的時鐘。補等為零時，[完成輪次仍補入的物理時間](../../../program/v2/simulation/README.md#completed-round-credit)會計入損耗更新的時間。固定 seed 並不固定兩次取數間的牆鐘間隔。

[`FTFCoherenceDrift`](drift.py) 第一次採用 chip 初值，後續在 begin 按模擬經過時間更新各迴路的獨立 log-OU streams。FTF 將該次固定損耗寫入有效設定，重建物理資料並清除舊 preparation；所有點和輪使用同一份損耗。直接用 `open_acquire` 而未先 begin 時，FTF 也只抽一次。可漂移哪些欄位由 [FTF config](../config/README.md#欄位與驗證入口) 定義。

啟用漂移時，每次寫 `f1`、`coupler`、`f2` 三筆私有 JSONL，coupler 的 `q_ind`、`xqp` 為 `null`。欄位見 [`FTFCoherenceDrift.sample`](drift.py) 和共用的 [`write_truth`](../../single_fluxonium/environment/drift.py)。`truth_log=None` 寫入 `~/.local/state/zcu-tools/simulation/ftf/<session>/truth.jsonl`；相對的自訂路徑以當前工作目錄解析。新環境開新 session。關閉漂移不寫檔；啟用時 I/O 失敗在建 request 前傳回。真值記錄的使用限制見 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)，它和 [routing telemetry](#routing-telemetry) 是不同的開關。

<a id="control-conversion"></a>

## 從編譯控制到數值輸入

[`plan_template`](template.py) 以[從 Program 分離出的控制時間線 template](../../../program/v2/simulation/README.md#numeric-contract-and-extension-points)、該輪快照、原 request 的 `time_base` 及 `soccfg` 交付 `FTFTemplatePlan`。它可以借用 `FTFSource.model_facts` 提供的 `FTFModelFacts`，但完整設定、快照和數值 revision 必須符合。Source 只留最近一份 facts；它持有 DC 模型的物理輸入，不持有演化結果或 ADC 求解器。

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

有觸發的非終端讀出開始於投影，沒有觸發的前段腔脈衝只驅動腔。投影時間與分類由 [ADR-0094〈Projective chain〉](../../../../../docs/adr/0094-simulation-readout.md#projective-chain)及[共用 planner](../../README.md#shared-readout-planning) 定義。`FTFTemplatePlan.projective_reads` 只規劃時間、pulses 和觸發，不算 density。

<a id="projective-chain-construction"></a>

[`evolve_projection_chain`](cavity.py) 對每點取首次投影時的正規化 density diagonal。之後需要續算的 DC 能態從 rank-1 density 和真空腔場開始，以下一事件起點的正規化布居為一列轉移。FTF 不用 IQ 分類去定義這些態，ADC 的讀出跳變也不回饋轉移列。容差、負值處理與採樣見 [ADC 的布居與投影契約](../../../simulate/adc/README.md#projection-readout-and-sampling)；終端單讀在取樣前遇到非法布居會記 `FTFNumericUse.rejected_rows` 並傳回 `PopulationValidationError`。

`projection_weight_floor` 按 [ADR-0094 的逐點 identity 規則](../../../../../docs/adr/0094-simulation-readout.md#projective-chain) 判定。設為 0 時，FTF 連零權重列也不因 floor 略過。固定初態與未剪轉移列時，各層 `ftf.projection_identity_weight` 的和是路徑 total variation 的上界，不含 solver 或硬體 I/Q 誤差。見[投影 floor 的 TV 界](../../../../../docs/discussions/2026-11-17-projection-markov-chain-readout.md)及 [FTF 同模型 floor 對照](../../../../../docs/discussions/2026-11-22-ftf-projection-weight-floor.md#markov-接替後驗的是什麼)。

FTF 向 Evolution 查最終 spans，再逐段交接 density 和腔場。第一段與每次投影從真空開始；其他段承接前一段 [CavityDrive 選出的末場](../physics/README.md#cavity-drive-composition)。FTF 以絕對時間把場和 ringdown 交給下一段，並把段平均的 Stark 位移與受驅動退相干打包成 `SegmentShift`，不把瞬時場或腔 Fock 態加到演化空間。無投影又無前段腔驅動的 template 走整批演化，不走這個逐段接續。

一次 composition 配一個 512 MiB 的 `CavityAverageCache`，供平坦脈衝的 moments 與所有態的末場共用。不另為投影 nodes 設 memo；退離 composition 就清除。鍵、准入和 shaped span 的求解由 [ADC cavity span](../../../simulate/adc/README.md#cavity-span) 定義。512 MiB 及兩路共用由 designer 代裁，使用者未覆核，見[以命中率與 RSS 取捨容量的對照](../../../../../docs/discussions/2026-11-21-projective-span-reuse.md#結果)。其中的歷史前綴數字不能當現行 Markov nodes 的容量量測。

同點、同層、同 span 的多個 DC nodes 交一批演化，以 row ID 對回能態，不依 Evolution 回傳順序。`NoValidKernel` 訊息附原點、絕對 span、事件和拒絕的能態；其他演化錯誤保留型別並加上下文。停止或失敗都不發佈部分 preparation。逐列對照見 [FTF capture](#debug-capture)。

Stark 位移若反轉相鄰能態，FTF 繼續原色散計算並保留態的順序。取數結束時，每個倒序的能態對發一個 `UserWarning`，帶第一個點和段及受影響的總點、段數；跨 rounds 或 nodes 重遇同一段只計一次。警告的 gain 倍率上限保持所有腔驅動 gain 比例和已觀察的腔場歷程不變。警告不表示模型包含 MIST，即量測引發的態轉移；裁定見 [ADR-0094 的 Stark 警告依據](../../../../../docs/adr/0094-simulation-readout.md#adc-plan)。

<a id="physical-applicability"></a>

### 色散光子數警告

[`FTFPhotonMonitor`](photon_limits.py) 用 R1 和 R2 的耦合矩陣分別檢查腔驅動、herald 和終端讀出。它用 PFB 篩選前的物理 tones，並取脈衝起點的布居，不用測得的 IQ 決定是否警告。每個腔的耦合矩陣是三個完整電荷算符按該腔的校準係數加權。公式、`c_k` 校準值、1% 布居門檻與 gain 建議的定義見 [Simulators〈Dispersive readout photon limit〉](../../README.md#dispersive-readout-photon-limit)。這個警告用單 tone 穩態近似，不合計多 tone 或殘場，也不修正結果；弱色散模型不認證硬體讀出 fidelity。

<a id="dimension-selection"></a>

## 維度選擇與重用

`retained_levels` 是 joint basis 上限。少於 8 條 timeline、上限不超過 12，或任一 template 有投影或前段腔驅動，都直接用上限。不依實驗名字選維度。

[`pilot_dimension`](dimension.py) 從第一輪找 drive 面積經算符矩陣元素加權後最大的點；平手取對最強基態躍遷的 detuning 較大者，再取 C-order 首點，即最後一軸變化最快時最早的點。上限解給出最小候選 `k ≥ 12`，其捨去的任一 density entry 不超過 `5e-4`。

令上限維度為 `M`，上限 pilot 秒數為 `c`，剩餘 `T−1` 條 timeline 由 `W` 個 workers 做 `R = ceil((T−1)/W)` 波。若 `R × (1−k/M) × c` 未嚴格大於驗算成本 `(k/M) × c`，保留上限。若值得驗算，只在補零後的最大逐元素差不超過 `1e-3` 時採用 `k`。這只驗 pilot，不認證其他掃描點。縮減模型用 [`prefix_model_source`](../physics/model.py) 將原初態投影至能量前綴後正規化。驗算結果不進輸出；首輪保留 pilot 的上限解，其他點用所選維度。後續輪對全部點用同一維度及各輪 DC。ADC 一律看上限基底，小矩陣先補零。

<a id="preparation-reuse"></a>

### Preparation 的壽命

`open_acquire` 建固定 request 的 session。相同快照的下一輪可重用完整 noiseless preparation；首輪拆出 pilot 的 preparation 不供下一輪的 full batch 使用。每輪仍抽新樣本。Session 換批或結束就退役 [ADC raw plan](../../../simulate/adc/README.md#integrated-raw-shots)，即使關了 telemetry 和 capture 也一樣。延後 raw 可用保留輸入重算，不回填退役的 memo。

跨 acquire 的完整 preparation 可保留首輪 split 或 full batch 的無雜訊資料。另有 256 筆的維度 LRU；若 preparation 淘汰但維度仍命中，同內容重跑 full batch、略過 pilot。`FTFSource` 的 preparation cache 預設上限 4 GiB，隨用隨長；輪流跑多支程式的掃描要整輪都放得下，才能在下一輪重用。它按當前編譯 request 的 detached template 內容、layout、模式、reps 和 readout 設定取鍵，含絕對 phase origins；不留 seed、sequence 或輸出。快照、物理／數值 revision、Engine 更換、建構 preparation 失敗或 close 會清除兩份快取。已開 session 的後續輪換 DC 仍保留該 session 維度；新 acquire 則按當前內容決定。FTF 用 `routing.reuse` 核對每個保存的 span；環境自建的 Engine 為此保留最多 64 MiB 的 routing facts，紀錄被淘汰時即使 preparation 命中也要重新演化；需要重新演化時以原選維度刷新，不重新跑 pilot。重用規則由 [ADR-0078 的 preparation 邊界](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime) 管轄。使用者 2026-12-17 裁定 preparation cache 預設上限 4 GiB、routing facts 64 MiB，適用所有 FTF 模擬，長期有效。

同點的中間投影單元只有在真空起算、恆定磁通、單 span、單 flat tone、相對脈衝支撐與時長完全匹配時，才可能重用已算的 source row。宣告為啟用且有非空支撐的 microwave track 重疊時，即使 gain 為零也不重用。各單元各自套 floor，終端單元另算以保留完整 density。條件見 [`flat_cell_keys`](_cell_reuse.py)。

[`FTFSource`](runtime.py) 的 `preparation_cache` 與 `envelope_encoder` 提供 `builds`、`hits`、`resident_bytes`、可調的 `max_bytes`；各自設零可停用 residency，不改取樣。`envelope_encoder` 只為不可變脈衝 envelope 保留內容指紋，不取代對借用陣列的重讀。實際位元組計量、SHA256 鍵與停用 residency 時的行為見 [`PreparationCache`](../../preparation_cache.py)、[`EnvelopeEncoder`](preparation.py)。用於[旋轉波近似（RWA）探針](../../../simulate/evolution/README.md#workplan-and-cache-ownership)的 memo 在該次 preparation 結束、失敗或取消時退役，不成為跨 acquire 的快取。直接呼叫 source 需自行序列化，透過 binding 呼叫由 binding 負責。

<a id="cooperative-stop"></a>

## Stop 與診斷

FTF 在建各投影轉移層及推進一個 span 的各 node 前查 Stop。收到取消不回傳部分 preparation。[ADR-0097〈FTF Stop 用合作式檢查點，設計上 5 秒內〉](../../../../../docs/adr/0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)區分設計目標和延遲保證，並指向 Program 已完成輪次及 ADC required raw 的交付規則。Cold raw 從第一個 event check 到第一個 point-group check 的區段仍可能超過目標；單點對照不能外推到多點或更多 nodes。

<a id="debug-capture"></a>

### Debug capture

由 `numerics.debug_capture` 開啟，不需要同時開 telemetry。[Simulators〈Debug capture〉](../../README.md#debug-capture) 定義 manifest 的格式、有效設定與失敗時的記錄。FTF 在 `metadata.ftf.projective_spans` 用 Engine `capture_id` 對回 C-order `point`、絕對 `span_ns`、`round_index` 和來源 `event_index`。`nodes` 將十進位字串的 Engine row ID 對到 DC 能態索引。首次投影前，event 與態都是 `null`。Row ID 可能在不同 span 或輪次重現，先查 capture ID；重用 preparation 不新增 evolve 的記錄。

<a id="routing-telemetry"></a>

### Routing telemetry

`numerics.telemetry.enabled` 預設開啟；`directory` 未設定時寫 project root 的 `.sim_telemetry/`，指定的相對路徑在建環境時解析。[Simulators〈Acquire telemetry〉](../../README.md#acquire-telemetry) 定義 JSONL 欄位、保留上限、失敗行與延後 raw 的附加列。FTF 的 numeric template 沒有 experiment 名稱，摘要不從控制事件或 caller 推測。彙整數次 acquire 的耗時、family 使用與估計誤差，見 [routing telemetry 分析工具](../../../../../tools/README.md#routing-telemetry-analysis)。FTF 的 `evolve_wall_s` 含 pilot、腔場分段與投影續算的 Evolution 呼叫；`readout_wall_s` 含腔場傳播、布居轉換、ADC preparation 與取樣。不重算的重用不增加演化 wall；匯總仍記新抽樣和重用的邏輯列，不把邏輯列當新 kernel 計算。

`extras` 記整次的維度決定，不逐輪改寫。`ftf.selected_dimension` 可在選擇未完成時為 `null`。`ftf.dimension_reused` 表示沿用之前同內容選出的維度，不代表這次沒有演化。`ftf.pilot_point` 是整個 C-order acquire 的索引；`ftf.pilot_drop` 看被捨去的最大 entry；`ftf.pilot_error` 看補零的驗算和上限解。未驗算時 error 是 `null`，價格不足和誤差過大可用 `ftf.pilot_verify_price_skipped` 區分。價格欄位對應[維度選擇](#dimension-selection)的候選、實測上限耗時、工作波數、估計驗算成本與可省時間；`ftf.pilot_wall_s` 含在 pilot 上花的時間，與 `evolve_wall_s` 有交集，不另加到總 wall。其餘欄位鍵見 [runtime 的維度 telemetry](runtime.py)。

用 C-order 點與邏輯事件轉移索引最新成功 preparation 的陣列，最後一項對應通往 terminal 的轉移。`ftf.projection_continued_states` 計實際續算的來源態，不含重用。`ftf.projection_identity_weight` 加總以 identity 代替的來源權重。兩者不計首次投影前的演化或半古典腔場 branches。終端單讀或沒有成功求解時兩陣列為空；重用沿用原診斷值。

<a id="projective-migration-evidence"></a>

### 驗證範圍

[FTF 投影鏈遷移對照](../../../../../docs/discussions/2026-11-22-ftf-projective-markov.md#量到什麼還缺什麼)區分縮樣的密度／讀出布居對照、獨立解覆蓋及尚未驗證的跨版本逐發分類與歸約前 compact 統計。Floor 0 是無 floor 近似的對照，不是獨立解。開發時用 [FTF 測試接縫](../../../../../tests/README.md#ftf-numeric-and-acquisition-tests)定對照層級；精度和完整 Run 的驗收另見 [ADR-0096](../../../../../docs/adr/0096-simulation-validation.md)。
