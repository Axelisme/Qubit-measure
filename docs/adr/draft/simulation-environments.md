---
status: draft
---

# 模擬環境、FTF preset 與參數檔

已核准方向的設計草稿。明確環境與 FTF 分段引擎已交付。早期單 round 重播已由 debug capture 取代，現行入口見各 owner README。F1／F2 校準已跑通，conditional Ramsey 取得一點，依「能跑起來」標準接受。這些歷史證據屬舊 backend，並非目前版本的精度或成本保證。本文保留使用者裁決原話，不以早期候選敘述替代現行 owner 契約。

**關聯：** [[0064]] 啟動組裝、[[0068]] remote transport、[[0069]] 實驗核心與前端、[[0071]] coherence 單位、[模組定位](../0072-module-boundaries.md)。演化引擎的黑盒邊界與內部分工見 [[0078]]。模擬入口與責任以本文及各 owner README 為準，舊 TLS 遷移已完成。早期選項比較保留於[討論快照](../../discussions/2026-10-13-simulation-environment-ftf-preset.md)。

## 目的

讓使用者經既有 GUI／MCP 量測、Run、分析與保存流程，練習 FTF 的工作點搜尋、conditional phase 與 leakage 校準。FTF 是 fluxonium–transmon–fluxonium，transmon 是 coupler。第一版不以精確預測真實晶片 gate fidelity 為目標。

2026-10-13，使用者指定優先順序：「提醒你，我們要討論的是在既有計算能力與物理計算模型與實作複雜度中，儘可能納入各種現實會有的現象。FTF會著重在two qubit gate與coupler上，單qubit的可以模擬的比較粗糙」。因此先保留 gate／coupler 的主要物理與可量測 I/Q，再權衡計算與實作成本，不以完整 Ramsey／echo 包絡或所有微觀 bath 為前提。

2026-10-14，使用者提出 white_noise、single_fluxonium、single_SQUID_transmon、FTF 的預計 preset 清單。對名稱確認及是否四個都在第一版交付，回答：「1是 2先FTF，架構設計保留擴充」。2026-10-15，使用者調整範圍：「也加入white_noise，請繼續」。因此第一版交付 FTF 與 white_noise，single_fluxonium、single_SQUID_transmon 仍是後續方向，不納入本版驗收。White_noise 不含量子演化，仍使用共同環境與 acquisition 契約；雜訊分布與幅度定義見下節。

擴充沿用共同 `SimulationEnvironment` bundle、request 與 signal 契約，替換模型與組裝接線。Program frontend／adapter 與 GUI 不寫死 FTF 的元件數、讀出配置或 YAML 欄位。FTF 自己擁有其模型限制；不為後續 preset 預建空 class、registry、plugin discovery 或通用 DSL。

完整 acquire 平均 1 秒／sweep point 是效能目標，不是已驗證保證。首用成本計入模型初始化、控制解析、prepare、演化、讀出、抽樣與 packing，warm 成本另列。Reps／rounds 不作分母。不能引用舊 M=8、toy gate 或 frozen-state readout 的速度宣稱達標。

## 決策

### Python 是環境入口，preset 的 YAML 是參數

環境由可信的 `startup(ctx)` 腳本 import builder 並組裝，GUI 不載入 environment。Measure 使用 `--script <path.py>` 選擇腳本；不給時只跑 zcu_lab 預設腳本，`--clean` 不跑任何腳本且與 `--script` 互斥。自訂腳本需要預設行為時自己 import 並呼叫，框架不先跑預設。選擇與 lifecycle 見 [[0064]]。

Python 組合物理模型、模擬資源、接線與 backend，不同拓樸不必填入同一固定 engine。FTF preset 自行讀 YAML，一般使用者複製範例並調整數值即可換樣品。Composition 注入選好的腳本 Path，lib 不反向 import lab，沿用 [[0072]] 的 C16。

2026-10-14，使用者澄清：「但我預期模擬參數yaml中能夠設計ch，也就是說，build_enviroment回傳應該包含mock soc」。FTF builder 依 YAML 的 channel 設定組裝可執行的模擬 SoC、匹配 soccfg 與模型接線。GUI／Notebook 直接使用這一對物件，不另外呼叫預設設定 helper 建立第二份 soccfg。具體 channel schema 由實作完成。

2026-10-16，對固定虛擬 QICK capability profile、只開放 channel 數量與接線的建議，使用者確認：「可以，請定稿spec與拆tickets，但不要實作，我會交給獨立agent實作」。初版採用固定能力規格。現行 FTF 依 pulse／mux readout 選用對應的固定 compile profile，不接受任意 clock、DDS、channel type、memory limits 或整份 QICK dict 覆寫。實際使用未綁定的 channel 時明確報錯。這保留環境接線能力，不先建立通用虛擬硬體設定框架；具體 profile 數值由實作明訂，不把研究候選值當預設。

同日，使用者提出：「可以有一個make_mock_soccfg(設定參數)，讓build_enviroment解析YAML並傳入。然後board是什麼？為什麼不直接soc？」對移除 board 包裝、環境直接提供 soc／soccfg 的方案回答：「好，採用，繼續」。Builder 讀取 YAML，將具名設定交給 program 的 `make_mock_soccfg` 或 mux 專用 `make_mux_mock_soccfg`，再用同一份 soccfg 建立模擬 SoC。此設定入口不讀 YAML 或解釋 FTF 物理，不因保留名稱而保留舊無參數介面的相容層。

YAML 不是通用 environment DSL。Launcher／runtime 不辨識 FTF 欄位，不建立 registry、設定繼承、plugin 自動探索或 hot reload。環境檔是可信 Python，不提供 sandbox。

2026-10-14，使用者比較傳入 controller 與回傳環境兩種方案，裁決：「考慮到要與gui解耦，我選第二種方案。」Builder 不接收 GUI controller，回傳具名結構中的已組裝 Python 物件。一般 `load_environment` API 保留可信 Python 檔的零參數 `build_environment()` 契約。FTF startup 與 Notebook 則直接呼叫公開 `zcu_tools.simulators.ftf.environment.ftf(...)`，不再另設 `environment.py` 薄包裝。GUI 不解析 FTF 參數或依描述重建 backend。

`SimulationEnvironment` 包含已綁定的 soc、匹配的 soccfg、已註冊具名裝置的 devices: DeviceManager，以及不含模型真值的公開 description。Builder 成功回傳後，caller 負責安排清理。Notebook 直接使用並清理 manager；GUI 腳本則經公開 facets 安裝 SoC 並逐一 register 已建 drivers，不把 environment manager 注入 session。GUI 只接管成功 register 的 driver，SoC 仍由 caller 擁有，不假設通用 close 方法。

FTF 範例先讀相鄰 `entry-template.yaml`，建立新 entry 與 global components。接著建立第一個 `initial` point，以 `ctx.context.apply_alias_rows` 初始化該 point 的 aliases。最後組裝環境、install SoC、register devices，GUI 即可從 New Tab 開實驗。它不依賴 `create_entry` CLI。建 entry／component 與 alias Apply 都走既有資源 owner，不由腳本自行寫 entry 檔案。

[FTF startup](../../../zcu_lab/simulation_envs/FTF/startup.py) 用 `zcu_tools.simulators.ftf.config.load_ftf` 讀取腳本旁的 `ftf.yaml`，用 `program.build_soccfg` 從獨立的板子 YAML 建立 `soccfg`，再呼叫 `ftf(settings, soccfg=soccfg, workers=simulation_workers(os.cpu_count()), warmup=True)`。共用 GUI 策略保留一核，至少使用一個 worker。啟動時在背景做數值準備與可用的 GPU 預編譯，不做 acquire。[Notebook 範例](../../../notebook_md/single_qubit.md#load-the-environment) 直接傳入工作副本 YAML 路徑與 `soccfg`，以 `workers=max(1, (os.cpu_count() or 1) - 2), warmup=True` 保留兩核並啟動背景預編譯。指定檔缺失或無效直接報錯，不 fallback。公開 `ftf()` 預設只用一個 worker 且不預編譯，兩個 caller 各自明示成本政策。

FTF、single_fluxonium 與 six_fluxonium 的 startup 都讀同目錄、不納入 Git 的工作副本，分別為 `ftf.yaml`、`single_fluxonium.yaml` 與 `six_fluxonium.yaml`。各環境的 `default.yaml` 是納入 Git 的樣板，不是 startup 的讀取來源。第一次使用先複製樣板；工作副本不存在時報錯並附上 `cp default.yaml <工作副本>` 指令，不退回樣板。2026-10-26，使用者對 single／six 比照 FTF 的方案確認：「亚某那个，我认同你采用你的方案」。

使用者與 agent 調整模擬設定都修改 YAML 工作副本，不以程式覆寫參數取代操作。例如關閉 six_fluxonium 的 pacing，就把六顆 qubit 的 `numerics.time_scale` 設為 0，不為 `six_fluxonium()` 新增覆寫參數。FTF 既有的 `time_scale` 覆寫只供測試使用。2026-10-26，使用者裁決：「我觉得你就直接改 YAML 档就好了，这个 YAML 档就是让人调的。而且为什么是直接读 default？ 我以为应该是读类似 ftf.yaml 这样子的东西。我不知道为什么 ftf 会有一个控制参数来复写，我是不希望啊，我知道了啦，这个是拿来测试用的，如果测试需要的话那就算了，但你自己使用的话应该是用用户的角度，也就是修改 YAML 档才对。」

Builder 回傳前失敗，由 builder 清理已建立資源。回傳成功後，腳本在第一個可能失敗的交付前登記 on_close，並只在 register 成功後記錄交給 GUI 的名稱。模擬資料來源繼續透過 environment manager 借用 drivers。Close callback 先從該 manager drop 已交付名稱而不 close，再關未交付 drivers，之後 GUI 才關自己接管的 drivers，避免雙關。未捕捉的腳本失敗保留已完成工作與 cleanup 登記，不回退正常模式或白雜訊。部分 close 失敗保留診斷，不宣稱清理成功，也不自動 retry。

正常關閉遵守既有 operation／Run gate，先 drain 再反序執行 callbacks，最後關閉 GUI 管理的 drivers。Device 的同名 live 不被替換，記得但未連線列只由腳本明確 remember，不由 framework persistence 回填。這不新增通用交易框架。

2026-10-13，使用者提出：「我覺得可以有FTF的enviroment或preset，內部有個yaml檔來放一些超參數，這樣方便用戶調」。對 Python 組裝、YAML 調參的分工確認：「好，繼續，同時你可以將我們的討論記錄到docs/discusssion中了」。更早的原則原話為「我第一版想做簡單一點的，不要做出什麼複雜的DSL架構，可以考慮宣告本身是python腳本」，原始日期未保留，於2026-10-13彙整。

### 啟動腳本與可信程式

GUI 不持有正常／simulate 模式。模擬認知集中在腳本，GUI 只提供一般 install／register／entry／tab 操作。選另一份腳本或重讀 YAML 要明確重啟，不提供 environment reload RPC。MCP `connect(script=...)` 只在 launch 新 GUI 時選腳本，attach 不重跑，顯式 script 在 attach 時拒絕。一般 startup 錯誤保留已完成部分並顯示 path／line，GUI 仍可用，不以 socket readiness 表示環境已完整建立。

2026-10-19，使用者要求：「gui本身應該設計成對simulation無知，然模擬的認知集中在啟動腳本中」。這取代 GUI 固定模擬模式的啟動規則。`--simulate`、GUI Use Simulate Env 與 MCP `simulation.initialize` 都不留相容入口。`is_mock` 由 SoC 自述，GUI 只轉發，不載入模擬類別判斷來源。

2026-10-14，使用者裁決：「先不必拒絕真實資源，我自己會採用主機隔離的安全方案。」因此不新增依模擬身份拒絕真實資源的連線／操作政策。既有 Run lease、控制身份與 mutation gate 照常生效，腳本選擇可能連硬體，仍需 caller 審閱及授權。

### 模型參數、裝置設定與量測輸入分開

| 資料 | 責任與生命週期 |
| --- | --- |
| 模型真值與校準係數 | 描述電路、耦合、耗散、線路與讀出，啟動時載入並驗證。 |
| 數值設定 | 基底、截斷、步長與容差，和物理參數分開；不承諾任意值都足夠。 |
| 裝置初值／目前值 | 初值只在啟動套一次；每 round 使用當下裝置值。 |
| Program 量測要求 | Pulse、gain、frequency、phase、timing、sweep、readout 與抽樣要求；YAML 不提供隱藏 pulse 來覆寫它。 |
| 校準估計 | 從 I/Q 推得，可用於後續量測，不直接改模型真值。 |

Loader 驗證必要／未知欄位、units、維度與數值合法性，失敗中止；solver 只收具名數值，不讀 YAML 或資料容器。`zcu_tools.simulators.ftf.config.schema.FTFSettings` 定義具名 schema 與預設值，[`zcu_tools.simulators.ftf.config`](../../../lib/zcu_tools/simulators/ftf/config/README.md) 的 `parse_ftf` 提供 field-path 診斷。範例參數不代表任意模型的精度保證。

2026-10-14，使用者提出：「可以考慮讓FakeDevice在建立時設定使用的參數，預設是native這樣」。對建立時指定且建立後固定的提案，回答「認同，再來要做什麼？」。FakeDevice 接受 value_unit=native／V／A，預設 native；driver 保存單位，Info 如實回報。Value 與 rampstep 使用同一單位，不自動換算。Setup 不切換單位，傳入不符單位時在寫入前拒絕；要換單位就重建裝置。

FTF builder 明確選 V／A，flux helper 比對實際 driver 單位，不以預設 native Info 代替。GUI／recipe 沿用裝置資訊，不新增 FTF 專用 DC driver 或物理分支。這不保留舊 TLS，也不決定白雜訊 mock 的去向。

2026-10-14，使用者對 DC／pulse 分開校準回答「同意」。控制映射為 `φ(t)=φ_offset+M_DC u_DC+φ_pulse(t)`，φ 是 F1、coupler、F2 的 Φ/Φ0。u_DC 來自該 round 的電壓／電流，M_DC 每欄明示 Φ0/V 或 Φ0/A，可有串擾。Pulse 另用 Φ0/gain 校準，先套來源線 delay／一階低通，再映射到 loops。實際 flux 進 Hamiltonian，不直接改寫頻率答案。

同日，使用者對 microwave、flux pulse、readout 的物理 gain 定義回答「1認同 2同意 3可以」：

- Microwave：`H_d/h=Σ_i,s Re[c_is g_s w_s(t) exp(i(2π f_s t+θ_s))] n_i`。c 為 GHz/gain，f 用 GHz、t 用 ns、θ 用 radians，保留完整 charge operator 與 signed complex envelope。不得逐 waveform 重設峰值或以 n01／π-gain 隱藏校準；採 RWA 時由 backend 處理振幅的1/2。
- Readout：`b_in=η g w exp(iθ)`，η 為 sqrt(photons/ns)/gain，program 另提供 carrier。模平方是入射 photon flux，腔內 photon number 是響應結果。Receiver gain／phase／offset／noise 獨立，接收增益不改物理驅動。

### 演算法參數看證據，模擬器參數看測試目標

**規則。** 分析、擬合、優化與波形生成的演算法參數，例如 FAST-DRAG β、擬合初值和 optimizer 設定，以文獻值為起點。本 repo 的模擬或量測有更好的證據就換，並在裁決中記下依據。模擬器參數映射環境，例如 FTF 的元件能量、耦合、損耗與驅動線強度。改這些參數要說明理由及其如何服務本次測試目標，並標明結果只適用於該模擬假設。

**例子。** CZ 的 100 ns FAST-DRAG 波形比較將 β 從 Singh 公式的 −55.6 ns 換成離線試算中表現最好的 +69.2 ns（`4b571e33f`，R03 FTF 場景、R05 DC，離線單閘比較）。`cz-fast-drag` 只在該 task 的 FTF 環境把驅動線強度乘以 3，排除 gain 不足，測試演算法能否在短閘降低 coherence error。高 SNR 只用來判定可行性與上限；流程的流暢性與穩定性在正常 SNR 下測。

**邊界。** 若測試要確認量測流程在真實環境能否順暢運作，不得為了讓測試更容易通過而調整模擬器環境。

**依據。** 2026-11-24，使用者：「模拟器参数，这种是环境的映射，这不可以乱改。另外一种是算法上的参数，也就是解析资料或者是优化之类的，这可以用更好的，前者不行。」「模拟器参数要改需要有合理的理由啊。通常服务于需求……但如果我们今天的测试是这个测量流程能不能在真实环境中流畅运作，那你就不可以作弊，把模拟器环境调成好测试的。」同日就 CZ 測試說：「你可以在高 SNR 下确定可行性以及上限，然后在正常的情况下测试流畅性以及稳定性。」原始討論未入庫。

### 每 round 捕捉輸入，不承接前次量子態

每次 acquire 固定一份 AcquireRequest，包含控制 timeline、量化座標、readout routes/windows、layout／mode 與 acquire 抽樣身份。每 round 真正執行前捕捉 EnvironmentSnapshot，包含裝置值與所用模型／校準設定版本；兩者加 round 身份組成 RoundRequest。這些具名型別由 `simulate.boundary` 提供，組合採具名欄位，不使用 dict 覆寫或 live device 引用。

2026-10-14，使用者提出：「我預期在acquire時會記一筆acquire request，而每個round又記一筆環境的參數，這兩筆合成一個模擬的request，這樣合理嗎？」對此拆分確認「好，繼續」。原因是「因為可以預見一種使用場景，每round間隔改一次flux device值」。下一 round 必須看到新值；不逐 ADC getter 重讀裝置，也不在 prepare_round 過早固定環境。

同一 acquire 的 program／layout 固定，已排定的 sweep／register／table 控制仍執行。不熱載入 YAML、不自動重編譯被改動的 cfg、不放寬外部 mutation gate。不同 flux rounds 的最終平均是混合條件平均，不自動形成 flux sweep，必須保留各 round 輸入以追溯。

模型不承接前一 shot、round 或 acquire 的量子態。每 shot 從當下 DC、含耦合 H0 的共同溫度 Gibbs 態開始；T=0 使用基態。Reps 間 relax_delay 不造成殘留激發或 repetition-induced steady state，shot 內 idle 正常演化。主機等待不延續量子態演化；single-fluxonium 的損耗漂移時鐘仍計入等待時間。

2026-10-13，使用者接受限制：「2理論上希望能支援reps這層的relax_delay效應，但可能難度太大了，每個shot獨立是可以的。」對熱初態選擇「B，需要考慮Thermal population」，並對初態／耗散使用共同溫度選擇「B」。這不是不支援熱人口，也不是證明跨 shot 演化不可行。

### Single-fluxonium 損耗漂移與模擬時鐘

Single-fluxonium 的選填 YAML `drift` 區塊為 `q_cap`、`xqp`、`aphi` 各自指定 `sigma` 與 `tau_s`。省略或 null 關閉漂移。選取的損耗值必須為正。`sigma` 是 ln(loss) 的穩態標準差，`tau_s` 是秒制相關時間。Log 平均值為 ln(YAML 損耗值)。每個新環境從 YAML 損耗值開始，第一筆 acquisition 固定 OU 時間原點。後續取樣用任意時間差的精確 OU 轉移，不用固定步長積分。

一個模擬環境共用一個 `SimulationClock`，時間等於 `time.monotonic()` 加只增不減的 offset。每個完成 round 增加 `max(0, 未乘 time_scale 的物理時長 - 實際牆鐘時長)`。牆鐘時長包含 snapshot、計算與 pacing sleep。取消或失敗的 round 不補 offset。Acquisition 間的等待由牆鐘自然計入。新環境重設 offset 為零。時鐘只在模擬側執行，真實 acquire 不接觸它，依 [[0072]]。

`SimulationBinding.acquire()` 作用域在 admission 後、request 建構前呼叫模擬端 preparation。`SingleFluxoniumSource.open_acquire` 消耗這份 preparation，不再次取樣。直接使用 Source 的 caller 則在 open 時取樣。整次 acquisition 的 sweep 與 rounds 共用有效損耗，DC 裝置值仍逐 round 捕捉。獨立 drift RNG 由 acquisition 根種子派生，不消耗既有 ADC 抽樣 stream。相同種子只在相同時間序列下重現軌跡。

開啟漂移時，模擬端每次 acquisition 寫一行 JSONL。預設位置為 `~/.local/state/zcu-tools/simulation/single-fluxonium/<session>/truth.jsonl`，builder/source 的 `truth_log` 可指定其他檔案。每行包含 session UUID、秒制 `sim_now`、UTC ISO `wall_time`，以及 `q_cap`、`q_ind`、`xqp`、`aphi`。新環境產生新 session。關閉漂移不建立檔案。I/O 失敗向 caller 傳遞，不偽裝成成功。

FTF 與 single-fluxonium 開啟 `numerics.debug_capture` 時，manifest 記錄已觀察的 round model identity 與當時的有效設定，包含取樣後的損耗。發布使用 round snapshot 對應的記錄。Truth 與 debug capture 均不進 Run、GUI、MCP 或 Labber metadata。此交付不新增 six-fluxonium 的獨立漂移，也不精簡跨 acquisition 快取。

### Acquire 接線與 projective readout

2026-10-14，使用者要求：「認同，我認為可以考慮建立一個攔截acuqire的ProgramMixin，讓既有program繼承。」並指定「關於Program集成，我希望模擬的認知集中在Mixin裡」。

SimulationAcquireMixin 由 program owner 提供，只在 MyProgramV2 共同基底接入一次。它準備 frontend／adapter 與資料來源，沿 super 委派既有 acquire，不讀 YAML、DeviceManager 或建立 FTF Hamiltonian。一般 MyProgramV2.acquire、具體 program 與 modules.run 不另留模擬分支；不建立 FTF 專用 mixin 或平行實驗類別。

使用者其後縮減範圍：「我目前沒有step_round的需求，有沒有簡單的方案」，並確認同步方案：「好，那用這個方案」。第一版僅支援同步模擬 acquire／acquire_decimated：

- 有 binding 時，在建立 request、消耗 acquire 抽樣序號或安裝本次資料來源前拒絕 step_rounds=True；沒有 binding 時原樣委派，正常硬體分步能力不變。
- 保留 mixin 前置於 ImproveAcquireMixin 的安排，只包住同步呼叫。取得本次資源後以 try/finally 清理資料來源、暫存及重入標記，保留已完成結果、environment binding 與確定性 cache。公開 acquisition 測試涵蓋此 MRO 與型別接縫。
- 同 program／模擬 SoC 只在呼叫期間防重入。拒絕在覆寫原工作前完成，不能進入會清掉原工作的新呼叫清理範圍。
- 不新增 AcquireLifecycleMixin、abort 入口、跨方法分步使用權或整組 prepare／finish lifecycle wrapper。同步 callback 例外會回到外層 acquire。

Run／QICK round loop、hooks、分類、normalization 與 averaging 沿用取數管線。EarlyStopMixin／cancel_flag 繼續擁有停止及部分結果語意，不承諾立即中斷同步 solver 或有界停止延遲；實測過久再評估合作式取消。

2026-10-28，使用者以「A我認為可以完整版。」授權三環境的中途 projective readout，取代初版僅末端讀出的限制。Single、six、FTF 都將帶 ADC trigger 的非終端 readout block 分類為 projective read。環境在 pulse start 以 retained DC 能量基底作 rank-1 對角投影，並續演化到下一次 read 或終端；三種環境都輸出 `ProjectionChain`。FTF 每次投影後把入射腔場設為真空，逐層依被佔據的 DC 能階求轉移（[[0078]]）。未帶 trigger 的非終端 block 仍是 cavity drive，FTF 保留既有 cavity-drive 演化，single／six 在演化前拒絕。

讀出視窗的裝置時間配對、block owner 與跨投影規則見 [ADR-0078](../0078-evolution-module-boundary.md#ftf-讀出窗依裝置時間配對)。同一 template 跨 point、同一 numeric preparation 跨 template 的 projective block 數與各 ADC/event grid 數必須一致。Six 以每個 routed source 為單位，先完成所有 source 的 preflight，再開始任何演化或取樣。

所有 ADC 與 projection populations 共用 logical-event 軸。ADC 未觀測的 event 保留空 grids，不產生 read 欄。允許所有 ADC 都略過終端觀測，終態仍進 integrated counts；每個 ADC 至少觀測一個 event。Single 的公開 `preflight`／`prepare_readouts` 接收同 cavity 的完整 ADC 集合，six 不逐 ADC 重建投影。

Raw 與 decimated 每發沿 `ProjectionChain` 逐 event 抽投影狀態，再為各 event 抽 CTMC path。觀測同一 event 的 ADC 共用 path，receiver noise 各自獨立。
Integrated 以逐態 multinomial flow 抽各 event 的 state histogram，再用累積邊界編成共用 category 軸，每點最多 `1+Σ(S_e−1)` 個，不隨 reps 成長。每個讀出的 noiseless total 由對應事件的 counts 乘條件均值後加總。Flow 保留各事件 occupancy 的聯合分佈，但 bins 只編碼各事件邊際，不代表真實 shot 路徑或跨事件物理 joint。Herald 期間的 CTMC transitions 只影響該次 IQ，不回饋後續密度演化。投影不依 IQ 可分辨性聚類，不支援 MIST 或資料相依 feedback／active reset。

Single／six 的 `numerics.projection_prune_floor` 與 FTF 的 `numerics.projection_weight_floor` 都接受有限 `0 <= floor < 1`，且都必填。
Single／six 樣板明填 `1e-9`。FTF 的樣板值見 [FTF 工作副本與調參](../../../zcu_lab/simulation_envs/FTF/README.md#工作副本與調參)連結的 YAML。
三種環境按點、按轉移套 floor。來源態機率低於 floor 時用 identity 列，留在原態；其餘來源態用 solver 的轉移列。這項近似不丟機率、不重新正規化。Floor 為零時不套這項近似。Single／six 每個 plan 對至少一點需要的狀態聯集演化一次；某點不需要的列即使算過也不用。
Diagnostics 記每點每轉移實際續演化的來源態數，以及 identity 列的近似機率和。FTF 稱後者為 `ftf.projection_identity_weight`，single／six 稱為 `uncontinued_probability`。一點的路徑 total variation 不超過它跨轉移的 identity 列機率總和，不含 solver 誤差。`evolution_calls` 記含 prefix 的實際呼叫，不能由採用數換算。表示與代裁見 [[0078]]。
沒有 projective read 的 template 保留原 raw、integrated、decimated 輸出。Continuation density 與完整 preparation 重用的區別見 [[0078]]。

### Compiled frontend 與小介面依賴

`TimelineProgramV2` 使用已交付的 compiled simulation frontend。
IR compiler 發布具型別、不可變、與 simulation 無關的優化前 snapshot；producer 提供 loop／branch／source 與 body 邊界及 resolved sweep／table definitions。
Frontend 讀取 detached instructions 並核對結構，不回讀 Module tree，也不從 jump 反推結構。
Sweep points 是獨立向量 lanes，reps 只保留次數；shot 內的非 sweep loops 依標記迭代，不展開指令流。
跨 point／rep 的狀態延續在建立 request 前拒絕，不提供 ordered fallback。
支援範圍依 instruction effects 判定，未知效果在 backend 前拒絕，不是通用 tProc ISA emulator。
`SimulationAcquireMixin` 對 `SimulationSoc` 使用唯一 compiled request builder，傳入 SoC routes；其他 SoC 保留 QICK acquire。
Builder 輸出 detached numeric requests，舊 Module-tree frontend 已移除，沒有 selector、legacy oracle 或 fallback。
Owner 決策與日期引文見 [[0083]]，snapshot 與 admission 細節分別見 [IR README](../../../lib/zcu_tools/program/v2/ir/README.md#pre-optimization-compile-snapshot) 及 [simulation README](../../../lib/zcu_tools/program/v2/simulation/README.md#compiled-request-builder)。
全部實驗已遷移至 TimelineBuilder／TimelineProgramV2，legacy program、builder、module init／run 與 control module 已移除。

2026-10-14，使用者選擇「我也認為保持Module語義的解析比較可行」，並對 execution context／分段求解回答「可以」。這是原 Module 語意 frontend 的歷史依據，已由 [[0083]] 的 compiled frontend 決策取代，不再規範現行 acquisition 如何解析控制流。

同日，使用者指定放置：「採用建議，然後考慮到這個模擬機制高度依賴program的Module，所以我認為其位置應該可以放在program/v2中的子模塊，但其他program模塊不可以依賴他，這樣方便維護的同時保持解耦。」隨後澄清：「那也可以只依賴Mixin，不是不能依賴，而是耦合度要小到只有幾個接口」。以澄清為準，不禁止所有依賴。

Frontend 與 mixin 位於 program/v2 專用子模組；一般 program 只用公開 mixin 與少量契約，不直接操作 interpreter／engine internals。物理 backend 留在數值 owner，YAML 與組裝不移入 program。`program-simulation-entry` contract 限制繞過公開入口的直接依賴，允許入口正常委派內部，不新增或放寬 ignore_imports。

現行 frontend 依編譯指令效果處理確定性巢狀控制、table-driven pulse／readout 與 raw-word consumers，不按 Module 類別選解析器。原生 `TableParam` pulse／readout 查表在所屬 loop 每圈結尾更新下一點，最後一點後回到第一點。`Pulse(length=TableParam)` 保留每點量化後的實際長度。Reset 仍只發實際事件，不強設 ground。FTF 不新增 BathReset reservoir 物理。

Timeline 分開 pulse events 與 ADC windows，保留量化座標、signed complex samples／sample axis、carrier、phase reference、通道與來源。Frontend 不讀物理參數或選 solver 步長；backend 不解釋 Module 類別。不同控制路徑有對應 timeline，相同控制可共用不可變資料。

### 固定訊號契約與重現

2026-10-14，使用者確認：「認同，所以一個enviroment可以自由定義的部分應該是演化的方式，而輸入(timeline等)與輸出(訊號等)應該是固定格式。」Backend 接收固定 RoundRequest，一次回全部 ADC，不接收 program、driver 或 session，也不組裝最終 acquire 結果。

對 backend 求和、adapter 處理 buffers、原 acquire 正規化與平均的分工，使用者回答「認同」。Backend 回 demodulation 與 receiver 響應後的 float64 ADC sample units：integrated 為每 ADC `(execution, read, 2)` 的離散 sums；decimated 為 `(execution, read, sample, 2)` 的 traces，不平均 reps。不同 ADC 可有不同 sample count，末軸為 I、Q。

Adapter 處理 QICK channel ordering、shape 與 nearest-even int64 rounding；非有限或超界報錯，不 wrap／clip，不新增完整 ADC 飽和模型。原 acquire 處理 normalization／averaging，decimated 只平均 software rounds。Companion accumulated 由同一 trace 求和，不抽第二份 noise。Integrated 可直接算等價離散和與 noise statistics，不強制配置所有 traces。

Root seed 可指定或生成。各 acquire 使用獨立抽樣流，round／point／shot 有明確身份；取消不重用已消耗的 acquire 序號。只快取確定性計算，完整 key 與 round index／seed 分開；清 cache 不改相同輸入與 seed 的結果，不承諾跨 library 版本 bit-exact。

Acquire 與 round 記錄可引用去重，但模型、waveform、設定內容必須保留且可解析，不能只留下可被覆寫的路徑。正常 GUI／MCP 取得 I/Q、分析、控制值與一般 Run provenance。Run provenance 不讀模擬 binding。模型真值與重播資料另存，不以模型真值幫操作者校準。這是介面界線，不是對本機檔案權限的 sandbox。

量測 agent 同樣以量測取得初值、估計與裁定。模擬器真值是 preset YAML 的模型參數（例如 FTF `ftf.yaml` 的 chip 與 dc_bias），以及由它們推出的頻譜與矩陣元素。只有使用者為 debug 明確授權的任務才讀真值，讀到的數字記為 debug 對照，不寫成量測結果。

例：2026-11-19 的 FTF CZ 任務經使用者授權讀 `ftf.yaml`，模型給出 CZ 躍遷 5799.662 MHz，只用來對照；量測上的共振由 2π 回返 gain 對頻率的掃描定為 5800.007 ± 0.015 MHz。
邊界：模擬器維護者核對模型與量測是否一致時照舊讀真值，這屬於 [[0078]] 調試介面的用途。

2026-11-19，使用者在該任務後的討論中說：「這次偷看只是為了debug，實際使用不能偷看」。原始討論未入庫。

### 固定讀出線背景

FTF、single_fluxonium 與 six_fluxonium 共用 `simulate.adc.Receiver.background(f)`。
`resources.simulation_schema` 驗證 YAML；experiment 只轉成 ADC 的具名數值 records。
FTF detached author config 保存 ADC frozen dataclasses，preparation key 不依賴 YAML schema。
數學只由 ADC 實作，不改 physical cavity fields、耗散、receiver offset 或 noise。

既有 `ripple_*` 駐波與 dB/GHz 斜率保留。每個 receiver 的 `background` 可另填：

- `extra_ripples` 列表，每筆為 `depth`、正值 `period_mhz` 與選填 `phase_deg`。
  每筆駐波以 `1 + depth·exp(i·phase(f))` 與原背景相乘，depth 範圍為 `[0,1)`。
- `roughness` 包含非負 `amplitude`、正值 `correlation_mhz` 與非負整數 `seed`。
  它以 `1 + z(f)` 乘上背景。Amplitude 是複數 perturbation 的 RMS。
  Correlation 是 ensemble 相關降至 `e^-1` 的頻距，頻率相關近似 Gaussian。
  ADC 以獨立 PCG64 stream 產生固定頻譜，不逐掃描點抽亂數。
  同一設定、seed 與頻率的值相同，不受點數、順序或 acquire 次數影響。
  有限頻段的 RMS 與相關寬度會有統計起伏，不承諾跨 NumPy／數值版本 bit-exact。
- `band_edges` 可填 `low` 或 `high`，每側為有限 `corner_ghz` 與正值 `rolloff_db_per_ghz`。
  角外衰減隨距離以 dB 線性增加，角內不衰減。振幅在轉角連續，兩側都填時 low 必須低於 high。

`roughness.seed` 預設 0，與 `numerics.seed` 無關。背景代表固定線路與接頭，
不應隨 session 的量測雜訊改變。即使 `numerics.seed: null` 每次選不同雜訊 seed，
背景仍固定；更換線路形狀時才改 `roughness.seed`。

三個選填項預設分別為空列表、null 與 null，省略時逐點保留原數值。
共用 schema 拒絕非法範圍與非有限值，錯誤包含欄位路徑。Format／version 不變。
三份 `default.yaml` 樣板改用 68／44／308 MHz 駐波、2% 複數 RMS roughness、
約 −4 dB/GHz 斜率與 3.7 GHz 低頻轉角。這些值模擬實測背景的尺度，不是線路校準。
既有未納入 Git 的工作副本保持原樣，使用者需自行補上新欄位並重啟環境才看得到。
完整公式與數值 seed 規則見 [ADC README](../../../lib/zcu_tools/simulate/adc/README.md)。

### 第一版模型組合與控制非理想

2026-10-13，使用者對保留 arbitrary I/Q 與第一版模型組合回答：「你說目前把 arbitrary I/Q 轉成 abs(I+jQ)是目前的SimEngine嗎？確實不理想。採用建議」。FTF 在含耦合聯合空間演化，產生 coupler 調諧、混成、idle ZZ、conditional phase 與 leakage，不直接套理想 CZ。

F1／F2 使用 Fluxonium，coupler 是真正 flux-dependent circuit。使用者選擇：「1A，就是要練習用實驗找工作點」。F1–C、F2–C 與 F1–F2 皆用完整 charge coupling；2026-10-14 使用者要求「可能要考慮非零的F1-F2 coupling」。g12=0 只表示關閉該項，非模型假設。

控制包含 bias offset／gain、固定 DC flux 串擾、可含相位的 microwave 串擾、來源線 delay／低通與多指數 distortion。先來源線響應、後 loop 映射；同 shot 保留 tail，每個獨立 shot 從當下 DC 線路穩態開始。不建立任意 transfer-function framework，不丟失 envelope 符號、quadrature、carrier 或 phase。

FTF 的 `flux_lines.f1`、`coupler`、`f2` 各可宣告一條序列內磁通線，以獨立 generator 的 signed gain 乘 `flux_phi0_per_gain`，再套該線的 delay、tau 與 distortion。Flux generator 不與其他 flux、drive 或 readout 線共用。省略 flux lines 時，既有 DC／drive／readout 行為不變。`DriveLine.operator: flux` 仍是 round DC 的小訊號導數，不代替這條時變 flux 路徑。Schema 與接線以 [FTF 欄位指南](../../../zcu_lab/simulation_envs/FTF/field-guide.md#flux-lines序列內磁通校準與濾波)為準。

Flux pulse 經 `FluxSchedule`／`flux_waveform` 交給既有演化引擎，Hamiltonian 使用 retained 固定 DC 投影內的 exact flux expansion。Bath levels 以相對 DC 的 `1e-3 Phi0` 格點量化，平手取偶數，小於 `5e-4 Phi0` 的偏移吸回 DC。連續 waveform 在 2 ns DAC 格點取樣並線性內插，不隨 level 重建固定 DC 投影。大幅 excursion 的 native、local 與 retained-level 收斂仍由使用者驗證。

Six_fluxonium 的各 cavity 委託 `SingleFluxoniumSource`，與 single_fluxonium 共用 `SingleFluxoniumModel` 及包含 Purcell 的物理模型，不另寫一套六 qubit 損耗模型。多 qubit 拓樸、coil＋local 兩源與無快磁通等環境差異見 [six_fluxonium README](../../../zcu_lab/simulation_envs/six_fluxonium/README.md#physical-model-and-single-fluxonium-consistency)。比較前在各自的 YAML 工作副本對齊物理常數。2026-10-27，使用者要求「10a 選i，但請讓six_fluxonium的模擬與single_fluxonium一致」，並授權「six_fluxonium也是，你決定。」。確認兩者已共用物理核心後，使用者答覆「接受」，因此不改程式。

### Coupler 固定座標與固定演化基底

2026-10-14，使用者對固定電路座標／固定低能投影回答「同意」。Coupler 採零 loop-inductance、對稱 flux 分配的有效 SQUID，不加入額外 loop modes。固定 θ 下：

```text
Hc(f)/h = 4 EC (n - ng)² - EJmax cos(πf) cosθ + d EJmax sin(πf) sinθ
f = Φ/Φ0, EJmax = EJ1 + EJ2, d = (EJ2 - EJ1)/(EJ1 + EJ2)
```

靜態可經相位平移對應 TunableTransmon effective EJ；含時演化保留固定 θ，不混用不同 flux 的 shifted-frame eigenvectors。不宣稱任意快速 flux 的電容分配／感應電壓效應都精確。

原生算符先投影至固定 local levels，再組 FTF product space；不建立三個完整 native spaces 的巨大 tensor product。每個獨立 DC 控制點由無外部 pulse、含耦合 H0 選最低 M 態形成 V。Hamiltonian、drive、dissipation 一致表示在固定 V；同 shot 不換基底或重設狀態。n² 先形成再投影，不能平方已截斷 n。

使用者裁決：「結果是不是收斂的模擬器不要保證，讓用戶自己透過yaml檔設定並自己負責，可以有註解標識建議。」Cutoffs、local levels、M、步長與容差由使用者設定，不自動收斂認證或擴張基底，不用 sink 或靜默重新正規化掩蓋失敗。M=8 不是通用預設；開發 reference 比較不成為 runtime 保證。

[固定 DC flux prototype](../../discussions/2026-10-28-ftf-fixed-dc-flux-benchmark.md) 的結論為「未認證，僅界限」。M16 只是最大成功執行尺寸，不是收斂 reference。M24 首點與 M32 reference 的 phase/gauge quadrature 失敗，其餘五個 M24 候選未執行。這些結果不認證 excursion 幅度可用區或裝置 reset fidelity。

### 以既有耗散模型推導相干時間

2026-10-13，使用者要求：「我認為應該使用T1_curve與T2_curve裡的工具，使用Temp/Q_cap/Q_ind/x_qp等在yaml裡的參數來推導T1/T2值。」重用物理 spectral models，不新增手填 T1／T2 的平行真值。

[T1 工具](../../../lib/zcu_tools/notebook/analysis/t1_curve/README.md)使用 Temp、Q_cap、Q_ind、x_qp；[T2 工具](../../../lib/zcu_tools/notebook/analysis/t2_curve/README.md)另有 A_phi、n_th。Temp 單位為 K。有效01 equilibrium T1 不能當每條 jump 的 directional rate；echo characteristic rate 也不能當任意 Ramsey／gate 的精確模型。

數值公式由數值 owner 提供，分析與模擬共用，不由 preset 複製或 solver 呼叫 Notebook workflow。`simulate.spectra` 集中 loss spectra，`simulate.baths` 與 `simulate.fluxonium.coherence` 共用。`simulate.dephasing` 提供 T2 純計算與 CP 多能階 dephasing，Notebook 呼叫數值 owner，不新增逆向 import 或放寬 contracts。舊 T1、pointwise Q、Purcell 單位修正已獨立合併，契約見 [[0071]]，不再列為此 task 待辦，也不自動改歷史 fit／Q。新 joint kernel 仍須獨立單位、零溫與小 gap 驗證。

### 多體 directional rates 與 coupler 耗散

2026-10-14，使用者對分段更新 dissipator 與第一版 loss channels 回覆「採用」。使用 joint gaps 與 bath matrix elements 算 rates，共同 Temp 決定上下躍遷的 detailed balance。固定 H0／無 drive 時保持 retained Gibbs 穩態，不保證唯一熱化終態。

F1／F2 納入 capacitive、inductive、quasiparticle 有效模型。Coupler 以 Q_cap 為基線，有明確有效阻抗／互感參數時可加 charge-impedance 或 flux-bias-line loss；不搬用 Fluxonium inductive／qp 公式。Baths 先彼此獨立，joint mixing 不代表新增 correlated bath；控制串擾或共享 readout line 也不自動增加共同 relaxation bath／Purcell。

Dissipator 依 filtered flux 分段更新，用無 microwave、含耦合 H 建 instantaneous dressed jumps，再轉回固定 V。Coherent Hamiltonian 依實際 waveform 演化，段間不重設狀態；靜態條件可重用，不每個 microwave carrier cycle 重建。這是 weak-coupling Markov secular 近似，不含 drive-dressed／Floquet bath 或 memory。

現行 flux 路由依 waveform 與微波控制選擇。沒有微波時，零 tau、無 distortion 的理想常數 baseband 階躍走 `t4` 與 sudden 換基底，continuous waveform 的 motion rows 走 `adiabatic_map`。有微波的 continuous flux rows 走 `flux_dop853`。

`adiabatic_map` 即使 row bath 含 rates，也只衰減 coherence，不做 population 弛豫。只有 ramp 遠短於 T1 才能忽略缺少的弛豫，接近 T1 的 ramp 會低估弛豫。T1 reset 需要真正 constant park row 走 `t4`，仍在變動的 filter tail 或全程 `adiabatic_map` 不構成 T1 reset。引擎的 quadrature 收斂不認證物理 adiabatic 條件。路由與兩態 reset 驗證的範圍見 [FTF 契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md#flux-pulses)。這裡記錄既定近似，不更換引擎或 cache policy。

事件區間不等於常數 H 區間。Backend 依使用者精度設定處理時變 envelope／carrier／flux；固定 generator 可重用傳播作用，時變區間重用算子並積分。段間接續量子態、filter、phase 與讀出場；進入狀態不同時不可直接重用上一段輸出。

### 有效 pure dephasing 與殘餘 photons

2026-10-14，使用者對有效 Markov dephasing 與 n_th 顯式／缺省來源回覆「都採用」。F1、coupler、F2 的 A_phi 以 joint flux sensitivity 差套用 first-order echo characteristic rate；各 loop 先獨立，不從控制串擾推造 noise covariance，不加入二階 flux noise。

Photon dephasing 使用 joint-state resonator pull 的完整差、total linewidth 與 n_th，不因參數名 chi 再除二。不同 resonator photon fluctuations 先獨立，共享線路 coherent response 仍保留。兩種 pure dephasing 在相同 flux segments 更新，須有合法多能階 generator，保持 populations／Gibbs，不重複加入 relaxation 的1/(2T1)。

每個 resonator 可明示非負 n_th；省略則用共同 Temp 與 bare frequency 的 Bose occupation，明示0或零溫缺省0關閉該項。非法值不能當省略。Driven coherent photons 不計入 n_th，不另建 thermal bath 溫度或 photon population dynamics。

這是低 occupation 下的 exponential Markov 近似，不生成精確1/f包絡、Ramsey／echo 差異或逐 shot 低頻 noise trace，echo 不消除此不可逆 dephasing。適用假設留在文件，不以事後降低 I/Q contrast 代替演化。

<a name="分段引擎與重算式重播"></a>

### 分段引擎與 debug capture

FTF acquire 使用 `simulate.evolution.Engine` 的分段算法。FTF 環境換算模板單位、取得 DC 模型，再把 timelines 交給引擎。引擎切段、分類、去重並建立本次演化的 preparation，再以 joblib threading chunks 演化至 readout 起點。引擎在呼叫間保留 routing facts，`FTFSource` 則可保留完整的讀出 preparation 與所選維度。兩者的記憶體預算與失效條件見 [FTF preparation reuse](../../../lib/zcu_tools/simulators/ftf/environment/README.md#preparation-reuse)。

離線 Intel OpenCL 建表、U-table library、archive/reuse/validation 發布流程與 persistent exact density records 已移除。FTF 不需要數值資料庫路徑，也沒有 `build_database.py`。選裝 `gpu` extra 可讓合格的 `dop853` rows 在 OpenCL GPU 上執行，見 [GPU backend](../../../lib/zcu_tools/simulate/evolution/README.md#gpu-backend)。這套執行 backend 不做離線建表。引擎內部的週期表與 gate prepare 只在記憶體中重用，不是磁碟建庫機制。Routing-facts 預算不包含模型、solver、ADC、回傳 density 或仍被工作持有的資料，不是 process RAM 上限。

FTF 在符合條件的 acquire 以上限基底解一條 pilot，再從完整 density 選候選維度。只有剩餘 timelines 的預估節省超過驗算成本，FTF 才以候選維度驗算一次。估價不回本或驗算超過誤差預算都用上限。規則與估價欄位見 [FTF dimension selection](../../../lib/zcu_tools/simulators/ftf/environment/README.md#dimension-selection) 和 [routing telemetry](../../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)。

每 round 捕捉當下 snapshot。相同 snapshot 的 round 重用完整的讀出 preparation；若上一 round 用 pilot 的上限結果填一點，本 round 先用選定維度演化整批。Snapshot 改變時重新演化。每 round 使用新的抽樣身份，獨立 shot 不承接量子態或隨機輸出。

開啟 `numerics.debug_capture` 後，從 manifest 的 `inputs` 讀 Engine 輸入與每列實際 routes。FTF 與 single-fluxonium 的 `metadata` 保存 acquire 成敗、實際 seed／sequence、每輪 DC 與 model identity，以及已觀察 identity 的有效設定。沒有 round snapshot 時讀 admission settings。Telemetry 開啟時用 `capture_file` 找到同次 acquire 的 manifest。這些診斷資料不進一般 Run/native/RPC metadata。

數值 API、preparation lifetime 與記憶體歸算見 [evolution README](../../../lib/zcu_tools/simulate/evolution/README.md)。早期離線建庫方案只保留於[討論快照](../../discussions/2026-10-15-offline-propagator-library.md)，不再描述現行入口。依賴方向仍由 [[0072]] 的 C8、C9、C12 保護，沒有新增 simulate→resources／program／device 依賴。

### 演化與 ADC 數值工具

下段保留初版的分工與歷史路徑。現行 FTF 的 YAML、環境組裝與數值模型分別由 [`simulators.ftf.config`](../../../lib/zcu_tools/simulators/ftf/config/README.md)、[`simulators.ftf.environment`](../../../lib/zcu_tools/simulators/ftf/environment/README.md) 與 [`simulators.ftf.physics`](../../../lib/zcu_tools/simulators/ftf/physics/README.md) 擁有。

數值能力位於既有 `zcu_tools.simulate` 下的子模組，不新增頂層 package。Library 提供演化與 ADC 兩個可分別使用的工具，由 environment 作者組合，不強制綁成單一使用入口。公開入口為 `simulate.evolution`、`simulate.adc` 與 `evolution.populations`。`resources.ftf` 擁有具名 YAML 與 field-path 診斷，`experiment.ftf` 組裝固定單位裝置、接線及逐 round snapshot，`simulate.ftf` 只收數值。依賴沿 C8、C9、C10、C12，不新增 ignore。

2026-10-15，使用者裁決：「你剛剛不是設計成一個子module嗎？怎麼邊package? 1235認同 4我認為可以lib可以拆成兩個工具，分別處理演化與ADC，讓enviroment作者使用」。其中 1、2、3、5 分別是提供數值模型、保留連續控制描述、統一演化入口並內部選算法，以及模型／資料可常駐但每次明確傳入初態。

模型建立方提供一致 basis 下的 Hamiltonian、drive operators 與耗散資料；演化工具不解析 FTF YAML 或 QICK Module。控制保留 envelope、frequency、phase 與絕對時間，只有真正的 arbitrary waveform 才以其 samples／時間軸表達。演化工具集中處理切點量化、聯合區段、算法與資料重用，呼叫端不逐段挑 solver。

演化輸出量子態。Environment 作者顯式呼叫 library 的 population 轉換工具，再將 population vector 與匹配的數值讀出模型、採樣設定及抽樣身份交給 ADC 工具。轉換工具明確處理 density 的表示座標、目標 basis 與狀態順序，不隱藏在 ADC 內。FTF 的條件平均讀出與 noise 契約不變，QICK buffer 格式轉換及既有 acquire 正規化仍由 program adapter 負責。

2026-10-15，使用者裁決：「同意，我預期是：basis+density matrix -> population vector -> adc iq，每步由enviroment作者調用工具達成，這樣也能方便紀錄population演化成圖（可用於debug）」。隨後澄清：「我說演化有歧義，我是只沒變成iq的population」。因此 environment 作者可以保存或繪圖檢查 I/Q 生成前的 population，不因此新增時間 trajectory 或內部積分步輸出。繪圖不放入數值工具，診斷 population 不混入量測訊號格式。

模型與 caller-owned 完整 preparation 可重用，Engine 不保留跨 evolve 的數值產品。量子態不隱含承接上次呼叫。同一 timeline 內由引擎明確接續，跨 shot／round 不繼承。數值工具不自行猜測 round；resources 只保存私有重播輸入，不保存演化表或 density records。

依賴仍受 [[0072]] 的 C8 分層、C9 無循環及 C12 穩定工具不依賴有狀態能力模組約束。這不建立 simulate→program／resources 的新依賴，不放寬 ignore_imports；`program-simulation-entry` contract 限制一般 program 只依賴公開 mixin 入口，入口可委派 frontend 與 adapter。

### 多體演化與讀出模型

Readout 採弱讀出、dispersive、線性 resonator 與能量基底 QND mixture，不增加 resonator quantum Hilbert space。引擎在各 projective read 與終端 readout 起點回到 DC 能量基底。ADC 固定使用 DC 格點的 basis、rates／pulls，忽略殘餘 flux tail 及重疊 controls。量子演化仍包含 herald 之後、終端 readout 起點之前的 controls。每點可有多組 projective read 與一組末端 readout，每組使用單 pulse 或共同起點的 mux tones。這是讀出近似，不宣稱 tail 已消失或 ADC 支援時變 flux。二階 dispersive pulls 對所有可佔據 retained states 計算，virtual transitions 可來自較大的 parent space，不給 leakage／coupler states 任意零 pull。

2026-10-14，使用者提出：「readout_source/receiver一個就好，因為共用傳輸線。」對是否也只用一個 generator 與一個 ADC readout channel 的追問，確認：「是的，只有一個gen_ch與ro_ch」。初版 FTF 的 readout_source 與 receiver 各一個，分別綁定 YAML 指定的 gen_ch 與 ro_ch，不合併 microwave／flux control 的其他 generators。現行 FTF 另支援 mux readout，一個 generator 發出共同起點的有序 tones，每個 ADC receiver 接收全部 incident carriers，再以自己的頻率解調。同一 shot 的全部 ADC 沿同一條投影狀態 chain 取樣。觀測同一 event 時共用 CTMC path，receiver noise 各自獨立。單 pulse 與 mux 的現行設定及數值契約見 [FTF README](../../../lib/zcu_tools/simulators/ftf/environment/README.md)。

R1、R2 共用 reciprocal、co-located two-port transmission line，包含 off-diagonal radiative damping，不等同兩條獨立 Lorentzian 相加或僅共用 ADC。Two-port 指物理端口，不代表雙 ADC。每個 receiver 觀測共同線路輸出並加入[等向接收雜訊](#等向接收雜訊)。有限 pulse 經 classical field evolution，ADC 以總讀取線延遲推遲物理輸出，再解調、取共軛成微波 I+iQ，套 receiver gain／phase／offset 並加入 noise。各 resonator 的 mismatch 相位只旋轉其散射項，不改 shared-line 動力學。數值與欄位契約見 [ADC README](../../../lib/zcu_tools/simulate/adc/README.md) 及 [FTF 欄位指南](../../../zcu_lab/simulation_envs/FTF/field-guide.md)。

2026-10-14，使用者對「保留空間內的多能階relaxation＋條件平均讀出，不追逐shot衰減細節」回答「好，同意」。對每個 readout 初始 joint state 計算含既有 directional relaxation／thermal transitions 的條件平均響應，涵蓋矩陣元允許的 cascade、直接跨級、coupler／leakage states 與熱激發，不限0↔1。不新增 readout T1、空間外態或 ground sink。

響應保留 population 與 state-conditioned 場 moments 的關聯，不能只平均 resonator frequency 再解單一場方程。Integrated 將各讀出的條件均值依其事件的 occupancy 加總，得 noiseless total。共用 bins 只編碼各事件邊際，不表示跨事件物理 joint。Raw／decimated 沿同一發的 chain 取樣，每 event 再抽 CTMC path。兩種取數都使用同一份 `ProjectionChain`，不逐 shot 重解量子演化。Raw path 生成跳變時間造成的 IQ 尾巴與跨 ADC 關聯，但 herald path 不回饋量子續演化。

此模型不新增 power-induced transitions、額外 readout Purcell、強 backaction 或 Kerr，不作硬體 single-shot fidelity 認證。相同物理條件可共用演化與條件平均響應，reps／rounds 主要增加抽樣及資料輸出，成本仍須實測。

### 等向接收雜訊

**規則。** `resources.simulation_schema.Receiver` 要求 `noise_psd_adc2_ns` 為有限非負純量，代表每個 I/Q 分量的雙邊白雜訊 PSD，單位 ADC²·ns。I 和 Q 獨立，各自的變異數為 PSD 除以取樣間隔 ns。設定不接受 2×2 矩陣，不自動轉換舊檔。

**例子。** 取樣間隔為 10 ns、PSD 為 400 ADC²·ns 時，I 與 Q 的單樣本變異數各為 40 ADC²。填 0 會關閉接收雜訊。

**邊界。** 此規則管束 FTF、single、integer 與 six fluxonium 的模型設定。環境把純量換算為對角共變異矩陣，交給 `simulate.adc` 的一般取樣介面。這不限制其他訊號來源造成的 IQ 分布，也不改寫分析模型。

**依據。** 2026-11-22，使用者：「我从来都没有要求杂讯要出现不同方向的异性我从来都是假设杂讯是各项同性所以这个机制完全没有必要留着，直接全部同向就好了。等向」。對移除矩陣欄位的方案答「我选 A」。見[模擬器接收雜訊只保留等向設定](../../discussions/2026-11-22-isotropic-receiver-noise.md)。

### Lookback、適用域與 GUI 邊界

2026-10-14，使用者裁決「1納入 2你跳變的計算難度為什麼與reps/rounds有關？ 3不檢查也不管 4同意 5可以」。其含義為納入物理 lookback、不介入近似適用域、接受 seed 重現方向，以及允許 YAML 草案；不代表批准完整 schema 或新的 benchmark。

Lookback／acquire_decimated 使用相同有限 pulse 與條件平均場，輸出時域 ADC 資料，不以 TLS／白雜訊替代，也不聲稱生成單 trace 的隨機衰減跳變。不同 acquire 使用各自抽樣流。

不建立 mixing、n/ncrit、短窗、背景 photon occupation 的 runtime 適用域門檻、警告、拒絕或 quality policy。模型假設仍明示，不代表任意設定都準確。必要輸入合法性、未支援操作與真正 solver 失敗仍報錯，非有限或空資料不能冒充成功。

同日，使用者要求：「我不希望改動太多gui內的邏輯，前者不要有太多模擬認知」。GUI 只提供一般資源操作與既有流程接線，不新增 T1／物理判斷、專用警告面板或 Run 狀態。一般錯誤沿通用契約傳遞，通用能力不足時回報缺口，不另建模擬機制。

### White_noise preset

2026-10-15，對「零均值、獨立 Gaussian＋單一 std_adc 幅度參數」的提案，使用者回答：「可以，下一步要做什麼？以及你有將討論與決策寫入discussion/adr嗎？」White_noise 不含量子演化，不對 pulse gain、frequency 或 device bias 產生物理響應。std_adc 是 demodulation 後每個離散 ADC sample 的 I、Q 標準差，單位為 ADC sample units，有限且非負；零值明確關閉 noise。I/Q、channels 與獨立樣本互相獨立。

對含 N 個 samples 的窗口，decimated 的每 quadrature sample 為 N(0,std_adc²)；integrated 回 sample sum，可直接抽等價的 N(0,N×std_adc²)。這些分布定義在 adapter rounding 前；int64 rounding、normalization 與 averaging 仍走共用 acquisition。Companion raw 從同一 decimated trace 求和，不另抽 noise，raw／averaged 共用資料。

此 preset 遵守共同 seed、round identity、重播與清理契約，不使用全域 RNG，不作任何失敗 fallback。不新增非零 mean、相關 noise 或物理模型；公開入口是 `experiment.simulation.white_noise(std_adc=1.0, seed=None, ...)`，回傳相同的具名環境 bundle。
使用者 2026-11-18 過目此條：「我大概看了一遍，基本上是没问题」，並說明這類規則「并不算是裁决，而算是建议」；它是 agent 的選擇，引用時視為僅供參考的先例。

### 舊 TLS 與 Notebook 遷移

2026-10-14，使用者裁決：「我不想留舊TLS機制，notebook可以相應的遷移，白雜訊mock也可以考慮移除，還有什麼是舊frontend」。舊 TLS 執行機制退役，Notebook 遷移到新環境，不保留 SimParams／SimEngine 相容層。舊模擬 frontend 是 Module 到 TLS/Bloch 的轉譯，不是 GUI 或正式 QICK 編譯器；可參考解碼知識，但不要求保留舊實作或內部 interface。

2026-10-16，對移除舊隱式白雜訊及雙模式 mock API、不留相容層的建議，使用者確認：「可以，請定稿spec與拆tickets，但不要實作，我會交給獨立agent實作」。移除舊隱式 noise acquisition 與 make_mock_soc／MockQickSoc 的雙模式公開契約，white_noise 只由新環境明確選用，不作失敗 fallback。這避免同時維護隱式模式與新的環境生命週期。

保留參數化 make_mock_soccfg 的離線設定／編譯能力，QICK adapter 仍歸 program。舊類別可重用的內部邏輯可移到新入口，但不保留舊雙模式 API。Framework fixtures 按被測 seam 使用合成 executor，不一律執行 FTF。只服務已刪邏輯的 tests 一併移除，不新增「舊內容不存在」的斷言。

### 分工契約與模組邊界

2026-10-16，使用者要求：「我反而認為應該是先完成每個分工模塊的contract，然後各自內部平行開始，因為各自都是黑盒」。對六個契約與先定契約的流程，使用者回覆「確認」。

下列分工與 C1–C6 表中的 FTF 套件名稱為歷史路徑。現行 FTF 組裝與模型的 owner 見[演化與 ADC 數值工具](#演化與-adc-數值工具)。

依 [[0072]]，`core` 放無狀態型別，`simulate` 不 import `program`，`experiment.ftf` 負責組合與單位換算。依賴方向由 C8 分層、C9 無循環、C12 穩定工具不依賴有狀態能力模組保護。一般 program 只依賴公開 mixin 入口，由 `program-simulation-entry` contract 限制，不繞過入口操作 frontend 或引擎。

| 契約 | 生產者 | 消費者與邊界 |
| --- | --- | --- |
| C1 模板請求 | `program.v2.simulation` | `experiment.ftf` 消費 `simulate.boundary` 的模板請求，不把 Module 物件交給數值引擎。 |
| C2 round 結果 | `experiment.ftf` | 顯式組合演化、population 轉換與 ADC 的正規化工具，再產生 round 結果。program mixin 消費 `simulate.boundary` 的統計或訊號結果，負責 QICK buffer 轉換。 |
| C3 引擎 API | `simulate.evolution` | `experiment.ftf` 呼叫演化入口，消費 readout 起點的量子態與路徑診斷。每次 evolve 回報最終 rows 的最大 trace 誤差，空輸入為零；只報告，不修正或套用 ADC 容差。 |
| C4 模型 | `simulate.ftf` | `simulate.evolution` 消費模型與 secular 形式，不讀 YAML 或裝置。 |
| C5 kernel | `simulate.evolution` 內部的 dispatch、排程與各 kernel | 依 [[0078]]，dispatch 擁有候選順序、builder、frame 與 chain；kernel 擁有數值 build、apply 與 certificate。Table-building guards 透過 `guard_prepared` 交還 acceptance 與 model-only payload，dispatch 將 Floquet admission 合併成 family `RowPlan`。排程以 `ApplyContext` 原樣傳給 apply，不重做分類。Plan、input-bound payload 與 model-only shared preparations 都只活在一次 evolve。這是內部接縫，不是跨 package API。完整契約與數值 owner 見 [evolution README](../../../lib/zcu_tools/simulate/evolution/README.md)。 |
| C6 readout 與統計 | `simulate.adc` | 擁有 1e-6 probability 容差及 `normalize_populations`。FTF 在 population 轉換後顯式呼叫一次：先驗證 finite、row sum 落在 float64 閉區間 [1−1e-6, 1+1e-6]、負值不低於 −1e-6，再將容差內負值歸零並逐 row 除總和。超界以 ValueError 回報拒絕 row 數，不回傳部分結果。sampling 只驗證非負值與相同 trace 容差，不做修補。FTF 消費條件響應與抽樣工具，組合成 C2 結果。 |

### Secular 形式由模型提供

2026-10-16，對模型直接提供 secular 形式、模型不提供就 fast fail 的方案，使用者選擇「2A」。

模型以 `SecularModel` 提供 directional rates、pairwise pure dephasing 與 H0 eigenbasis。引擎的共用 secular 代數由這些資料建立 population generator Q 與 coherence 衰減 Γ，不從 collapse operators 反推 secular 結構。模型未提供時，在進入點報錯，不保留驗證失敗後退回另一條演化路徑的分支。

### 快速分段算法是預設數值方法

2026-10-16，對快速算法直接取代模擬環境預設數值方法的提議，使用者回覆：「同意，這個task就是來優化算法的」。

模擬環境預設使用快速分段算法，不保留另一條精確演化路徑。分段引擎內部依條件選用解析解、近似或積分 kernel，不由呼叫端維護快速／精確雙模式。嚴格 reference 用於開發驗證，不是另一個 runtime backend。

## 交付狀態與限制

- Program 提供具名環境 binding、compiled timeline 與 request／signal 契約。全部實驗使用 TimelineProgramV2，模擬取數使用 compiled frontend。舊 Module-tree simulation frontend 與 legacy program／module lifecycle 均已移除。指令效果的 admission 見上節。FTF startup 腳本先建 entry／point，再組裝環境，透過一般 facets 安裝 SoC、逐一 register drivers，留給使用者從 New Tab 開實驗。GUI 不載入 environment，也不持有模擬啟動模式。
- Simulators 組合環境，在 acquire 完成後發布啟用的 debug capture。Evolution 的共用 writer 寫 Engine 輸入和實際選路；FTF 與 single-fluxonium 另外提供該次 acquire 的設定和 round metadata。
- Single、six、FTF 提供中途 projective readout、同 shot herald／終端關聯與部分 ADC 觀測。Rank-1 DC 投影及 CTMC 不回饋是模型近似，不代表正式規模數值驗收或 production 認證。
- Evolution 提供預設快速分段算法及有界 routing facts。數值 preparation 只活在一次 evolve，見 [[0078]]。離線 Intel OpenCL 建表、U 表、持久 exact records 及建庫入口已刪除。Routing 預算不是 process RAM 上限。
- 舊 TLS、隱式白雜訊及雙模式 mock API 已移除，Notebook 使用新環境。沒有相容層。參數化 make_mock_soccfg 仍支援離線編譯。

I/Q-only 練習在原版本已跑通 F1、F2，conditional Ramsey 只取得一點。驗收採「能跑起來」，不代表全 16 點完成或原精度達標。歷史正式 workload 的完整 acquire 成本為 cold 平均 2.864 秒／point、warm direct-record 平均 0.457 秒／point，不能稱平均 1 秒已達標。這些數字不能代表現行分段引擎。

FTF 使用分段引擎與 guarded ADC sums。科學精度與效能的驗收對應當次測試使用的版本。

固定 original basis 的內部自洽驗證與跨 basis population 比較仍保留。跨 basis phase／complex 偏差照實保留，不作通過條件。模擬的絕對頻率與相位有 MHz 級 basis 偏差，不適合對照外部能譜或硬體絕對值。這些限制不改變既定物理模型，也不構成 runtime 收斂認證。
