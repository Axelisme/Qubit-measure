---
status: accepted
---

# 0078 — Evolution 的公開邊界與選路

Evolution 對外接收數值模型、時間線、初態與誤差預算，回傳讀出起點的量子態與路徑診斷。環境決定控制的物理語意，`simulate.routing` 決定怎麼算，`simulate.evolution.Engine` 提供執行資源。

## 黑盒邊界是 simulate.evolution

**規則。** 呼叫端從 `simulate.evolution` 取得模型、時間線、執行資源和診斷型別，經 `simulate.routing` 選路與演化。Kernel、dispatcher、scheduler 和 cache 都不是擴充介面。呼叫端不能用 callback 改寫生成物：改寫後不能沿用原 guard 的判定。公開入口也不收候選偏好順序。環境可明示候選白名單、指定個別段落的 family，並管理自行保存的結果。`Engine` 不接受選路指令。選路控制只在數值呼叫傳入，不寫進物理 YAML、實驗 cfg、`AcquireRequest` 或 program binding。

`routing.inspect_dispatch` 用相同的分類、guard 與整批估價檢查路由，不接受逐段 `routes`，不推進 density。它仍可能運行 guard 探針。仍需執行時狀態的列不能當成已選定。若準備期間填入模型快取或登記 shift，那是 `ModelSource` 的責任，不是選路重用。[Evolution 的入口](../../lib/zcu_tools/simulate/evolution/README.md#public-entry-points)有逐段指令用法，[Dispatch inspection](../../lib/zcu_tools/simulate/evolution/README.md#dispatch-inspection)有查詢欄位與成本單位，[WorkPlan 與快取](../../lib/zcu_tools/simulate/evolution/README.md#workplan-and-cache-ownership)有重用條件。

演化不內建讀出，不必揭露積分步給 ADC。Density 到 I/Q 的環境交接見 [ADR-0094〈固定訊號契約與重現〉](0094-simulation-readout.md#固定訊號契約與重現)。

**依據。** 使用者 2026-10-15 裁定把演化與 ADC 做成環境作者分別使用的工具（當時的模擬環境草稿，Git `f81847e65`）。使用者 2026-10-18 裁定公開黑盒；2026-11-12 與 11-16 的選路診斷裁定見 Git `a95315c32`、`2c59fcdec`、`0a81af3c7`。為何查詢與演化分開驗，見[當時的分層取捨](../discussions/2026-11-15-simulator-test-measurement-layering.md)；現行測法見 [ADR-0096 的分層驗證](0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)。使用者 2026-12-03、12-06 裁定顯式選路與呼叫端的壽命控制。

## 環境掌握語意，routing helper 提供預設選路

**規則。** 環境用接線、波形與物理量組裝數值批次，必要時接手個別段落的選路。共用判斷只有在數個環境都需要，且能用中性數值表達時才移入 `simulate.routing`。中性呼叫端也需要預設選路，因此不把它放在 `simulators`。引擎與共用 helper 不猜硬體架構；選路、精度與維度也不依實驗名、脈衝名或推測的實驗類型切換。同一實驗可能用不同接線和波形完成。模擬參數不由哪些上層入口提供，見 [ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)。按物理輸入或直接比對數值選路、截斷維度仍可用。場景的誤差預算由誰設定，以及如何用於驗證，見 [ADR-0096〈歷史控制與精度驗收〉](0096-simulation-validation.md#歷史控制與精度驗收)。

**依據。** 使用者 2026-11-18、11-30、12-03 裁定。[FTF 動態維度的預算與門檻](../discussions/2026-11-18-ftf-dynamic-dimension.md#預算與落地門檻)用不同接線做 CZ 的例子說明為何不能猜實驗種類。

## 內部允許實質耦合，dispatch 擁有決策知識

**規則。** Dispatch 先用全批輸入安排候選順序、成本與共用準備，並持有 family 內 builder、frame 和 chain 的選擇。Kernel 擁有數值證明和播放，不自行選 family。Dispatch 可直接讀 kernel 的數值中間結果；若只留宣告，選路會缺少品質或工作量的資訊，或得重算。不為了藏起這些資料另加 Protocol、registry 或通用宣告。Scheduler 不解讀數值計畫，原樣交給 apply；計畫不在 kernel 內跨次保存，也不承諾換 kernel 時 dispatch 不必改。見 [Row plans and the kernel seam](../../lib/zcu_tools/simulate/evolution/README.md#row-plans-and-the-kernel-seam)。日後若再設計 planner，須另定資料壽命和重用條件（Git `15f1ba46a` 的 ADR-0078〈取捨〉）。

雙音預設選路由 dispatch 在建 `floquet` 的 Stark frame 前，用整批資料與可用的 `dop853` 比價，價差不大時優先走直接積分。這項預篩不改精度 guard、候選白名單或逐段指定的選路；有些精度檢查仍須先建 frame。實際狀態檢查不向原先已放行的列加價，也不改初排順序。冷準備成本怎麼攤、何時加安全邊際，見 [Kernel 選路圖](../../lib/zcu_tools/simulate/evolution/kernels/README.md#選路圖)；逐列檢查與共用 kick 怎麼算，見 [雙音 Floquet 放行](../../lib/zcu_tools/simulate/evolution/kernels/README.md#雙音-floquet)。

預設選路可先付一筆有上限、不隨工作量增加的試算成本，換慢場景大幅加速，不必為這筆成本再做預估。Sampled multitone RWA 探針拒收的場景，若端到端耗時超過同場景 main 基準的 1.2 倍，交使用者決定。這是該次裁定的回報線，不是其他選路的通用上限。本文沒有記通用的試算秒數或攤提單位。

**依據。** 使用者 2026-10-18 裁定內部可直接共用數值資訊。使用者 2026-11-18 裁定可用快場景的小幅變慢換慢場景的大幅加速，1.2 倍的回報線見 [sampled multitone RWA 的放行依據](../discussions/2026-11-18-sampled-multitone-rwa-admission.md)。使用者 2026-12-16 裁定雙音預設選路只做建 frame 前的成本預篩，不用成本報價代替建 frame 後的精度檢查。

## 前置條件、guard 與數值失敗

**規則。** 無效輸入或選路指令在入口拒絕。算法前置條件不符時排除候選。精度 guard 用判斷時能取得的資料：已知輸入在 dispatch 檢查；需要段首 density 時，apply 在播放前用該段的實際狀態檢查。只有尚未演化的結構化精度拒絕才可重選。Scheduler 維持全批的候選順序，用原狀態沿剩餘候選再選一次，不動其他列。

若沒有候選通過精度檢查，演化採最早實際試過且能執行的精度拒絕候選，記錄並警告；查詢不採用這項退路。明示略過 guard 仍檢查前置條件，段落只記為未檢查，不記為通過或拒絕。建構或播放的數值失敗直接傳出；已完成但超過精度預算的結果只報超標，不重播。[Evolution 的公開入口](../../lib/zcu_tools/simulate/evolution/README.md#public-entry-points)有逐段診斷，[失敗與生命週期](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)有無候選錯誤及重用行為，[選路流程](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)有重選順序。[Floquet 狀態檢查](../discussions/2026-12-13-floquet-state-bound.md)是待狀態放行的誤差界個案，不拘束其他 kernel。

`multitone_gate` 比價選中就建構及使用，不再因精度退回 `dop853`。這個例外不及於其他 family guard、sampled `multitone_rwa` 抽查或動態維度 pilot。數值失敗照常回報。

**依據。** 使用者 2026-11-19 只對 `multitone_gate` 裁定不因精度退回，以免付了建構成本再重跑（Git `7043877d5`）。使用者 2026-12-03 裁定精度拒絕的退路與失敗分界，12-13 裁定以實際段首狀態完成檢查與必要的重選。直接回報數值失敗可保留本次選路真正出錯的位置；對仍能執行的段落，精度拒絕不必變成無結果。

## 數值決策只依賴不隨時鐘起點改變的量

**規則。** 同一條物理脈衝改用不同時間原點時，dispatch 和 kernel 不得因座標記帳而改變步長、凍結區塊長度、選路或 guard。換時鐘起點不改變每個物理時刻的 Hamiltonian，也不應改變其數值近似方式。例如成形單音採用譜範數 ‖X − iY‖₂，因為共同相位旋轉不改變它；不取隨旋轉而變的 max(‖X‖₂, ‖Y‖₂)。目前只有成形單音採用這組界。折疊後同載頻線的相位取樣方式和插值限制，見 [Kernel README〈成形單音〉](../../lib/zcu_tools/simulate/evolution/kernels/README.md#成形單音)。

**依據。** 使用者 2026-11-30、2026-12-02 裁定成形單音的共用強度。使用者 2026-12-17 裁定將同一原則用於 `single_tone_gate` 的對角項 guard 與分段估計。見[成形單音的時間原點不變性](../discussions/2026-12-17-shaped-single-tone-origin-invariance.md)。

## Evolution 輸出合法 density

**規則。** `routing.evolve` 回傳的 density 必須符合 continuation 的 Hermitian、trace 與最小特徵值條件。Evolution 必須在當次呼叫的預算內把不合法的 density 修回合法；最大元素絕對改動超出預算就報數值失敗。不改選路，也不放寬 continuation 容差。對獨立解是否夠準，與 density 能否作下段輸入是兩件事。ADC 只管理自己的 population 容差，不替 Evolution 修 density。

**依據。** 使用者 2026-11-19 裁定。[不合法但仍在參考精度內的實例及投影成本](../discussions/2026-11-19-evolution-valid-density.md)說明為何只報 trace 不夠。[Evolution 的合法性界線](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)列出容差和失敗形式。

## 算法內聚，共用數值有單一 owner

**規則。** 各 kernel 持有自己的算法，共用數值放在單一 owner，不借另一個 kernel class 的方法。環境提供 `SecularModel` 的能量基底、方向率、純退相干與共同浴群組，不直接呼叫 bath owner。缺必要的模型資料就拒絕，不從完整跳躍矩陣反推 secular 結構。`simulate.evolution.kernels._secular` 的 `SecularBathMap` 為已遷移的 kernel 與 guard 提供共用布居與相干數值；同浴近頻躍遷的分組不改布居率，但保留逐線分跳會丟失的相干轉移。獨立參考解從數值模型重建共同跳躍，不呼叫 runtime bath owner；ADC 讀出仍用總率。

共用浴不要求共用傳播算法。需要耗散的 guard 與播放從同一 owner 取浴數值。各 family 負責將浴帶到自己的傳播座標，不因驅動的裁剪範圍刪掉浴需要的相干。各族的取法見 [Kernel 的算法 owner](../../lib/zcu_tools/simulate/evolution/kernels/README.md#算法-owner)。

`ModelSource` 也可提供完整 collapse operators。支援這項輸入的求解器在求解座標對每個矩陣整體計算 dissipator，不能拆成方向率。完整矩陣支援的 flux、drive 與執行裝置條件見 [Kernel 的算法 owner](../../lib/zcu_tools/simulate/evolution/kernels/README.md#算法-owner)。其他候選的 guard 不放寬，也不因 FTF 或 Fock 的模型組合增加第二套 API。其他共用數值模組見 [Algorithm ownership and reuse](../../lib/zcu_tools/simulate/evolution/README.md#algorithm-ownership-and-reuse)。共用數值不改變跨 package 的依賴方向，見 [ADR-0072 的跨 package 匯入檢查](0072-module-boundaries.md#可執行投影)。公開入口仍由介面與 caller review 維持。

**依據。** 使用者 2026-10-16 裁定模型提供 secular 形式，10-18 裁定算法內聚，11-22 裁定[完整 collapse operators](../discussions/2026-11-23-evolution-full-collapse-operators.md)，11-30、12-06 裁定[共同浴相干轉移與分批遷移](../discussions/2026-12-06-secular-coherence-transfer.md)。使用者 2026-12-15 裁定雙音接上共用浴，保留 Fourier 傳播、狀態放行與拒後重選。既有 Fourier 浴已能表示相干轉移，不必重做傳播。

## 損耗漂移下的結構與 preparation lifetime

**規則。** 有損耗漂移時，每次 acquire 只取一份有效損耗，該次的點和輪共用。損耗無關的結構、可重用的完整 preparation 由呼叫端管理。Rates、傳播結果和完整 preparation 不跨不同損耗重用。四個環境的單音 gate 與常數雙音 RWA 都只按本次 evolve 的同鍵用量攤提建構成本。準備不跨 evolve 保留，計入過去的用量會低估重建成本。呼叫端以完整輸入身分[核對重用條件](../../lib/zcu_tools/simulate/evolution/README.md#evolve-local-preparations-and-caller-reuse)。`Engine` 不持有跨 evolve 的數值 preparation 或 exact result。只在 acquire 之間可能命中，不足以證明值得保留快取。

同次 acquire 可跨點、讀出與事件借用確定性資料。輸入不相同時，須由該數值的 owner 依本身的精度契約證明等價；沒有一套通用的近似鍵。確定性數值預設由 owner 設容量上限，最遲在該次 acquire 結束時退役。抽樣結果、RNG 和 noise 不共用。這個退役期限不適用於呼叫端持有的完整 preparation。FTF 可在一次完整 preparation 內借給 Evolution 探針證明 memo；不因此借用 density 或免除每次選路。見 [探針 memo 的取捨](../discussions/2026-11-23-ftf-rwa-probe-memo.md)、[Evolution 的 preparation 所有權](../../lib/zcu_tools/simulate/evolution/README.md#workplan-and-cache-ownership)。環境的 loss snapshot 見 [ADR-0097〈每輪輸入〉](0097-simulation-environment.md#每輪輸入)；模組的重建與退役方式見 [FTF 漂移時整份 preparation 重建](../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)及 [single 保留損耗無關結構](../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#reuse-and-lifetime)。

**跨程序重用。** 高成本的純數值須逐項核准，才能跨 acquire、環境與程序留存。數值 owner 要定義完整精確的輸入、版本、容量與重建契約，並以重建耗時與完整 Run 證明收益。各層各自管理容量，不互借記憶體額度。[共用磁碟快取](../../lib/zcu_tools/simulate/README.md#確定性數值的磁碟快取)負責內容完整性、原子發佈、閒置清理與淘汰，不判斷兩組物理輸入是否等價。

**直接建表例外。** 使用者 2026-12-24 裁定，固定損耗的 FTF 在同一環境內可以跨 acquire 保留直接建出的 `shaped_sambe` 週期表和誤差估計。只改讀出長度時，控制段可有相同的建表輸入。Evolution 依[建表條件](../../lib/zcu_tools/simulate/evolution/kernels/README.md#workplan-與準備壽命)判等，仍逐列檢查適用性與誤差。環境按[共享軟上限](../../lib/zcu_tools/simulators/README.md#preparation-cache)分配 ADC 事件表之後的餘額。這不延長 Engine 的壽命，也不擴大磁碟留存。

**ADC 例外。** [Integrated raw](0094-simulation-readout.md#integrated-raw) 的不可變事件表可在同一環境的記憶體內跨 acquire 留存。環境用[準備和光子躍遷表剩下的額度](../../lib/zcu_tools/simulators/README.md#preparation-cache)存放事件表，前兩者增長時先淘汰事件表。固定損耗的 FTF 另可保留 ADC 驅動耦合解與安全遮罩，與週期表共用事件表之後的餘額。適用範圍與依據見 [ADR-0094〈Integrated raw〉](0094-simulation-readout.md#integrated-raw)。兩種重用都不延長 Engine 或當批工作區的壽命。

**MIST 例外。** FTF、Single（含 Integer）和 Six 可在同一環境的記憶體內跨 acquire 保留[光子躍遷表](../../lib/zcu_tools/simulate/README.md#光子躍遷表)，關閉環境就清空。`zcu_tools.simulate` 擁有表與鍵，並判定兩個光子模型是否等價；環境只在準備之後分配[剩餘額度](../../lib/zcu_tools/simulators/README.md#preparation-cache)。鍵含光子模型的全部輸入，逐位元相同才命中，因此 DC 或損耗改變時不必清表。表按讀出需要延長，不設固定分級。建表與延長固定用一個 BLAS 執行緒，結果不得隨先前查過的內容、延長次序或執行緒設定改變。只有固定損耗的 FTF 獲准保留磁碟副本。漂移中的損耗幾乎不會重複，存檔只會擠掉其他資料，所以不讀寫。這項例外不延長 density、抽樣結果、RNG 或 noise 的共用期限。

**依據。** 使用者 2026-10-27 裁定支援損耗漂移並移除用不到的快取；FTF 的重建策略為同日 advisor 代裁，使用者未覆核（Git `257e8cc3a`）。使用者 2026-11-23 裁定暫存單次 preparation 的探針證明，2026-12-15 裁定確定性共用不限 ADC。使用者 2026-12-23 裁定估價只計本次 evolve，取消 2026-12-17 要求選路紀錄與準備一起保存的規定。使用者 2026-12-18 核准 FTF 光子躍遷表的環境級保留例外，2026-12-19 裁定磁碟重用逐項核准，首例只限固定損耗的 FTF MIST 表。使用者 2026-12-23 裁定四個環境共用光子表快取、按位元組計入環境額度，以按需延長取代固定分級，並固定用一個 BLAS 執行緒建表。

## 執行裝置與取消

**規則。** 模擬器的數值算法和執行機制不依賴單一 OS 的設定，支援目標是 Windows 和 Linux，不包含 macOS。當時的 OpenCL 實測在 Linux，不能當作 Windows 的驗收。Evolution 的 GPU 是 `dop853` 的可選執行裝置，不是新 family。自動模式按成本選 CPU 或 OpenCL；無可用裝置或套件時，沿用 CPU 路徑且結果逐位不變。明示 GPU 但不可用，或 GPU 執行中出錯時，直接報錯。裝置偵測、固定 CPU 比對與安裝見 [GPU backend](../../lib/zcu_tools/simulate/evolution/README.md#gpu-backend)。

Engine 在規劃批次、WorkPlan 與播放的合作式檢查點讀呼叫端的唯讀取消查詢，取消回報 `simulate.boundary.Cancelled`。具體放點見 [Evolution 的取消行為](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)。整次取數的停止目標由 [ADR-0097〈FTF Stop 用合作式檢查點，設計上 5 秒內〉](0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)定義，不是 Engine 的延遲上限。

**依據。** 使用者 2026-11-18 裁定[平台、可選 GPU 與執行裝置](../discussions/2026-11-18-ftf-gpu-dop853-backend.md)。使用者 2026-11-21 裁定[合作式 Stop](../discussions/2026-11-21-ftf-stop-checkpoints.md)；Engine 放點由 designer 代裁，使用者未覆核。

## 演化改動的准入

**規則。** 新物理機制、改變支援範圍或放寬驗收，依 [ADR-0086〈變更流程與先例〉](0086-simulator-charter.md#變更流程與先例)裁定。提議刪掉或收窄快速算法時，先交代誤差或變慢的原因及能否修。已知失準先試修；修不好的範圍才永久收窄 guard。修法時程不明時可先收窄，修好再放回；不要為了保留速度放過已知失準的輸入。純效能替換怎麼放行、對照與補驗，見 [ADR-0096〈先求效率，正確性事後補〉](0096-simulation-validation.md#先求效率正確性事後補)。這是變更流程，不是 runtime 的分支。

**依據。** 使用者 2026-11-14 裁定[當時已知失準的過渡個案](../discussions/2026-11-14-sampled-multitone-interim.md)。

## 相關決策

- 讀出的[投影](0094-simulation-readout.md#projective-chain)、[Program 的 raw 介面與 ADC plan 壽命](0094-simulation-readout.md#integrated-raw)、[ADC 裝置時間配對](0094-simulation-readout.md#adc-plan)由 ADR-0094 定義。

- 開發驗證見 ADR-0096：[凍結輸入](0096-simulation-validation.md#凍結數值輸入與參考解交接)、[分層量測](0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)、[場景庫](0096-simulation-validation.md#場景庫)、[速度](0096-simulation-validation.md#模擬器速度目標)、[精度](0096-simulation-validation.md#歷史控制與精度驗收)及 [family 去留](0096-simulation-validation.md#family-去留合格只比耗時)。

- 合法參數、頻率與支援範圍見 [ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)；以新證據變更准入見 [ADR-0086〈變更流程與先例〉](0086-simulator-charter.md#變更流程與先例)。

- FTF Stop、telemetry、capture 與重現所需資料，見 [ADR-0097〈FTF Stop 用合作式檢查點，設計上 5 秒內〉](0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)及 [ADR-0097〈Debug 接線〉](0097-simulation-environment.md#debug-接線)。私人 replay 不構成對外契約，見[移除理由](../discussions/2026-11-18-remove-private-replay.md)。

- `t6` 的現行 Direct 路徑見 [Evolution README](../../lib/zcu_tools/simulate/evolution/README.md#t6-只保留-direct)；去掉 channel 的原因見[重用次數的量測](../discussions/2026-11-15-t6-channel-removal.md#問題在重用不在精度)。
