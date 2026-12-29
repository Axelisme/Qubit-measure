---
status: accepted
date: 2026-10-29
---

# 0083 — Program 發射與 timeline 編譯

手寫 Program 與 builder 產物共用資源宣告、發射、時序證明和編譯紀錄。[從 module 到具名 timeline 的討論](../discussions/2026-10-29-module-to-macro.md)記原型、階段選擇與驗收基準；本文只定義現行路徑。

## Program 基底與 module owner

**規則。** Module 宣告所需資源，不是 QICK Macro。`TimelineProgramV2` 按 module 的物件身分持有宣告結果；同一個 module 可以在不同 Program 宣告，不把跨 Program 的狀態存進 module。每次 `emit` 建自己的 emission，時間和 tag 都屬於這次發射。原生操作及 module lowering 共用同一套 IR 與優化條件，不按來源另走一條路。這保留接近原生 QICK 的作者入口，也讓重用 module 不會混用宣告與發射狀態。

手寫 `declare`／`emit` 與 resource collision 見 [Program V2〈建構與資源〉](../../lib/zcu_tools/program/v2/README.md#建構與資源)，設定覆寫見 [module 的 constructor overrides](../../lib/zcu_tools/program/v2/modules/README.md#constructor-overrides)。實驗全面使用 Timeline Program，不保留舊 modular program 或用 control module 表示控制流。

**依據。** 使用者 2026-10-29 裁定分開宣告和發射，見[作者入口的取捨](../discussions/2026-10-29-module-to-macro.md#module-身分與作者入口)。使用者 2026-10-30 裁定 Program 持有宣告結果、數值覆寫用建構子，2026-10-31 裁定 generator 與 ADC 的重複宣告沿用原生 QICK，不另做一致性檢查。其餘 module owner 細節是 designer 代裁；route 保護與 register 的局部檢查是 10-31 代裁，使用者未覆核。使用者 2026-11-01 裁定全面使用 Timeline Program，見[接替裁定](../discussions/2026-10-29-module-to-macro.md#接替裁定與依據)。早期寫法不代表現行規則。

## Builder 與 Schedule 的職責

**規則。** `TimelineBuilder` 記錄操作，由作者明確 `build()` 成 Program；不管理取數生命週期，也不接 SoC。`Schedule` 管理 scope 的生命週期，以及與它相關的 host 迴圈、停止和進度條。它不認識 Program，也不決定結果的軸或寫入位置。`SignalBuffer` 是附即時更新通知的陣列，不知道取數是覆寫還是累加，也不認識 `Schedule`。實驗作者用掃描索引指定寫入位置，迴圈順序和資料軸因此可以不同。

實驗層的 `run_acquire*` 函式拿已建好的 Program 和一個 `Schedule` 或 step，負責重試、停止與跨次累加。除了回傳逐發資料的 `run_acquire_shots`，它們也逐輪寫入作者以 `out=` 指定的範圍。Program 的 `acquire*` 取數並回傳，不決定實驗政策。手寫 Program 和 builder 產物交給同一組函式，不必各寫取數入口。作者要自訂取數時另寫函式，不必改 `Schedule`。

[Program V2〈建構與資源〉](../../lib/zcu_tools/program/v2/README.md#建構與資源)說明哪些選項交給 Program；[取數 runtime](../../lib/zcu_tools/experiment/v2/runtime/README.md)說明 `run_acquire*`、`RunOptions` 及 cfg 交接。Program 如何註冊遮罩來源，以及取數端如何消費遮罩，見 [ADR-0093〈Herald reset 與逐 shot 遮罩〉](0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)。

**依據。** 使用者 2026-10-30 裁定 builder 和 Schedule 解耦、build 不需要 context manager、取數介面先收 Program；2026-11-01 將 Schedule 不持有 cfg 納入遷移。使用者 2026-12-27 裁定取數入口從 Schedule 的方法改為接受 Schedule 的函式，Schedule 不應認識 Program。使用者 2026-12-30 裁定 Schedule 不管資料維度、buffer 只提供有即時更新的陣列操作、累加由取數函式負責。先前由迴圈巢狀推導陣列索引，外層每重掃一輪就多出一個資料軸，各實驗得自行合併輪次。只讓 `scan` 增加維度仍由 Schedule 決定資料形狀，因此未採用。

### Round 在取數端歸約

已完成 rounds 如何歸約，以及何時可以保留逐輪資料，由 [ADR-0093](0093-acquisition-reduction-and-masks.md#round-在取數端歸約)〈Round 在取數端歸約〉定義。RB 各實驗的加總與平均例子見[取數歸約的討論](../discussions/2026-11-20-rb-round-reduction-and-fit-quality.md)。

## 首發等待屬於 Program

**規則。** Lab 實驗 cfg 與 Form 不提供 `initial_delay`，也不從 `relax_delay` 或其他 cfg 推導。一般實驗用 builder 預設值；明確不需要等第一發的實驗在自己的取數程式內寫死零，不增加 cfg 欄位。移除公開欄位不應順便改變使用原預設的量測時序，外部儀器 settle 和序列內等待也不受影響。改發與發之間的等待不應改到第一發。移除持久欄位的版號與舊檔讀法見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。[Program V2〈建構與資源〉](../../lib/zcu_tools/program/v2/README.md#建構與資源)記預設值與單位。

**依據。** 使用者 2026-12-04 裁定，見[首發等待與 relax 分開的理由](../discussions/2026-12-04-lab-first-shot-wait.md)。

## 查表掃描與 QICK 協定

**規則。** 查表與線性掃描都用 QICK 頂層 loop，在同一迴圈收尾更新。Table 參數沿 QICK 的轉換協定，各點的硬體字必須與該點獨立編為純量相同。不為 generator 或 readout 建第二套編碼管線。[查表掃描](../../lib/zcu_tools/program/v2/README.md#查表掃描)記表值、算術、現有 consumer 的限制與硬體字比較方法。

**依據。** 使用者 2026-11-02 裁定查表掃描沿用線性掃描的使用方式及 QICK 協定；型別和 native 時間來源的細節為 designer 同日代裁，使用者未覆核。

## 每次發射的編譯結果與 QICK 接合

**規則。** 作者可以重用一個 macro，Program 按每次發射保存排程與查詢結果。排程決定事件在哪一刻發生，資源配置決定指令如何讀到這個值。QICK 接合處負責把結果交給原生編譯流程，也負責保留時間查詢、ADC 計數和共用編譯紀錄。時間運算和配置策略不依賴 QICK 把結果存在哪個欄位、何時初始化該欄位。作者不需為不同的儲存方式改寫 Program 或 Module。

接合處不得先用替代時間執行原生排程，再把結果改回來。後續操作可能已經讀過替代值。例如三個掃描點的起點是 20、31、47 cycles，第一點的脈衝長 410 cycles。若先交給 QICK 最晚起點 47，後續原生 auto 可能在 457 播放，而不是 430。上界可用於證明，不能冒充實際落點或查詢結果。

接合處只接管已知語意的操作。自訂 Pulse 可能在播放後寫入波形記憶體。把它重建成普通 Pulse，即使第一個脈衝完全相同，下一次播放也可能不同。自訂 macro 的效果、作者查到的時間、每發讀取數與模擬所需的結構標記都屬於編譯契約。

**依據。** 使用者 2026-12-21 裁定集中 QICK 接合責任，並將作者與原生擴展可觀察的行為列入驗收。若 QICK 只改變時間紀錄的存放方式，維護者應只需調整接合處，不必改寫排程或 register 共用規則。

## Timeline 只存結尾，與 reference 分開

**規則。** 具名 timeline 保存相對 QICK `ref_time` 的結尾，與硬體 channel 無關。`default` 是普通 timeline。Emission 用所選結尾安排事件，再用實際 lowering 的結果更新結尾，不用 module 的 nominal duration 重建時序。`timeline_inc` 只加結尾；`delay_by_timeline` 按各點真值推進 reference，所有結尾扣除實際推進量，最小為零。除了 shot 收尾，只有作者明寫推進才改 reference。

Readout 的作者 timeline 只跟 generator waveform 和前後延遲；ADC 視窗留在實體 ADC 的結尾，供同 ADC 重疊檢查和 shot 收尾使用。這讓下一個 pulse 不必為了等待上一個 ADC 視窗而延後。換一條 timeline 也不能略過實體重疊檢查。[Program V2〈放置事件與推進 reference〉](../../lib/zcu_tools/program/v2/README.md#放置事件與推進-reference)記具體放置規則與例外；[readout 設定](../../lib/zcu_tools/program/v2/modules/README.md#readout-configuration)及 [`TwoPulseReset.lower` 與 `BathReset.lower`](../../lib/zcu_tools/program/v2/modules/reset.py)說明 module 發射中實際結尾和 nominal 時長的差別。

**依據。** 使用者 2026-10-29 選擇只存結尾、不綁 reference，見[時間模型比較](../discussions/2026-10-29-module-to-macro.md#timeline-模型不綁定參考時間只存結尾)。使用者 2026-10-30 至 10-31 裁定預設名 scope 和 timed API，2026-11-01 裁定 ADC 視窗不併回作者 timeline，2026-11-21 確認[讀出鏈間隔也遵守這項分工](../discussions/2026-11-21-chain-readout-spacing.md)。Timeline owner 與 lowering 細節是 2026-11-01 designer 代裁，使用者未覆核。

## Runtime end 與範圍證明

**規則。** Program 保存實際排程與證明資料。選事件落點、合流或同步要用各點真值，不能用範圍上界替代。證明資料從 producer 和實際 channel emission 取得，可用於排除重疊、檢查算術範圍和省略不必要的指令，不是第二套排程。作者提供的時間 register 可省略 `range_hint`；沒有可用上界時，未知段的 overlap 和 overflow 由作者負責，但已知來源仍用於證明，producer 仍須合法。已知的 ADC 視窗仍受各自的安全檢查。

同一個 loop 的查表時間在編譯期逐點算完，需要時把結果放在 DMEM。Register 比 DMEM 少得多，這樣做不會讓 register 用量隨中間結果增加。其他時間不自動配 DMEM：線性掃描維持起點加步長，不同 loop 的時間在板上比較，不把整個 sweep 建成逐點網格。作者顯式使用的表與 IR 的跳轉位址表不受此限。哪些掃描值要存、哪些可以共用，見 [Program V2〈掃描值的 register 與 DMEM〉](../../lib/zcu_tools/program/v2/sweep-storage.md)。[Timeline 取整](../../lib/zcu_tools/program/v2/README.md#timeline-取整)記 cycle、每次操作的取整與定點誤差。共用的證明模型和 s14 接線由 [Program 的時間證明](../../lib/zcu_tools/program/v2/README.md#時間證明與-shot-收尾)說明。

**依據。** 使用者 2026-10-31 裁定 hint 可選、每個操作各自量化、DMEM 應由作者明示使用（接受 IR 跳轉位址表），並要求通用的 s14 接線。使用者 2026-12-20 對查表掃描放寬 DMEM 的限制，並裁定同一個 loop 的結果一律在編譯期算，見[掃描值存放方式的比較](../discussions/2026-12-20-swept-value-storage.md)。現行[時間證明](../../lib/zcu_tools/program/v2/README.md#時間證明與-shot-收尾)說明 hint；[Runtime event time](../../lib/zcu_tools/program/README.md#runtime-event-time)說明 s14、事件基準與 author reference 的分工。使用者 2026-10-31 裁定定點換算在 500 µs 內不能早於物理結尾，最多晚 1 µs，並選擇 k=8。2026-11-01 確認相對容差；量化與容差公式見 [Timeline 取整](../../lib/zcu_tools/program/v2/README.md#timeline-取整)。實體 channel 記帳是 designer 2026-10-31 代裁。允許未知上界及保留已知來源，是 designer 2026-11-01 為實作選擇的做法，不是使用者裁定。使用者 2026-11-18 過目後仍定位為建議；可選 hint 則是前面的使用者裁定。`LoadValue` 的同圈定義、signed32 檢查及 lowering 的其他 11-01 代裁細節未經使用者覆核。

## 收尾 WAIT 與 slack 護欄

**規則。** Body 收尾由 Program 用 runtime maximum 同步 timelines；無有限上界的實際 ADC 結尾也在此消耗。Shot 外殼的 WAIT 則用編譯期常數覆蓋剩下的 ADC tail。Program 先從同一路徑的 tail 扣掉已消耗的時間，再取界，免得共同時間來源把 WAIT 放大。只有能證明實際 slack 超過 `relax_delay` 才拒絕；保守上界只供警告。[收尾證明](../../lib/zcu_tools/program/v2/README.md#時間證明與-shot-收尾)說明常數、警告與拒收的邊界。

**依據。** 使用者 2026-10-30 裁定 WAIT 可為常數但同步須看執行期時間，未知的 slack 不按上界拒絕。使用者 2026-11-01 確認無上界的 ADC 結尾按實際時間同步；相減後取界是同日 designer 代裁，使用者未覆核。

## Fork、join 與 Repeat 邊界

**規則。** `fork` 複製一條 timeline 的結尾；`join` 只取 target 與來源的最大結尾，不發射、不耗掉來源，也不推 reference。Branch 按 sweep index 選 case，未宣告的點是空 case。合流可取所有 case 的最大結尾或實際 case 的結尾；前者也不執行沒選到的 case。Repeat 逐輪累積結尾，入口與回邊不替作者同步；零圈不發射 body，Builder 仍在初始化時宣告 body 使用的 module，因為資源宣告與發射分開。兩種結構都以自己的 timeline 遮蔽外層預設，局部 fork 不會自動併回。迴圈或分支後可沿外部 timeline 的實際結尾發射，不必為了使用外部時間再同步。

[Program V2〈控制流與守衛〉](../../lib/zcu_tools/program/v2/README.md#控制流與守衛)說明名域、回邊證明與 register 次數的 hint；[Repeat 的 `RepeatLoweringEnter`](../../lib/zcu_tools/program/v2/_timeline_macros.py)記明寫同步時如何選取迴圈收尾的表示。

**依據。** 使用者 2026-10-29 裁定 fork 與 join 只處理結尾；2026-10-31 裁定空 case、分支合流、預設名遮蔽和不自動推 reference；[Program V2〈控制流與守衛〉](../../lib/zcu_tools/program/v2/README.md#控制流與守衛)說明現行分支規則。使用者 2026-11-01 裁定分支或迴圈後可直接在外部 timeline 發射；儲存重用與 lowering 是 designer 代裁，使用者未覆核。

**零圈規則的依據。** 使用者 2026-12-15 裁定，未找到既有使用者裁定時，以現行程式校正文檔。

### 往後跳轉與 label 合併

**規則。** `TimelineProgramV2` 在 `_body` 最外層提供 `cond_jump`、`jump` 與 `label`，builder 只錄製並轉交。只走往後的邊，迭代用 Repeat 或 sweep。Branch、Repeat 和作者 label 共用 `PathState` 的編譯快照，各自決定怎麼合流。Label 合併所有可到達的入邊，包括 fall-through；靜態結尾取逐點 max，執行期結尾的表示不同就報錯，不自動替作者同步或在每條邊寫 register。這樣未跳走的路徑不會被推進，迭代和巢狀情況也不必套用一般跳轉規則。

[Program V2〈控制流與守衛〉](../../lib/zcu_tools/program/v2/README.md#控制流與守衛)記條件 operand 和名域；[編譯器合流](../../lib/zcu_tools/program/v2/_timeline_jumps.py)記證明資料的合併。跳到 body 最後的作者 label 可提早結束本發，但 shot 外殼照常收尾。Raw ASM 不參與 timeline 記帳，讀取解析也不追跳轉邊；使用 `product_sums` 時，依[讀取解析範圍](../../lib/zcu_tools/program/v2/read_axes.py)放置共用 readout。未實作的迴圈跳出另見 [Continue／Break 草稿](draft/control-flow-completeness.md#迴圈的-continuebreak已設計不實作)。

**依據。** 使用者 2026-11-20 裁定通用往後跳轉，並覆核最外層範圍、合流、拒收與模擬的代裁，見[第一版的理由及覆核](../discussions/2026-11-20-timeline-forward-jumps.md)。

### 量測能力不抵可讀性成本時不加分支

**規則。** 新增的量測範圍不足以抵掉第二條編譯或取數路徑的閱讀成本時，保留一條路徑，超容量就報錯。Two-qubit RB 的 plain 和 heralded 版都在板上掃 depth，每個 seed、arm 編一支 Program，取數前全部編完。各深度沿自己的 recovery 路徑同步後共用讀取。若減少取點還放不下實際需要的深度，且增加量測範圍的收益足以維護另一條路徑，再評估分塊。

**依據。** 使用者 2026-11-20 裁定分塊的容量收益不足以抵消可讀性成本，見[板上 RB 比較](../discussions/2026-11-20-rb-depth-program.md)。

## 每發 ADC 讀取數

**規則。** Timeline compiler 以 QICK preprocess 的逐 ADC trigger 增量計算每發實體讀取數，原生和 module 發出的 trigger 共用記帳。每個 Branch 出口和作者 label 的全部可到達入邊必須逐 ADC 一樣多，不能靠後續 Branch 補讀。固定 Repeat 才可把 body 的讀取數乘以圈數。這讓 Program 交給 QICK 的 buffer 配置不依賴選到哪條路。Program 不因此改寫控制流。遮罩如何把實體讀取轉為邏輯輸入由 [ADR-0093〈Herald reset 與逐 shot 遮罩〉](0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)定義。

[Program V2〈每發讀取數〉](../../lib/zcu_tools/program/v2/README.md#每發讀取數)說明配置欄位、固定圈數與 `set_reads_per_shot` 驗證；raw ASM 不受編譯期記帳，模擬端仍核對實際讀取數。

**依據。** 使用者 2026-11-20 裁定逐 Branch 出口檢查，見[每發讀取數的比較](../discussions/2026-11-20-timeline-read-counts.md)；作者 label 的同一限制見[往後跳轉覆核](#往後跳轉與-label-合併)。

## 並行序列與 reference 守衛

**規則。** 並行序列由 Program 從同一 origin fork，各自 emit，再由作者 join 結尾。Program 不重排 children，不插 padding 或 rewind。Branch case 和並行 Reset 的 child 不能透過 owner 推 reference；守衛看動作會不會推進，不按 macro 名稱猜。否則一條序列的推進會改到同一 origin 上的其他序列。[Program V2〈控制流與守衛〉](../../lib/zcu_tools/program/v2/README.md#控制流與守衛)說明作用範圍及 raw ASM 的例外。

**依據。** 使用者 2026-10-31 裁定只留一套並行寫法。Fork／join lowering 與 reference 守衛是同日 designer 代裁，使用者未覆核。

## Compiled snapshot 與 simulation 入口

**規則。** IR compiler 在成功編譯後發布不可變的 `compiled_stream`，包含優化前的 logical instructions、labels 及有限的結構標記。編譯器擁有快照，不借用可變的 module graph 或 observer callback；模擬 frontend 消費快照，不管理編譯或重跑 `_body()`。`SimulationAcquireMixin` 只對 `SimulationSoc` 走唯一的 compiled request builder，由它把編譯紀錄和 SoC routes 轉成 detached numeric request。物理 backend 不解讀 Program。Backend 的支援判準見 [ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)。實機取數與 mixin 的依賴界線見 [ADR-0072〈真實 acquire 與模擬邊界〉](0072-module-boundaries.md#真實-acquire-與模擬邊界)。

同一個 Program 重複取數時，只要有效輸入都沒變，就共用一份不可變的解譯結果，只換取樣身分。有一項不同，或不能證明相同，就重新解譯。每個 Program 自持最近一份，只對當次編譯有效，重新編譯與編譯失敗都讓它失效。Program 身分不足以證明有效，因為作者能在兩次取數之間直接改波形、envelope 或宣告。環境不持有它，也不計入[環境的共享預算](../../lib/zcu_tools/simulators/README.md#preparation-cache)：不跨 Program 共用時，由環境持有不會多出重用機會。比對哪些輸入、何時丟棄，見[同一 Program 的重複取數](../../lib/zcu_tools/program/v2/simulation/README.md#同一-program-的重複取數)。

支援按指令效果而定，不按 macro 名稱或來源。Frontend 核對結構標記與指令，不從無標記跳轉猜控制流，也不提供舊 frontend fallback。Sweep 點各自執行；shot 內的非 sweep 迴圈維持指令順序，不把它展成 sweep 點。[IR 快照](../../lib/zcu_tools/program/v2/ir/README.md#pre-optimization-compile-snapshot)記標記、位址與重編譯；[compiled request builder](../../lib/zcu_tools/program/v2/simulation/README.md#compiled-request-builder)記 admission、lane、FIFO 和獨立 shot 的限制；request 的整數時基見 [ADR-0084〈時間契約〉](0084-simulation-integer-time-base.md#時間契約)。

SoC 只把當輪必要 raw 的取消查詢借給生產者，已完成輪的 getter 不帶該輪 Stop。SoC 在 raw 驗證和最後一次查詢通過後才入帳、發佈並前移輪次，避免中斷輪取代已完成輪。發佈後才看到 Stop 不回滾；模擬 mixin 回報中斷，`EarlyStopMixin` 擁有零輪判定。[模擬取數的 round 交付](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)記 raw 與統計的接縫，[SimulationSoc](../../lib/zcu_tools/program/v2/simulation/soc.py)記 QICK 入口與旗標的生命週期；[required raw 的討論](../discussions/2026-11-21-required-raw-stop-publication.md)說明為什麼不能只在 Program 補例外處理。FTF 的檢查點目標與 raw 物理取樣，分別見 [ADR-0097](0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)〈FTF Stop 用合作式檢查點，設計上 5 秒內〉與 [ADR-0094〈Projective chain〉](0094-simulation-readout.md#projective-chain)。

**依據。** 使用者 2026-10-29 裁定只留 compiled frontend 並按運算效果支援，2026-10-30 裁定獨立 shot、向量化 sweep 和有限 metadata。使用者 2026-11-20 覆核跳轉標記與 lane 行為。使用者 2026-11-21 裁定零輪中斷由 `EarlyStopMixin` 持有，2026-11-22 覆核 required raw 的取消及發佈順序。使用者 2026-12-23 裁定同一 Program 重用解譯結果的範圍、失效條件與持有者。

## 原生 QICK 與 repo 擴展共用編譯紀錄

**規則。** 原生 QICK 是擴展編譯資料流的子集，共用指令、labels、結構標記與 request builder。Mixin 可包裝原生方法留證，擴展 lowering 負責自己的標記。實際波形、sweep 值和時間取自 QICK 編譯結果，不從呼叫參數重建。這樣擴展不必複製編譯器，模擬也不用假定某類 module 才會產生某個物理效果。

**依據。** 使用者 2026-12-04 裁定，見[原生 QICK 模擬邊界](../discussions/2026-12-04-native-qick-simulation-boundary.md)。

## IR analysis 與驗收責任

**規則。** `program.v2.ir` 以編譯結果做唯讀時序分析。Program 公開連結後的 `timing_layout`，只標 body 邊界與 loop 座標，不代替指令定義的控制流。分析不從 module 的 nominal duration 或私有 macro 猜時序，也不是 WAIT 證明或硬體延遲的 oracle。驗收以獨立算出的預期事件及 body、shot 結尾為準，不以指令數、舊指令排法或逐位相同判定正確性。

[IR analysis 契約](../../lib/zcu_tools/program/v2/ir/README.md#compiled-timing-analysis)記時基、輸入與不支援的指令；[Compiled timing 驗收](../../lib/zcu_tools/program/v2/modules/README.md#compiled-timing-驗收)說明如何獨立檢查時序。

**依據。** 使用者 2026-10-29 裁定按預期行為驗收，見[驗收基準比較](../discussions/2026-10-29-module-to-macro.md#驗收基準改為預期行為)；Program 與 IR 的分工是 designer 2026-11-01 代裁，使用者未覆核。

## 依賴方向

[`.importlinter`](../../.importlinter) 的 C8 允許實驗依賴 Program，不允許 Program 反向依賴實驗；C9 禁止頂層 package 循環；C12 禁止穩定工具依賴 Program 等有狀態能力，C19 限制共用 core 對其他 package 的依賴。`program-simulation-entry` 禁止 Program 直接使用 compiled frontend 或 adapter 內部模組，只經模擬入口接合。通用依賴檢查的定位見 [ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)。
