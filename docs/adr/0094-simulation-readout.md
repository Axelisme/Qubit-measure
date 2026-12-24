---
status: accepted
---

# 0094 — 模擬讀出的投影、訊號與取樣

## Projective chain

**規則。** FTF、single、integer 和 six 在有 ADC trigger 的非末端讀出起點，以保留的 DC 能量本徵態作 rank-1 投影。Evolution 的 [`first_control_ns`](../../lib/zcu_tools/simulate/evolution/_control_onset.py) 判定每點第一個微波脈衝或磁通離開 DC 的時刻。交界採第一個控制或下一讀起點，取較早者。FTF、single 和 integer 也把第一個非零未觸發腔音起點列入比較。環境從交界演化到下一讀，在交界按布居套門檻；低於門檻的來源態用 identity row，不丟機率。交界若已在下一讀起點，固定跳躍率用閉式解，不剪列也不進 Evolution。光子誘發轉移另計。

環境提供布居、自由時間與控制段的轉移；ADC 擁有閉式跳躍轉移和整段組合。參數與失敗條件見 [`ProjectionChain`](../../lib/zcu_tools/simulate/adc/projection.py) 與 [`jump_transfer`](../../lib/zcu_tools/simulate/adc/_jump_transfer.py) 的 docstring。沿 chain 取樣不必列舉整條 outcome history。Chain 的用量隨點數線性成長，逐發 raw 另隨 reps 成長；single 系列不另設 projection 記憶體預算。

Raw 與 decimated 保留同一發的 herald 與末端讀出配對；ADC 在自由時間內接續該發的跳躍，不把重疊的控制混入讀出 I/Q。Compact integrated 只交各讀的邊際計數，分類仍讀逐發 I/Q。[ADC 取樣契約](../../lib/zcu_tools/simulate/adc/README.md#projection-readout-and-sampling)說明續接的時間範圍、bins、配對及接收雜訊。

FTF 每次讀出都從真空起算。前一次讀出留下的腔場只用於警告，不跨投影帶入 I/Q 或演化。交界時的腔場則由本次讀出起點的真空向前推進。這項近似不按逐發跳躍重算場。磁通濾波尾巴若跨過讀出起點，該間隔的自由時間為零，不做跳躍續接。把殘場納入 I/Q 須區分前後態組合，四組交錯完整 Run 的讀出階段都變慢。讀出不做資料相依 feedback 或 active reset；新增回饋前要重新評估往返延遲。FTF 的縮樣遷移對照沒有驗證跨版本逐發分類及 Program 歸約前的 compact 統計。見 [FTF 遷移驗證範圍](../../lib/zcu_tools/simulators/ftf/environment/README.md#projective-migration-evidence)與[殘場成本實測](../simulator-attempts/2026-12-09-readout-residual-field-carry.md#實測)。

FTF 和[單腔後端](../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#投影近似)的有觸發讀出另計量測誘發態轉移（MIST），單次終端讀出也計算。相同脈衝序列可用於平均掃描或單發讀出，模擬不能依用途略過轉移，否則強讀出降低單發判讀能力的效應也會消失。同一讀出事件用各接收器扣除傳輸延遲後最早和最晚的實際取樣時間定義共同窗。共同窗中點前的額外轉移改變本次讀出的起始布居；中點後的額外轉移用於續接，包含窗尾之後的殘場，最遲算到交界。取樣窗若跨過交界，後面的部分不納入本讀出的 MIST。逐發 I/Q 不呈現 MIST 在窗中跳躍的時刻。Evolution 各段納入該段的探測音與殘場，在段末套用轉移：布居按轉移機率重分配，相干項乘兩態留存機率乘積的平方根。光子躍遷表與適用界線見 [FTF 讀出 MIST](../../lib/zcu_tools/simulators/ftf/environment/README.md#讀出的-mist)。

**依據。** 使用者 2026-12-21 裁定 single 和 integer 的未觸發腔音只加入 MIST，不擴至 Stark 位移和量測退相干。使用者 2026-12-19 選擇保留單次讀出的 MIST，以加速控制成本。使用者 2026-10-28 核准三環境的中途投影，2026-11-17 覆核 [single／six 的 chain 與近似](../discussions/2026-11-17-projection-markov-chain-readout.md)，2026-11-21 選擇 [FTF 從真空續算並改用 chain](../discussions/2026-11-22-ftf-projective-markov.md)。上述 FTF 討論保留 compact 的初次代裁。使用者 2026-11-22 隨後覆核：FTF compact 只交邊際，逐發關聯由 raw 或 trace 保留。使用者 2026-12-08 裁定殘場不是主要需求，若有速度或優化代價就只警告，12-09 看過交錯量測後維持只警告。使用者 2026-12-17 准入讀出跳躍續接，核准 `ProjectionChain`、`jump_transfer` 與 `first_control_ns` 的介面。實驗定義、cfg 與環境 YAML 不變。

## Integrated raw

**規則。** `program.v2.simulation` 擁有 `RawShots` 契約和可選的 `CancellableRawShots` 能力。環境用 `IntegratedRound` 交付統計與延遲取數來源。`simulate.boundary.RoundStatistics` 只載資料；ADC 與 `simulate.white_noise` 結構上符合 raw 契約，不反向 import Program。不為 raw 開反向依賴例外，見 [ADR-0072 的匯入規則](0072-module-boundaries.md#可執行投影)。Program 只在逐發處理、getter 或 QICK transport 需要逐發資料時叫來源，不重跑 backend。直接平均保留自己的 conditional moments 與 RNG stream，不為平均生成逐發資料。

[ADR-0083 的 round 交付規則](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)定義何時借用唯讀取消查詢，以及失敗時哪一輪可見。來源不得保存借來的查詢；只有兩參數 `materialize` 的來源不承諾能從內部取消。這不改實機路徑。

ADC 擁有確定性的 raw plan 與場數值。FTF、Single（含 Integer）和 Six 只在同一環境內跨 acquire 保留不可變的 integrated 事件數值表。ADC 以有效輸入判定等價並重驗選路。環境從[準備和光子躍遷表剩下的額度](../../lib/zcu_tools/simulators/README.md#preparation-cache)分配容量。固定損耗的 FTF 還可在同一環境內跨 acquire 保留不可變的驅動耦合解與安全遮罩。這對數值與週期表共用事件表之後的剩餘額度。各環境換批或結束時仍退役當批 memo、線路工作區與條件 CDF。重用不改同一取樣身分的逐發結果，不適用於 decimated。FTF 有無投影均用同一個 ADC 數值 owner；環境只組裝及管理壽命。[ADC 的 raw plan](../../lib/zcu_tools/simulate/adc/README.md#integrated-raw-shots)說明批次身分、退役後重算、memo 不存哪些資料與同批等價場數值的共用，[ADC 腔場 span 快取](../../lib/zcu_tools/simulate/adc/README.md#cavity-span)另說明場 moments、鍵及容量。[FTF 腔場重用](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)另說明場的 moments 與端點場如何共用同一次 composition 的容量；[ADR-0078〈損耗漂移下的結構與 preparation lifetime〉](0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)說明跨點共用的通則，不把這個 memo 擴到其他 batch。

**依據。** 使用者 2026-10-20 裁定介面屬於 Program；2026-11-22 核准 [FTF 與 standalone single 的 acquire-local plan](../discussions/2026-11-22-adc-raw-plan-acquire-owner.md)。Plan 留在 acquire 可省下同一批的重算，不必讓 raw source 延長 memo 的壽命。FTF 的 flat span 重用依據是使用者 2026-11-21 核准的[合併求解](../discussions/2026-11-21-projective-span-reuse.md)，兩種 composition 共用同一容量的設定由 designer 代裁，使用者未覆核。使用者 2026-12-22 裁定四個環境共用 ADC 的數值留存機制。不同 acquire 會重建相同的事件表，但各次取樣獨立，因此只放寬數值表的期限。使用者 2026-12-25 裁定固定損耗的 FTF 可另留存耦合解與安全遮罩。換讀出長度時，事件表可能不同，驅動求解的輸入卻相同。ADC 可重用這部分，不必保留整個觀察器。

## ADC plan

**規則。** `simulate.adc.adc_to_device_time_ns` 擁有讀出時間換算 `t−τ`。共用 planner 在裝置時間把每個 ADC 窗和左閉右開的 block 區間配對，包含 ringdown，最後相交的 block 擁有整窗的狀態。取樣 grid、解調與投影時刻不移動。同一點、同一 ADC、同一 owner 的有場事件取各窗相交 blocks 的 pulse 聯集，各窗仍保有自己的交集和輸出欄，不取別的 ADC 或 owner 的 pulse。這讓同事件的後窗能讀到早先脈衝留下的場，不必拆成多個事件。

整窗早於首個 block 可只讀 receiver offset 與 noise，不新增投影。既有 event 拓撲放不下時，planner 說清 ADC、trigger 與原因後拒絕，不默默漏訊號。無任何 readout pulse 的合法單路 template 也可只讀 receiver。[共用 planner 的早窗放置與布局限制](../../lib/zcu_tools/simulators/README.md#shared-readout-planning)說明哪些情況無法表示；[ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)是支援範圍的裁定原則，不列配窗組合。[FTF cavity drives](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)說明可繼續計算但超出色散近似時的 Stark 警告。[編譯端拒絕無具名來源的 ADC 頻率字](../discussions/2026-11-21-raw-adc-word-reject.md)另有 DDS image 的判準，不是 planner 的配窗拒絕。

Program 的 `program.v2.mocksoc.pfb_channel` 呼叫 QICK `calc_ro_freq` 取得 PFB assignment。FTF 環境只選 event 與 carrier，不另算暫存器或頻率 folding。Mux 的 tones 進共用物理線路，各 receiver 按自己的 PFB channel 選 carriers。這讓模擬使用與 QICK 一致的頻帶劃分。Experiment 沿既有的 Program 介面取查詢結果，不新增依賴。查詢的輸入與回傳見 [Program 的 `pfb_channel` docstring](../../lib/zcu_tools/program/v2/mocksoc.py)。

**依據。** 使用者 2026-11-21 核准 receiver-only 與同窗相干相加，見[早期時序取捨與其被取代的部分](../discussions/2026-11-21-ftf-legal-readout-timing.md)；並選擇[裝置時間配對、單一 owner state 與固定投影時刻](../discussions/2026-11-21-ftf-readout-device-time-pairing.md)。使用者 2026-11-22 以額外成本決定是否保留同事件的殘場影響；designer 2026-11-23 依實測，差距在量測波動內，選擇保留同 owner 的聯集，見[保留聯集的耗時對照](../discussions/2026-11-21-shared-owner-readout-membership.md#後續怎麼處置)。現有紀錄未見使用者覆核聯集做法。使用者 2026-11-19 裁定 [Stark 反轉用警告](../discussions/2026-11-20-ftf-stark-inversion-warning.md)，警告的共同 gain 縮放上限由 designer 代裁，使用者未覆核。使用者 2026-12-18 裁定警告只涵蓋交給演化的段：交界前的讀出間隔不做 Evolution，能階次序不影響結果。2026-10-31，使用者同意 mux 濾波，advisor 同日代裁 PFB 分工，現有紀錄未見使用者覆核這項分工。

## 固定訊號契約與重現

**規則。** 環境接收固定的 detached round request，一次為所有 ADC 交付資料，不接 Program、driver 或 session，不組裝最終 acquire 結果。環境明示 basis 和態順序，把 Evolution 的 density 轉成 population，再交 ADC 產生 I/Q。合法 density 由 [Evolution](0078-evolution-module-boundary.md#evolution-輸出合法-density)保證，ADC 只檢查自己的 population 容差。Integrated 契約見[上一節](#integrated-raw)。Decimated 交浮點 traces，由 adapter 對同一份 trace 求和及取整成 companion raw，不再抽一份 noise。原 acquire 負責 normalization 和 averaging。[Program 數值契約](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)列出兩種交付的型別、布局與取整 owner。

ADC 持有獨立於 acquire 抽樣的接收線固定頻率背景。FTF 模型保留共用讀出線與各態的條件場響應，不先平均 resonator frequency；平均頻率會丟掉布居與場的對應。讀出用 snapshot DC 的物理量，不替殘餘 flux 或重疊 control 建時變 ADC 模型。這是 dispersive 讀出。DC 方向率已有 [Purcell](../../lib/zcu_tools/simulators/ftf/physics/README.md#readout-and-floquet-paths)；FTF 的[光子誘發轉移近似](#projective-chain)加在 DC 方向率之外。ADC 不另建 readout Purcell 或量子腔空間，不以逐發態跳躍反饋腔場，也不認證硬體的 single-shot fidelity。模型 preset 的接收白雜訊只設一個等向 PSD，不限制其他訊號來源形成非等向 I/Q。[ADC〈固定接收背景〉](../../lib/zcu_tools/simulate/adc/README.md#固定接收背景)說明欄位、seed、公式及校正順序；[FTF 讀出與取樣](../../lib/zcu_tools/simulators/ftf/environment/README.md#readout-and-sampling)有 carrier 篩選和 PSD 到 I/Q 方差的換算；[近似適用範圍](../../lib/zcu_tools/simulators/ftf/environment/README.md#physical-applicability)說明色散上限。

每次 acquire 有獨立抽樣流，round、point、shot 有自己的身分。停止不回收已消耗的序號。ADC 擁有取樣 seed 派生。只快取確定性計算；清空快取不改相同輸入與 seed 的抽樣。例外是 FTF 的準備已淘汰或未通過重用檢查、但仍記得所選維度時的重跑：[pilot 點](../../lib/zcu_tools/simulators/ftf/environment/README.md#preparation-reuse)改用另一種演化解，機率可有演化算法造成的小誤差，逐發結果因此可能不同。同版同 seed 可重現，不保證跨版本逐發相同。見 [ADC 的派生與取樣規則](../../lib/zcu_tools/simulate/adc/README.md#projection-chain-sampling)。正常 Run provenance 不辨認模擬 SoC，也不讀模擬 binding。量測 agent 何時可讀模型真值，見 [ADR-0097〈每輪輸入〉](0097-simulation-environment.md#每輪輸入)；環境的除錯契約見 [ADR-0097〈Debug 接線〉](0097-simulation-environment.md#debug-接線)。現有欄位見 [FTF capture](../../lib/zcu_tools/simulators/ftf/environment/README.md#debug-capture)，Engine dump 不等於完整 ADC 取樣紀錄。

**依據。** 使用者 2026-10-14 裁定固定數值接縫、沿用 acquire 歸約、保留多能階條件響應與種子重現方向；2026-11-22 裁定[接收雜訊的等向設定](../discussions/2026-11-22-isotropic-receiver-noise.md)；2026-12-17 核准依用途和讀出派生 seed，同一讀內的各發共用一串跳躍亂數，避免逐發建 seed 的成本；2026-12-24 裁定 FTF 重跑只要求幾乎相同，接受上述小誤差。若要逐位元相同，須另外記住 pilot 是哪一點，並在重跑時單獨解它，使用者認為不需要。
