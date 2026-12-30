---
status: accepted
---

# 0093 — 逐發取數的歸約與遮罩

## Shot sums 與 heralding

**規則。** Reduced acquire 由取數層持有一次操作的累積 state，交給單一 reducer 定義如何累積。硬體與模擬共用歸約，實驗從完成輪的 reducer 輸出產生所需的 Result，不由框架再平均。

分類在取數時完成，Result 保存原本的浮點總和或計數，Analyze 再算比例、平均或條件平均。不保留逐發 IQ；例外是本來就用來產生分類參數的實驗，例如 Singleshot GE。目前保存逐發資料的校準與分布分析見 [Experiment authoring〈Signal/Raw 處理慣例〉](../../zcu_lab/v2/experiment-authoring.md#signalraw-處理慣例)。改用 counts／sums 的入口不從舊比例反推計數；若舊檔缺新 Result 要求的統計量，拒絕該不相容格式。校準由 [ADR-0074〈Classifier 隨 readout 保存〉](0074-flat-readout-module.md#classifier-隨-readout-保存) 所定的來源取得。IQ 矩與分類各有軸，聯合讀出按作者明列的軸順序做外積；不把所有讀出壓進同一分類軸。

**依據。** 使用者 2026-10-29 裁定沿用 QICK 的 I/Q 分量，2026-10-30 裁定整次取數只用一個處理器，並在歸約時分類；除產生分類參數的實驗外，不再保存逐發資料。使用者 2026-11-02 裁定保留 IQ 與分類兩種軸，採二階作起點。使用者 2026-11-20 裁定改用顯式 reducer 和 state，移除另立的 tracker；非加法統計也可由 reducer 持有自己的狀態。見[早期 cov（當時稱 heralding）的二階矩與分類比較](../discussions/2026-11-02-herald-transfer-matrix.md)和[tracker 與 processor 的定位](../discussions/2026-11-20-herald-reset-shot-masks.md#tracker-與-processor-的定位重複)。[Program〈Reduced acquisition〉](../../lib/zcu_tools/program/README.md#reduced-acquisition)寫形狀、邏輯索引、二階預設與三階 opt-in。讀出與 JPA optimization 以同批總和估計 SNR 與 skew penalty，見 [實驗 v2 的 `snr_as_signal`](../../lib/zcu_tools/experiment/v2/utils/snr.py)。

**T1 cov 退役。** 單 qubit T1 cov 不再提供量測、Load 或自校準分析。普通 T1、讀出鏈和 Power QND 的同發雙 IQ 外積不受影響。

**依據。** 使用者 2026-12-28 裁定只用退役前版本讀取與重分析舊檔。舊版已具備所需的分析，新版不維護同一模型的第二個入口。舊檔識別和可用版本見[存檔格式變更歷程](../storage-format-history/2026-12-29-t1-cov-retirement.md)。

讀出鏈按同一分工處理：lab 選擇讀取與取數順序，`analysis.readout_chain.stats` 定義統計量及可加總的接縫，`zcu_lab.v2.chain.cycle` 的取數端只累加統計量，[T1 與脈衝讀出鏈](../../zcu_lab/v2/chain/README.md#讀出鏈的共用取數與位數)保存總和，不保存逐發 IQ。原 N90 的 90 個數值篩選多項式包含 7,995 個單項式，使用者 2026-12-06 因成本否決。使用者 2026-12-12 核准 49 維方案，共用定義留給 MIST 採用時使用，不表示 MIST 已採用。[存檔格式變更歷程](../storage-format-history/2026-12-12-readout-chain-t1-stats49.md)記兩代欄位，配對與計數規則見 [analysis〈49 維讀出鏈統計〉](../../lib/zcu_tools/analysis/readout_chain/README.md#49-維讀出鏈統計)。

<a id="選用校正後的-iq-矩"></a>

### 逐軸 IQ 校正

**規則。** 每條 `IQ` 軸預設從逐發 I、Q 扣除所選 ADC 的 QICK offset，再算特徵和同發外積。二階與三階、多次讀取和多 ADC 都用同一規則。`offset_corrected=False` 只略過該軸；分類仍用原校準座標。[`native_readout_iq_offset`](../../lib/zcu_tools/program/v2/base.py) 以 ADC 編號查零點。Static PFB 另讀 QICK 為當次取數設定的頻率與 bin 暫存器。無法取得正確零點時報錯，不使用未校正值。遮罩與 edge counting 的限制見 [Program〈Reduced acquisition〉](../../lib/zcu_tools/program/README.md#reduced-acquisition)。獨立的 [Mux IQ sums](../../lib/zcu_tools/program/v2/README.md#mux-iq-sums) 仍逐 tone 加總，不做外積。

**依據。** 使用者核准新舊實驗預設採同一 QICK 零點，無需遷移舊資料。逐軸扣除 offset 讓單軸矩和同發交叉項使用相同座標。實驗用同一批已完成的 shots 算 live、早停、最終平均和 SEM，不另外取數。先前單軸及逐 tone 方案的取捨見 [Amp Rabi shot moments](../discussions/2026-11-22-amp-rabi-shot-moments.md)及 [Mux IQ 矩](../discussions/2026-11-22-mux-iq-moments-and-r11.md)。

### Herald reset 與逐 shot 遮罩

**規則。** 只需篩初態時，使用既有 reset 欄位下的 herald module。它只留指定的一類，與終端讀出共用設定，不做 FPGA active reset。Module 或作者註冊來源，Program 取數層統一生成一張全 ADC 共用的逐發遮罩。編譯器仍計實體 trigger，取數層再扣除來源消耗的讀數。平均、reducer 和 shots caller 使用剩下的邏輯讀取。

普通平均把拒絕的 shot 在正規化並扣 offset 後置零，分母仍是已完成 rounds 的總發數，接受率留在幅度。條件比例改用通過遮罩的分類計數當分母，不把兩種平均混用；已量但零保留樣本時，機率是 NaN，由各實驗的分析說明原因；這不是未量點。Shots caller 取得可見 IQ 與 mask，自行決定怎麼用。沒有逐發積分讀數的 decimated 與原生 threshold projection 不接有遮罩來源的路徑。模擬在需要遮罩或 reducer 時也沿同一發的狀態鏈抽樣，與硬體共用歸約。FTF 如何為每發產生連續讀取見[投影後從真空續演化的裁定](../discussions/2026-11-22-ftf-projective-markov.md)。

**依據。** 使用者 2026-11-19 至 20 裁定單類篩選放 reset，取數層統一處理逐發遮罩，保留接受率在普通平均，不限制 shots caller 的用法，模擬仍逐發抽樣。Bool 是 agent 對 0／1 裁定的選擇。見[逐 shot 遮罩的取捨與範圍](../discussions/2026-11-20-herald-reset-shot-masks.md)。[Program〈Registered shot masks〉](../../lib/zcu_tools/program/README.md#registered-shot-masks)說明讀取索引、形狀及拒絕條件；[Herald resets](../../lib/zcu_tools/program/v2/modules/README.md#herald-resets)說明兩種 module 的設定與共用 readout；[HeraldReset.register_shot_mask_sources](../../lib/zcu_tools/program/v2/modules/herald.py)核對各路徑消耗同一批實體讀取，[ShotMasks.validate_read_counts](../../lib/zcu_tools/program/_shot_masks.py)拒絕超出編譯範圍的索引；[ADR-0083〈每發 ADC 讀取數〉](0083-program-macros-and-timelines.md#每發-adc-讀取數)擁有編譯的實體 trigger 規則。

### 保留獨立 heralded 實驗的條件

**規則。** 分析需要保留一類以上的 herald 結果時，另開獨立的 heralded 實驗。實驗保留可見的 herald 和終端讀出，在取數時分類，保存聯合計數。不把需要比較的類交給 reset 遮掉。各實驗決定哪些類參與主估計與何時資料足夠，不規定共用擬合。Heralded 實驗放在它所屬的實驗家族，名稱加 `_heralded`，例如 `two_qubit/rb_heralded` 和 `two_qubit/rb` 相鄰；家族與後綴的通則見 [Measure authoring〈目錄佈局〉](../../zcu_lab/v2/measure-authoring.md#目錄佈局)。

**依據。** 使用者 2026-11-24 裁定單類用 reset、多類另開實驗；不再以是否共用擬合參數決定入口。使用者 2026-11-26 確認路徑對齊是慣例，不因此回改既有 key。使用者 2026-12-20 裁定 heralded 實驗歸入所屬家族，取代 2026-11-24 的獨立 `heralded` 分類。操作時通常先決定量什麼，才選用哪種方法；獨立分類把同一個實驗的兩版拆開，名稱也看不出裡面都是 two-qubit 實驗。見[單類與多類的分工](../discussions/2026-11-24-heralded-family.md)、[選單路徑慣例](../discussions/2026-11-26-registry-key-path-warning.md)和 [two-qubit 的 heralded 入口](../../zcu_lab/v2/two_qubit/README.md#保留多類-herald-的實驗)。

## Round 在取數端歸約

**規則。** 一般實驗把 round 數交給 acquire，在取數端加總或平均已完成的 rounds，Result 不留 round 軸。需要逐輪資料時，作者可以自己在外層逐輪呼叫 acquire；這是建議，不是框架限制。Host 掃描要讓每輪依序量完所有點時，也在外層重掃，並[累加到同一份結果](../../lib/zcu_tools/experiment/v2/runtime/README.md#在外層重掃)，不留 round 軸。

**依據。** 使用者 2026-11-20 裁定。由 acquire 歸約即可表達一般實驗的資料形狀，只有要取逐輪 trace 等實驗才需要外迴圈。使用者 2026-12-30 裁定外層重掃逐次累加，不替每輪配置陣列。見 [RB 討論中的外層逐輪例外](../discussions/2026-11-20-rb-round-reduction-and-fit-quality.md)。取數函式如何交付與轉換該結果，見 [Schedule run acquisition](../../lib/zcu_tools/experiment/v2/runtime/README.md#schedule-run-acquisition)。
