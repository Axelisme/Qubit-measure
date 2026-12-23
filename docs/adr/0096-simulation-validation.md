---
status: accepted
---

# 0096 — 模擬數值的精度與效能驗證

## 凍結數值輸入與參考解交接

**規則。** `simulate.evolution` 持有凍結數值的 codec、身分與 reference I/O，只接顯式路徑。Tools 選場景、解讀 metadata 並管理量測與比較；`tests` 持有獨立 solver 和參考解 producer。Producer 依顯式的場景與 solver 對應寫檔，不猜、不在失敗時切換 solver。Consumer 整批查齊輸入與參考解後才建 policy 或 Engine，缺件就列出待補的身分，不自行重算。Full-L 參考解須用獨立、已核對相同物理且證明完整 density 收斂的 solver。缺參考解時，producer 若沒有支援凍結模型物理的 solver，就拒絕求解，不發佈結果。[Evolution 凍結數值介面](../../lib/zcu_tools/simulate/evolution/README.md#frozen-numeric-inputs-and-references)列出容器欄位與單位、身分核對及拒絕條件；[凍結場景與 capture 的格式歷程](../storage-format-history/2026-12-19-simulator-physical-v4.md)說明如何讀取歷史資料。

凍結資料及參考解預設留在 worktree 共用快取，Git 釘名稱與身分。重建對不上 pin 就停止，不能用新資料冒充原比較。[Physical v3 重建的例子](../discussions/2026-12-06-secular-coherence-transfer.md#凍結場景與留下的問題)區分符合原 pin、物理改變須換 pin、以及對不上舊 pin 而不發布的場景。只有[共用特徵場景庫](#場景庫)的輸入數值入庫，參考解仍留快取。入庫場景保住輸入 pin，快取遺失時只須補解，不必重做整套舊比較。[場景凍結與 pin](../../tools/simulation-benchmark.md#freeze-numeric-scenes)說明 producer、重建及檔案位置；[整批參考解預查](../../tools/simulation-benchmark.md#整批參考解預查)說明如何預查與判讀缺件報表。

`tools.simulator_measurement` 只計準備好的 session，照錄實測零值。`tools.paired_benchmark` 才管理跨 process 的成對比較、ABBA 和 telemetry 的 IQR 校準；不得把無效的區塊放進比值。分開後，單筆讀值不用為了比值運算補值。見[共用計時](../../tools/simulation-benchmark.md#shared-simulator-measurement)與[成對計時](../../tools/simulation-benchmark.md#paired-engine-benchmark)。

**依據。** 使用者 2026-11-16 裁定[凍結數值的責任分工與已撤回的 gzip 入庫方案](../discussions/2026-11-16-frozen-simulator-inputs.md#結論)、[快取存放](../discussions/2026-11-16-frozen-scene-storage.md)，2026-12-02 裁定隔離舊格式，避免舊 reader 靜默丟掉群組，重播時遺失相干轉移（當時 ADR-0078 的記載見 Git `15f1ba46a`）；2026-12-11 核准共用特徵場景庫的數值入庫。見[零值判讀](../discussions/2026-11-16-measurement-sample-durations.md)及[成對計時的跨程序取捨](../discussions/2026-11-16-paired-engine-timing.md)。

## 模擬器的測試與量測分層，不做 e2e

**規則。** Kernel 與序列的後端測試不帶前端、編譯器或 ADC。單 kernel 用 `routing.evolve` 固定候選，只量同一段；量重複就原樣接數次。一次改一個約化軸，在同一組座標量誤差與耗時。Dispatch 用 `routing.inspect_dispatch` 查 family、guard 和排程，不推進呼叫端的 density。用小模型，因為 guard 自身仍可能要求解 ODE。序列用手寫多段 `TimelineBatch` 驗完整序列銜接與最終 density。Kernel／family 的計時只包 `routing.evolve`。前端驗 Program 編譯出的輸入，不演化；環境以給定的 density 驗讀出。[Evolution 精度矩陣](../../tests/simulation.md#evolution-精度矩陣)列後端入口與誤差指標，[FTF 測試接縫](../../tests/simulation.md#ftf-numeric-and-acquisition-tests)列環境與取數測試。

各層都無法重現使用者回報的錯誤時，可跑一次 e2e 定位，不把腳本入庫或當 gate。唯一入庫的整實驗量測是 `tools.experiment_wall_time`，只跑維護者選的完整 Run，不逐一跑 registry。模擬核心計入各次 acquire 的編譯、建物理模型、演化、讀出和 raw materialize，不計 Controller、表單、Qt、繪圖、Analyze、Save 及 `ShotReducer` 等 host 工作。Binding 計 raw materialize，工具只加總 telemetry。不另複製凍結的完整核心場景；前後比較跑同版實驗。[完整 Run 的五項核心計時](../../tools/simulation-run.md#實驗-run-牆鐘)說明場景來源、耗時欄與報表，不用這支工具作精度證據。

**依據。** 使用者 2026-11-15 裁定[分層與單次定位例外](../discussions/2026-11-15-simulator-test-measurement-layering.md)。使用者 2026-11-21 核准[整 Run 工具入庫與全程牆鐘指標的更正](../discussions/2026-11-21-experiment-run-wall-time.md#結論)與[從完整 Run 量核心而不養第二套場景](../discussions/2026-11-21-simulator-core-time.md)，2026-11-23 裁定[只量手選場景](../discussions/2026-11-23-curated-wall-time-scenes.md)。

## 場景庫

**規則。** 比較與迭代用有物理意義的特徵場景。先按耦合、失諧、時長、包絡、tone 間距、讀出事件或能態數等約化軸定覆蓋，再檢查實驗座標是否已被覆蓋。凍結 pulse 的能態對見[工具的場景宣告契約](../../tools/simulation-benchmark.md#fixed-scenarios-companions-and-reference-cache)。例如 AC Stark 與 FTF mux 的兩個恆幅 tone 可共用三軸：耦合乘時長、耦合除以失諧、耦合平方乘時長再除以失諧。若約化遺漏會改變結果的物理，就補物理軸，不為單一實驗命名新場景。序列按 gate 種類與數量宣告；RB 型場景用隨機相位，不用會抵消部分近似誤差的固定循環。固定場景、測試與一次性研究可讀哪些 lab 設定，見 [ADR-0072〈使用者空間的依賴原則〉](0072-module-boundaries.md#使用者空間的依賴原則)。

Family Pareto 的預設集合用物理量直接宣告，不經實驗編譯。物理條件相同、只差實驗名的列只留一列；缺少主要成本或優勢場景就補列，不覆寫舊 pin 或基線。舊列留在 index 供顯式選取，不列入預設。遷移批用同一庫做前後對照。只有遷移批與整項工作收尾才跑整庫，不當每次改動的回歸。預設選集見 [Pareto〈Owner 與用途〉](../../tools/data/family_pareto/README.md#owner-與用途)。落選範例見[〈Dyson 的其他候選〉](../../tools/data/family_pareto/README.md#dyson-的其他候選)、[〈Floquet 的其他候選〉](../../tools/data/family_pareto/README.md#floquet-的其他候選)及[〈歷史場景〉](../../tools/data/family_pareto/README.md#歷史場景)。

開工與收尾如何使用完整 Run，見[模擬維護流程](../../lib/zcu_tools/simulate/maintenance.md)。兩個時機內都可為了配對或估噪音而重跑；[成對 Engine 計時](../../tools/simulation-benchmark.md#paired-engine-benchmark)是另一項量測，不替代完整 Run。迭代時回到可單獨改變輸入的特徵場景。整體速度與 [ADR-0086〈成本關與數值精度〉](0086-simulator-charter.md#成本關與數值精度)的速度成本仍量完整 Run。

**依據。** 使用者 2026-11-14 裁定約化覆蓋，不堆疊個別實驗場景；[同日的 RB 場景取捨](../discussions/2026-11-14-random-gate-sequence-workloads.md)說明隨機相位的理由。2026-12-07 裁定共用特徵場景庫及完整 Run 的量測時機。直接以物理量宣告，避免比較隨實驗編譯結果漂移，也不用每次等完整 Run。

## 模擬器速度目標

**規則。** 正常參數下，[核心耗時](#模擬器的測試與量測分層不做-e2e)平均每個 Result 掃描格點或每次實際 acquire 的候選評估不超過 **0.1 秒**。格點數是各掃描軸長度的乘積，不乘 reps 或 software rounds。候選評估即使量多個 seed 也只計一次。未取數就拒絕的候選與還沒走到的候選各報數量，不進分母。無掃描軸、只取 shots 的場景仍以整次 Run 核心耗時 **180 秒** 為目標。

核心耗時是編譯、建物理模型、演化、讀出和 raw materialize 五段的和。建物理模型獨立一欄，才看得出一次 Run 花多少時間重建模型。它包含 FTF 縮小維度的模型，不含沿用現有模型的時間。

正常場景用現行 reps 和 rounds 的 Form 預設；等距掃描[以每軸至少 31 點作為 Form 初值](../discussions/2026-11-23-scan-defaults-min-31-odd.md#結論)，不是輸入限制；離散掃描按實際軸長。為降低量測成本，可明示縮減外層掃描軸或 rounds，按完整值與實測值的比例線性外推，但只從量完的核心耗時推，不從逾時前綴推。分開報實測與外推；已知分母的耗時下限只可證明超標，不能證明達標。[逐點速度的分母與外推報表](../../tools/simulation-run.md#實驗-run-牆鐘)說明 manifest 與判定欄。

**依據。** 使用者 2026-11-23 裁定[按掃描格點或評估計而非整次計](../discussions/2026-11-23-simulator-speed-per-point.md)，因為逐次評估及掃描的工作量取決於點數。同意從完成的縮減場景外推，保留只取 shots 的 180 秒例外。2026-12-23 裁定建物理模型計入核心耗時並獨立一欄，因為換 DC 點或損耗漂移都要重建，不計會低估這類掃描；同日裁定 FTF 縮小維度的模型一起計入。兩項都長期適用整個 repo。

## 歷史控制與精度驗收

**規則。** 比較算法時，固定 history 或 family 只為控制變因；舊路徑不是物理真值。用同模型的完整 Hamiltonian 獨立參考解，或有誤差界的替代解。完整序列的最終 density 與逐讀出 population 對參考解的最大絕對差都在 `1e-2` 內時，視為一樣準，選快的。只有為守[速度目標](#模擬器速度目標)無法避免時，才接受超過 `1e-2`，並記下誤差；任一差達 `1e-1` 不採用。

各候選共用環境設定的同一個場景預算。用固定預算找划算的控制形狀、掃描點數、時長及初態，不為算法改預算。保留原已用 `2e-3` 的 guard 和驗收、[family 門檻](#family-去留合格只比耗時)、strict xfail 及逐段預算，不把 `2e-3` 套給所有 runtime guard。[FTF 子空間約化](../discussions/2026-11-18-ftf-subspace-reduction.md)記長 RB 按 gate 數放寬預算的適用範圍。採近似前先量物理影響，影響小且加速大才採用，記下取捨。放寬精度換速度，交 designer 逐案裁定，task 不自行決定。放寬 guard 或驗收門檻時，提交耗時、誤差及受影響實驗。這類改動是否另須准入，見 [ADR-0086〈變更流程與先例〉](0086-simulator-charter.md#變更流程與先例)；驗收門檻與 [Evolution runtime guard](0078-evolution-module-boundary.md#前置條件guard-與數值失敗)不是同一個判定。

**依據。** 使用者 2026-11-12 裁定用獨立物理參考，避免每次以前一版當真值而累積誤差。2026-11-18 裁定預算固定再找適合場景，見[當時的子空間約化比較](../discussions/2026-11-18-ftf-subspace-reduction.md)；12-03 再確認這項規則。使用者 2026-11-22 裁定[速度、誤差目標與底線](../discussions/2026-11-22-simulator-speed-first-verification.md)，2026-11-24、11-26 核准逐案衡量精度取捨。

## Family 去留：合格只比耗時

**規則。** 留用的 family 須在共用庫有一列優勢場景。遷移或擴充前，用公開 guard 診斷與 `routing.inspect_dispatch` 掃數值格點，找出放行範圍，再從中選有結構優勢的座標。要到執行期才有狀態的列，不能只憑查詢算放行。跑完整序列，最終 density 對獨立參考解的最大絕對差不超過 `2e-3` 才合格。單段誤差和逐段預算不能代替這項證據。

合格後只比耗時。在同一個已宣告的 `first_evolve` 或 `warm_retain_history` 模式，process CPU 和 wall 的中位耗時都須比每個合格對手少超過 10%，差距也須超過同版、同 VM 的 A/A 波動。對手含適用的 family 及預設選路；預設全走目標 family 時只作對照。[Pareto 量法](../../tools/simulation-benchmark.md#engine-family-pareto-table)按模式和時計列格；單格支配不能代替這裡的去留門檻。[優勢場景證據](../../tools/data/family_pareto/README.md#family-優勢場景)有 A/A 對照與以舊 guard 量的案例，不可直接用舊數字裁定去留。

沒有優勢列就先不遷移。考慮刪除前，先在實驗可能遇到的座標做一次場景調查。找到新優勢列就追加到預設集合，不覆寫歷史資料。若仍無優勢，把放行範圍、試過的座標、誤差、耗時或未完成原因交使用者決定是否刪除。刪除被支配候選前，須有同型態、gate 數遠多於 24 的序列，證明支配者仍合格。獨占適用域的 `t4`、`adiabatic_map`、`flux_dop853`，保底的 `dop853` 以及 plateau 最後候選 `t6` 不必找優勢列。`slow_envelope` 是低載波專用算法，但 [15 MHz 場景的 `dop853` 也合格](../../tools/data/family_pareto/README.md#b7-候選配對)，所以用優勢列證明價值。這是 family 去留的證據，不改環境的支援格。

**依據。** 使用者 2026-11-13 裁定[精度合格後只比耗時與長序列證據](../discussions/2026-11-13-family-dominance-within-tolerance.md)，2026-12-06 裁定 family 去留的比較；2026-12-12 要求每個保留的 family 有優勢列，並在刪除前先查可能漏掉的場景（Git `15f1ba46a` 的 ADR-0078）。現有表缺少某個 family 擅長的場景，不能據此判定它沒有用。

## 先求效率，正確性事後補

**規則。** 對外契約與 guard 不變的純效能替換，只比較受影響的場景，不以全庫獨立精度證明卡住交付。不能以使用頻率低為由略過高重用條件或過渡期的效能代價。損益交界的估算和高重用反例見 [t6 的重用次數對照](../discussions/2026-11-15-t6-channel-removal.md#問題在重用不在精度)；Sampled multitone 的[過渡期驗收](../discussions/2026-11-14-sampled-multitone-interim.md#11-15-追認的合併驗收)說明如何佐證影響範圍。只改 host 時用同 seed 比逐位結果；改數值路徑時用同 seed 的縮樣前後對照，最大差在 `1e-2` 內可交付。可低成本取得獨立參考就先驗；否則記下未獨立驗證的範圍，交付後補。實驗 Run 牆鐘全表留到整批優化收尾；發現問題先重驗受影響的場景，不用 family 比價表代替。正式補驗不把遷移差當成獨立誤差。獨立解太貴可用收斂外推或較小的同型問題估計，記明假設、覆蓋及不確定度。驗證時間以不超過優化省下的時間為目標。補驗超標就修正，或按[精度原則](#歷史控制與精度驗收)裁定時間例外。

既有 guard 和合法 density 條件不放寬。優化不改 GUI、公開設定介面或量測結果的語意；與效能目標衝突時交使用者裁定。私有診斷格式見 [ADR-0097〈Debug 接線〉](0097-simulation-environment.md#debug-接線)。影響實機路徑、存檔格式或使用者看得到的結果時，先驗受影響的契約再落地。縮樣遷移對照不能代替這項驗證。不屬於純效能替換的改動如何准入，見 [ADR-0086〈變更流程與先例〉](0086-simulator-charter.md#變更流程與先例)。FTF projective 先交付 chain 是使用者的個案例外，不把其尚未驗的 compact 統計與 raw 分類當成已驗。見 [Projective 遷移的比較與缺口](../discussions/2026-11-22-ftf-projective-markov.md)。

**依據。** 使用頻率不影響驗證範圍，出自使用者 2026-11-16 的裁定，見 [ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)。使用者 2026-11-18 接受[私有重播退役與對外邊界](../discussions/2026-11-18-remove-private-replay.md)。使用者 2026-11-22 裁定[先做便宜的前後對照，再補獨立參考](../discussions/2026-11-22-simulator-speed-first-verification.md)。已知失準時的收窄 guard 見 [ADR-0078〈演化改動的准入〉](0078-evolution-module-boundary.md#演化改動的准入)，不能把補驗規則當成放行已知失準的理由。
