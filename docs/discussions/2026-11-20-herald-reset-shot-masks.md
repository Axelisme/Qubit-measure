---
date: 2026-11-20
status: active
superseded_by: null
related:
  - docs/adr/0093-acquisition-reduction-and-masks.md
  - docs/adr/0083-program-macros-and-timelines.md
  - lib/zcu_tools/program/README.md
  - lib/zcu_tools/program/acquisition.py
  - lib/zcu_tools/program/_shot_masks.py
  - lib/zcu_tools/program/shot_processing.py
  - lib/zcu_tools/program/v2/modules/herald.py
  - zcu_lab/v2/two_qubit/rb/guide.md
  - docs/discussions/2026-10-29-heralding-post-selection.md
  - docs/discussions/2026-10-16-ftf-simulation-speedup.md
basis:
  - "repo@95064aa80：裁決時的 main。Herald 只存在於 9 個 two_qubit `_heralded` 實驗；reset 模塊只播脈衝；`acquire_summed` 收 `processor=`；SNR 由 `TrackerMixin` 與 `MomentTracker` 計算"
  - "模擬路徑的兩組量測在 repo@f0b01de4d 加上未提交的路由改動上執行，物理參數是未修改的 `zcu_lab/simulation_envs/FTF/default.yaml`"
  - "使用者 2026-11-19 至 2026-11-20 的問答。決策檔、模擬量測紀錄與 RB 離線驗收紀錄是未入庫的工作檔，必要數字與結論寫在正文"
---

# Herald 改為 reset 模塊與逐 shot 遮罩

## 結論

2026-11-19 至 20，使用者裁定只需依實測初態篩 shot 時，就用既有 `reset` 欄位選 herald 模塊，由取數層統一提供逐 shot 遮罩。若實驗要保存多類結果，就另留入口。這取代[2026-10-29 由新實驗組提供 heralding](2026-10-29-heralding-post-selection.md)的放置選擇；底層仍支援 post-selection，不做 FPGA active reset。第一個接入的是普通 `two_qubit/rb`。當時先保留九個獨立變體，後來兩次改了保留入口的條件，沒有改遮罩或 reset 的位置。

同次以顯式 reducer 取代 tracker。FTF 不採統計快路徑，保留同一發的 herald 與終端 IQ 抽樣。現行分工見 [ADR-0093〈Herald reset 與逐 shot 遮罩〉](../adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)及 [ADR-0083〈每發 ADC 讀取數〉](../adr/0083-program-macros-and-timelines.md#每發-adc-讀取數)。

## 哪些資訊由 reset 留下

原本九個 two-qubit 實驗各有一個 283 至 557 行的 `core_heralded.py`。要排除未準備好的 shots，只能換入口。若只在那九個入口內部抽出模塊，普通入口仍不能選 heralding；若一次把九個全部遷移到 reset，會失去 herald × 終端的 81 類計數。使用者選擇在 reset 中只保留指定的態，讓需要更多資訊的獨立入口另存條件結果。

一般與 mux readout 用不同的模塊型別，`keep` 各有固定形狀，避免同一型別依 readout 做條件式驗證。Mux 的 tone 位置改用加引號的 YAML 鍵，因為 library 為 JSON 相容性只收字串 mapping key，而整數鍵在模塊驗證前就會被拒絕。改用與 tones 對齊的 list，tone 多時難數；只為此欄位在 storage 轉鍵，會讓通用儲存層認得模塊的特例。使用者選擇引號的做法。

使用者指出 readout 已有等待欄位，所以 herald 沿用 `pre_delay`、`post_delay`，不另加一份。Herald 必須和終端共用 readout 宣告；若由 reset 自動從實驗抓終端 readout，所有 reset 介面都得增加一個參數。使用者也指出可在 herald 前用一般的 qubit 或 one-tone pulse 穩定 g/e 布居，故欄位改叫 `prepare`，不叫 `pre_reset`。當時想不到多個準備的場景，只收一個，需要時再改成清單。普通 RB 先接 herald、`prepare` 先收一項，都遵循當時 ADR-0075 同一需求多次出現再加功能的原則。[Herald resets](../../lib/zcu_tools/program/v2/modules/README.md#herald-resets)記兩個型別的 readout、`keep` 及準備設定。分類器仍跟著 readout，不另存。

## 為什麼每一層都收到同一張遮罩

原本平均、shot-sum processor、tracker 和 `run_acquire_shots` 各自處理資料，沒有共同的拒絕標記。第一版建議讓 processor 逐點只收留下的 shot、平均和 tracker 則用權重。使用者不要兩套作法，要求 Program 的通用取數層提供遮罩，而不是只有某個模塊懂權重。把拒絕的 IQ 值先寫成 0 再交給消費者，會讓矩、分群和直方圖在 IQ 原點多一團。

使用者要求支援多個來源，依註冊順序合併，只需 0／1。Agent 選 bool，因為不可能出現 2，可直接做 AND，且乘 IQ 時會自動轉型。沒有 float64 權重的需求，int 則還需驗值。每個 ro ch 的 raw buffer 有自己的讀取數，形狀為 `(points, reps, reads_ch, 2)`。前兩軸是共同的 program 迴圈；mux 的各 tone 各占一個 ro ch。使用者選 per-shot `(points, reps)` 遮罩，對所有 ch 廣播，而不是每個 ch 一張。當時沒有各 tone 獨立 herald 的需求；若只產生聯合遮罩卻預留 per-channel dict，每個 consumer 仍得先支援 dict。若真的需要各 tone 獨立 herald，每個 consumer 都要選遮罩，reducer 簽名也得改。對獨立的 qubits 做共同 herald 時，接受率是各顆接受率的乘積。

取數分三種結果，不混用分母：

- **普通平均。** `Σ m·x / N`，N 是 reps 乘已完成 rounds。被拒絕的 shot 在積分長度正規化和扣 IQ offset 之後才乘上 0，否則原始積分若先記 0，扣 offset 後會變成 −offset。使用者指出掃 flux 本來就會正規化，要求普通平均仍可分析出接受率，暫不另存；除以保留數會改變這個意義。
- **分類計數。** 只計留下的 shot；機率的分母是通過的計數總和，而不是 reps × rounds。例如 gg herald 後的 RB joint00 存活率，是兩個 tone 都 herald g 時的條件比例。接受率另可用計數總和除以 reps × rounds 求得。舊 two-qubit 分析要求計數總和等於 reps × rounds，會把篩過的點誤判為不完整。若用同一總發數當分母，比例會包含接受率，也得改現有分析的分母。當時改為以每輪都跑完判定完整性，不要求計數總和等於總發數。10-29 原案用通過數作平均分母並另存 `pass_fraction`；本次普通平均改以總發數為分母，條件比例才除以通過數，接受率不另存。落地後對已完成 rounds 的處理見後記。使用者先只改普通 RB 的分析，其他五個普通分析尚收不到遮罩，當時修改沒有行為差異。
- **Shots。** 由 `ShotResult` 交回可見讀取的原始積分 IQ 和遮罩，實驗自行決定怎麼用。刪除會讓每點的陣列長度不同，補足會讓框架替實驗丟棄與重跑，取數時間不固定。把原始樣本改成 0 或 NaN 又會破壞直方圖、classifier 擬合或普通平均。

有來源時，硬體 trigger 仍包括 herald；Program 宣告由遮罩來源消耗哪些讀取；實驗的 label 和索引只看扣掉這些讀取後的邏輯位置。取數時只將 herald 讀取交給來源。如此 converter 與 `shot_sums` 不必為 herald 改索引；若由實驗自己跳過 herald 讀取，每個實驗都得改讀取索引。無來源時輸出逐位元不變。使用者 2026-11-20 確認遮罩的測試接縫與取數契約，並同意兩個補充邊界：某 ADC 的所有讀取都被消耗時，平均、reducer、shots 都省略該 ADC，否則單 ADC 的預設 converter 會因欄數改變而報錯；有遮罩來源時，`run_acquire` 入口拒絕 QICK 原生 `threshold`，因為當時沒有 host 仿做 threshold 的需求，RB 也不走那條路。Decimated 只有時間軌跡，不能依逐 shot 積分值分類。掃 herald readout 的參數也不支援，classifier 只有一組校準。[Registered shot masks](../../lib/zcu_tools/program/README.md#registered-shot-masks)說明索引、形狀及拒絕條件。

## Tracker 與 processor 的定位重複

使用者指出 processor 和 tracker 職責重疊，卻也希望能表達 KMeans 這類不能直接相加的統計。當時 tracker 的九處使用者，jpa 四處、`ro_optimize` 四處和 `calibration_acquire`，都用 IQ 一至三階矩算 SNR 和 skew penalty。`IQ(read)` 仍是二階六分量，需要時指定 `order=3`，由四項 `I³, I²Q, IQ², Q³` 補成十個總和。原案曾考慮專用 `moment_sums`，但在後來撤回的統計抽樣提案中，它不能用針對 `shot_sums` 的快路徑。反過來統一用 tracker 要改約 50 處、推翻兩條 ADR-0074 裁決，還得補聯合 ADC、結果回傳、取消語意和模擬器支援。

使用者選 `ShotReducer[State]`，用顯式 state 讓每輪可見前面累積的狀態，而不是讓回傳型別自訂 `+`。Framework 持有 state，完成一輪就呼叫 `add(state, shots, mask)`，最後結果和 round hook 都用 `output(state)`，不再維護「全部輪次加總」及「給 round hook 的增量加總」兩條路。延期會讓同一介面因遮罩和 reducer 各改一次，故同次完成，`run_acquire_summed` 也從 `processor=` 改成 `reducer=`，不保留與型別不符的關鍵字。最初的 `start()` 在落地審查改成 `start(points)`，加總型 reducer 在第一輪前就能持有 `(points, *axes)` 的零陣列；`points` 不含 reps。[Program README 的 reducer 介面](../../lib/zcu_tools/program/README.md#reduced-acquisition)說明現行的呼叫與輸出。

## 為什麼撤回 FTF 的統計快路徑

使用者擔心逐 shot 模擬太慢，起初要求改用統計手段產生等效資料。原案仍按 projective outcome 分支演化一次，逐點使用模擬已算出的各分支無雜訊 IQ μ_c 和接收 covariance Σ，落在分支 c 的 shot 數 n_c 用 multinomial，保留數 k_c 用 `Binomial(n_c, p_c)`，其中 p_c 是高斯落入保留區的機率。終端 IQ 總和則用 `k_c·μ_c` 加 covariance 為 `k_c·Σ` 的常態雜訊，分類再抽 multinomial，二、三階分量用 CLT 近似。無遮罩的 `shot_sums` 用 p_c = 1 共用路徑，不只讓遮罩分支跑快路徑；其他 reducer 和 shots 仍收抽樣樣本。這個方案的成本與 reps 無關，但模型不夠準，而且演化本來就不是每個 shot 重算。

兩組 FTF 數字來自 `f0b01de4d` 加未提交的路由改動，物理參數沿用未修改的 `zcu_lab/simulation_envs/FTF/default.yaml`。量測程式和原始記錄未入庫。

### 讀取中的態躍遷

在 `two_qubit/rb` 的終端讀出，depth 0、seed 71、無 reset、兩個 arm、保留 24 個 DC 態。從 emission 開始到最後一個接收樣本約 1688.9 ns。至少一次躍遷的機率用 `-expm1(-Σ outgoing rates × span)` 算。每分支每模型固定 seed 抽 32768 發。Circle classifier 用各 tone 的 g/e 條件中心，半徑為中心距離的一半。

| F1/C/F2 分支 | 至少一次躍遷 | 逐 shot 誤分類，ADC 2／3 | 高斯誤分類 |
| --- | ---: | ---: | ---: |
| 000 | 21.31% | 0.168%／0.201% | 0／32768 |
| 001 | 21.74% | 0.137%／0.299% | 0／32768 |
| 100 | 21.51% | 0.250%／0.244% | 0／32768 |
| 101 | 21.94% | 0.238%／0.354% | 0／32768 |

這四個 computational 分支占當輪 1000 發中的 992 發。24 個分支的躍遷機率為 0.96% 至 21.94%。逐 shot 模型的 16 個 I／Q 標準化三階矩絕對值介於 0.58 和 46.99，14 個大於 7；高斯模型全部在 0.041 以內。這是 Monte Carlo，不是物理校準。

### 暖機前後耗時

同一實驗 depth 0、單點、兩個 arm、一個 host round，每種 reps 各在獨立 process 量四次 `run_stage` 牆鐘時間，含 program 建構、取數及 Agg render。

| Reps | 第一次 | 暖機後三次中位數 |
| ---: | ---: | ---: |
| 1,000 | 4.69 s | 0.064 s |
| 100,000 | 4.91 s | 0.195 s |

第一次包含按需編譯和準備。暖機後即使 100,000 reps 也約 0.2 s；heralded 實驗的演化才慢，當時約每點 12 ms。[2026-10-16 FTF 加速](2026-10-16-ftf-simulation-speedup.md)是消除 reps × rounds 次重複演化，與這次每分支已只演化一次不同。

單一高斯會扭曲誤判率和三階矩，使 skew penalty 失效。只混合零次與一次躍遷的分支會忽略約 2.5% 躍遷兩次以上的 shots，誤差沒有上界；加做二次躍遷會多出實作和驗證，只省零點幾秒。若超過 `1e-4` 躍遷機率才回退，FTF 預設參數每點都會回退。使用者看過比較後裁定保留逐 shot IQ 抽樣，讓同發的 herald 和終端保有同一個 outcome 歷史。統計快路徑撤回。

## 離線驗收與後記

普通 RB probe 使用未入庫的本機 FTF 環境檔，驗收前後 SHA256 相同；model seed 123、RB seed 5、256 reps × 2 rounds。無 herald 的普通 RB 和 `rb_heralded` 的計數都與改動前逐值相同。使用 `reset/mux_herald` 留 F1、F2 都是 g 時，Result 仍是 float64 `(2, 1, 2, 2, 3, 3)`，依序是 depth、seed、arm、round 和兩個 qubit 各自的終端類別。每格等於舊 `rb_heralded` 同批 shots 的 gg 切片。兩個 depth、兩個 arm 的接受率為 58.40% 至 63.09%，joint00 存活率為 75.85% 至 78.60%。兩套 circle 來自獨立 idle read 的合成分類區域，不是 GE 校準。這次沒有實機或 gate fidelity 驗證，也沒有開始逐 shot 存檔；RB 仍只存計數。

2026-11-20 落地審查除了更動 `start(points)`，也讓 module 在 body 組好後以通用 hook 註冊來源，Program 不辨識 herald 型別。普通 RB 用 mux 終端讀出，cfg 驗證只接受 `reset/mux_herald`，拒絕 `reset/herald`。[普通 RB 指南](../../zcu_lab/v2/two_qubit/rb/guide.md#prepare-the-form)說明入口要用的讀出與 reset。

使用者同日[先收窄到能共同估同一參數的獨立入口](2026-11-20-heralded-experiment-pruning.md)，只留 RB 與 conditional phase，其餘七個用普通入口的 mux reset。分析只看已完成 rounds 的計數，不要求跑完所有指定 rounds。當時普通 RB 在 Result 的 round 軸保留已完成的格，未完成的格為 NaN。在分析改按已完成 rounds 之前，原方案還有一項待辦：其他普通 two-qubit 分析與 CZ optimize 若接上 herald，需採條件機率，並用每輪都跑完來判斷點是否完整，而非用計數總和。11-24 又[設立多類 heralded 家族](2026-11-24-heralded-family.md)，兩種 reset 都繼續只留 `keep` 指定的一類。裁決以 `95064aa80` 的取數層和實驗為起點；問答與驗收紀錄未入庫。
