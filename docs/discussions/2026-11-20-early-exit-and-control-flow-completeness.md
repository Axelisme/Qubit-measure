---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-20-timeline-path-state.md
  - 2026-11-20-timeline-forward-jumps.md
  - 2026-10-31-timeline-variable-model.md
  - 2026-11-15-two-qubit-rb-simultaneous-gates.md
  - 2026-11-19-single-qubit-rb-irb-merge.md
basis:
  repo:
    main: 2b76fe05f
    spike: 0d871cbd5
  external:
    - "Møller & Schwartzbach, Static Program Analysis (lecture notes), accessed 2026-11-20"
    - "Cousot, POPL 2024, arXiv:2310.15340, accessed 2026-11-20"
    - "MLIR LangRef and SCF dialect pages, accessed 2026-11-20"
---

# Two-qubit RB 在板上掃 depth：提早結束本發

## 結論

2026-11-20，使用者裁定先抽出 Branch 與 Repeat 共用的編譯期路徑狀態，再補上「提早結束本發」。當時的兩種控制結構都會在執行完區塊後回到後續程式。原型用 QICK 跳轉做出了提早結束，卻得手抄編譯器的狀態，不能作為正式寫法。使用者把這視為既有控制結構缺了一個出口，不另立一套 RB 機制。

這次尚未定共用物件的介面，也未決定 RB 要不要改成板上掃 depth。當時這個方向寫在〈Timeline 控制結構的完備性〉草稿；同路徑後來改記尚未實作的迴圈控制。後續分別見 [PathState 的分工](2026-11-20-timeline-path-state.md)、[往後跳轉與 RB 分塊的覆核](2026-11-20-timeline-forward-jumps.md)、[不分塊的板上 RB](2026-11-20-rb-depth-program.md)。

## 現在的做法與成本

原本主機按 (depth, seed, arm) 各編一支、取數一次。CZ 任務的 9 個 depth（0 到 48）、12 個 seed、2 個 arm，每輪各要 216 次。

### 為什麼不能照抄單 qubit RB

單 qubit RB 用 `add_loop("depth")` 從表載入前綴長度，register 次數的 Repeat 逐次載入 gate 編號，讓 `ComputedPulse` 從 Id、X90、X180、−X90、Y90、Y180、−Y90 選一支。Frame 只會是 90° 的倍數，所以七支就夠。每次迭代以 `delay_by_timeline()` 結束，編成常數 `inc_ref`，不用在執行期算 s14。[變數模型討論](2026-10-31-timeline-variable-model.md#為什麼-s14-不等於自動推進-reference)區分 s14 的事件時間和 `inc_ref` 的共用時間基準。

Two-qubit 的 CZ 帶任意角度的 local-Z 修正，例如 −3.61°，不能用有限的七支 pulse 表。當時並行排程讓 F1、F2 各走自己的 timeline，在 CZ 處同步。Clifford 長度不固定；原型那一版 reference 臂的 Clifford 邊界不一定對齊，interleaved 的 CZ 會對齊。兩臂稍後改為都對齊，見[並行排程的更正與接替](2026-11-15-two-qubit-rb-simultaneous-gates.md#後記)。

使用者 11-19 [希望 two-qubit 也改在板上掃 depth](2026-11-19-single-qubit-rb-irb-merge.md)，並提出預先保存各相位組合的 recovery，或在執行期載入相位。前者簡單但可能耗 PMEM，後者要多做執行期邏輯。討論比較了四案：

| 方案 | 如何掃描 | 當時的代價 |
| --- | --- | --- |
| 維持主機迴圈 | 每個 depth 都編譯、取數。 | 每輪 216 次。 |
| 執行期相位 | Pulse 讀 frame register，lab 產生事件表。 | 估 lib 200–400 行、lab 300–500 行，另需測試與模擬驗證。 |
| 列舉候選 pulse | 把用到的相位都定義成 pulse。 | depth 100 時每顆 qubit 約幾百支，記憶體隨深度增加，抵消板上掃的收益，未採用。 |
| 共用直線前綴 | 只有掃描中的 depth 才設檢查點，命中就播預編 recovery、讀取、結束本發。 | 需讓執行流程離開 shot body。HW3 原型採這個預存方案的最小版本，只存實際掃描點的 recovery。 |

## HW3 spike 的結果

Register Repeat 可以只在某點執行 recovery，卻看不到另一條外部時間線（`rb_f2_time: unknown timeline`）。依 depth 分 Branch 也只能看到一條母時間線。兩者都會在 recovery 後回到前綴，不能結束本發。

原型在每個 (seed, arm) 的板上 depth 迴圈裡用 `TEST depth_idx - #point` 判斷檢查點。`CondJump` 未命中就略過 recovery；命中則沿 F1、F2 的時間線播放、讀取並收尾，再用 `Jump` 跳到共用的 shot 外殼 `Label`。編譯沒命中的路徑時，要還原 timeline 結尾、QICK channel timestamp 和 ADC trigger 計數。編譯路徑的位置就像組譯器的 location counter；提早結束則像 guard clause 的 early return。另一條路沒經過該區塊，就不能接著用它的結尾。

以 `0d871cbd5` 為基準，原型與舊程式比較，`ir.analyze_timing` 逐路徑比對 (kind, port, cycle, value)、waveform 參數、body_end、shot_end，seed 7 的三種容量網格、兩臂共 646 條路徑，399,037 個事件相同。這是編譯排程，不是實板 latency。使用者提醒反覆步進 s14 會耗指令，可用顯式 delay 轉成 `inc_ref`。11 個點（depth 0 到 100）的組語沒用 s14；共 13 個 `TIME inc_ref`（開頭 1、各檢查點收尾共 11、relax 1），前綴 pulse 用 `@T`。

容量用 seed 7、FTF 測試 profile、合成 X90／CZ、一次 mux readout、無 reset 編譯。全掃超量後只在記憶體內提高 PMEM 上限取得字數，沒有載入板上。

| 掃描（FTF PMEM 上限 4096 words） | Reference | Interleaved |
| --- | ---: | ---: |
| Depth 0–100 全掃，101 點 | 2161 | 2393 |
| Depth 0–200，每 10 取 1，21 點 | 1601 | 2019 |
| Depth 0–200 全掃，201 點 | 4348（超量） | 4743（超量） |

FTF 模擬另用 seed 7、近共振而非已校準的 gate，在 depth 0、1、2、5 各取 8192 shots。原型用臨時的 compiled 前端接法執行跳轉，沿用同一個 FTF 物理後端；沒驗正式模擬器直接接這支程式。兩版的聯合基態機率相同，抽樣差在逐點 95% 區間內。另以每點 1024 shots 比終端 IQ 分類，`gg` 計數差也在逐點 95% 區間內。用 seed 7 的 interleaved 臂編譯 depth 0、6、…、48，原型單支耗時 0.38 s，主機九支合計 1.42 s；外推 24 組 (seed, arm) 約 9 s 對 34 s。每輪取數從 216 次減為 24 次，每次 round trip 的實板時間當時沒量，估計只占總時間幾個百分點。

## 為什麼有跳轉指令還不夠

使用者問能否直接用 condition jump 加 label，不另立機制。指令層已經能做，五項依賴編譯資訊的行為卻不能只看原始碼順序：

| 項目 | Builder 不知道跳轉時 |
| --- | --- |
| Timeline 結尾 | 沒命中的前綴要從進 recovery 前接續，卻會沿用 recovery 結尾。 |
| QICK timestamp 和 ADC 計數 | 依語法計全部 trigger，例中配置每發 21 次，實際只讀 1 次。 |
| Shot 收尾 | 外殼的 WAIT 是編譯期常數，只按最後編到的路算。 |
| 模擬器 | 遇到未標記的原型指令報 `JumpInst ... unsupported instruction effect`。 |
| 讀取解析 | `shot_sums` 預期 21 次而實得 1 次。 |

把 recovery 放在 fork 後不 join 的新 timeline，只能避開第一個問題。當時 `TimelineBranch.preprocess` 每個 case 前已還原 timeline 結尾、QICK gen／ro timestamp、runtime end、time bounds 與 frames；Repeat 另用 `RepeatFrame` 和 `rebase_native`。原型手抄另一份狀態，日後新增一種狀態就得同步改，使用者認為危險且難讀。

另外，當時 QICK 按原始碼計 trigger，Branch 或 Repeat 要作者手動確認讀取數，13 個 lab 檔案呼叫 `set_reads_per_shot`，lib 的 `read_axes`、`rpi`、兩個 `chain_*` 模組各有要求。模擬器只認 producer 標好的 LOOP、BRANCH，不從 jump 反推；10-30 的取捨是暫不做通用標記，只擴有限的 LOOP metadata。[ADR-0083 的 compiled snapshot](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)說明編譯資料與模擬的接縫。

## 完備性

每多一種結構，當時就得分開處理編譯狀態、每發讀取數與模擬支援。使用者選「先整合狀態，再補出口」，要求做法易讀、容易維護、能對應已知術語，寫法也自然：先由一個共用物件負責存、還原和合併，Branch 和 Repeat 改用它且行為不變，再用同一份狀態物件補提早結束本發，讓模擬端認有限的新標記，由 lib 算該路徑讀取數。當時沒採用「同時全面推導讀取數」（當時估要改 13 個實驗的寫法）或「只重構、RB 維持主機掃描」。[讀取數另案](2026-11-20-timeline-read-counts.md)記後續如何裁定全面計數。

### 對應的專業術語

借用編譯器和程式分析的名詞來比較，這些是對 builder 的推論，不是另一次使用者裁定：

- [Static Program Analysis](https://cs.au.dk/~amoeller/spa/spa.pdf) §4.2、§5.1、§5.10 的 abstract state、transfer function、join，可借來描述這個按語法走一次的 builder，分別對應編譯路徑狀態、每種結構的編譯規則、路徑會合。§8.2 的 unreachable（⊥）說明為什麼被提早結束的入邊不影響留下的路：join(⊥, s) = s。
- [Cousot，POPL 2024](https://arxiv.org/pdf/2310.15340) §I.1.1 式 47 分開記語句的正常結束與 break；套到這裡是每個區塊可分別回傳未跳走與跳走的狀態。[MLIR LangRef 的 region](https://mlir.llvm.org/docs/LangRef/#regions)稱單入口多出口為 SEME，原區塊則是單入口單出口。
- 編譯時取最大時間是 join；執行時取實際 case 的 runtime end 則像 [`scf.if` 的結果](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scfif-scfifop)或 [LLVM 的 phi](https://llvm.org/docs/LangRef.html#phi-instruction)。Repeat 的跨迭代結尾對應 `scf.for` 的 `iter_args`。
- [Böhm–Jacopini 的討論](https://cs.cornell.edu/kozen/Papers/BohmJacopini.pdf)指出循序、選擇、迭代可依靠輔助變數表示一般流程圖；可用結構化的提早結束時，不必再用變數記住流程走到哪裡。

## 當時未決，後來交付的是什麼

使用者預期更多條件跳轉會讓 timeline 計算變複雜，可能需要在執行期多做比較，或要求呼叫端明填 delay／sync。同一檢查點沒跳走的續行邊只有一個來源，不需合併；要處理的是所有跳到 shot 收尾的邊。原型在跳出前把各 timeline join，再用 `inc_ref` 推到自身結尾（例為 `TIME #249 inc_ref`），讓路徑到共用收尾時，剩餘時序相同，不是把絕對時間對齊。原型先讀再跳；用 `TimelineSync(close_adc=True)` 收尾，在 seed 7 的 21 條試跑路徑逐一查到 generator tail 為 0、ADC tail 為 27 cycles，每顆 ADC 都只讀一次。這像函式返回前恢復 stack pointer 與 callee-saved registers，呼叫端不用知道走了哪條路。

第一版提議只接受編譯期已知的出口長度，不含執行期長度的 Repeat 或 runtime 結尾，sync 才能用常數 `inc_ref`；出口只在 body 最外層，由結構自動插 sync。RB 的 recovery gate 長度固定，檢查點在最外層，符合提議；但三條限制當時尚未裁定。

當時還要查兩套狀態的差異，以及 RB 要不要改板上掃描。執行期相位案未否決，也沒再評估；分塊與共用 readout 尾段都還沒量。Guide 要求 depth 互不相同，`RBCfg` 只驗排序，重複值怎麼處理還沒有決定。Heralded RB 是否跟進，及實板 latency、round trip 數字，也留到後續。

後來交付的是 [ADR-0083〈往後跳轉與 label 合併〉](../adr/0083-program-macros-and-timelines.md#往後跳轉與-label-合併)的 body 最外層往後跳轉；跳到最後的 label 可結束本發，外殼照常收尾。[Continue／Break 草稿](../adr/draft/control-flow-completeness.md#迴圈的-continuebreak已設計不實作)是未實作的迴圈控制，不是提早結束本發的入口。

原型報告、編譯量測、組語和 probe 未入庫，程式比較以 frontmatter 的 main 和 spike commit 為準。
