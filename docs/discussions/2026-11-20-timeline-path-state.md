---
date: 2026-11-20
status: active
superseded_by: null
related:
  - lib/zcu_tools/program/v2/_timeline_state.py
  - lib/zcu_tools/program/v2/_timeline_macros.py
  - lib/zcu_tools/program/v2/_timeline_repeat.py
  - docs/adr/0083-program-macros-and-timelines.md
  - docs/adr/draft/control-flow-completeness.md
  - docs/discussions/2026-11-20-early-exit-and-control-flow-completeness.md
basis:
  - "repo@abec61d9b：Branch 與 Repeat 各自手寫存取狀態；同日已修 Branch 漏還原 unknown ADC 的缺陷"
  - "Møller & Schwartzbach, Static Program Analysis, https://cs.au.dk/~amoeller/spa/spa.pdf"
  - "MLIR LangRef（Blocks、block arguments）與 MLIR Data-flow Analysis 文件，2026-11 版"
  - "使用者 2026-11-20 的問答；原始工作紀錄與等價檢查檔未入庫，必要原話、數字與結論寫在正文"
---

# Timeline 共用的編譯期狀態：PathState 與 capture／restore

## 結論

2026-11-20，Branch 和 Repeat 各自保存編譯狀態的做法改成共用 frozen `PathState`。Frozen 指不能重新指定 dataclass 的欄位，不表示每份內容都遞迴凍結。使用者接受用擷取與還原切換路徑：同一條路徑可有多條 timeline，而 QICK macro 直接讀寫 program 的欄位。這次只搬存取狀態的邏輯，沒有改合併結果。

## 為什麼要存整條路徑

編譯器當時依序處理 macro，邊算下一個事件的位置，邊更新各具名 timeline 的結尾、generator 與 ADC 的時間戳，以及已定義的 register。Branch 的兩個 case 互斥，所以編譯兩個 case 時都要從同一個入口開始。

例如 `default` 在入口結束於 1.00 µs，兩個 case 分別播 40 ns 和 200 ns 的 pulse。先編第一個 case 得 1.04 µs，還原後編第二個得 1.20 µs。若直接從 1.04 µs 往下編，第二個就會被誤算成 1.24 µs。對齊出口的 Branch 應取 1.20 µs。

當時狀態散在約七處，Branch 和 Repeat 各自列出要存取的欄位。一個 case 用 `t=None` 的原生 trigger 時，ADC 結尾無法定位。Branch 在還原各 case 的出口狀態時漏了該 case 的 unknown ADC 集合。漏還原本身不報錯，卻使 Branch 後同一個 ADC 的 managed trigger 失去對這個結尾的重疊檢查。當日的 `2e85c8e3d` 補回該集合；[ADR-0083 的 ADC 重疊規則](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)說明受影響的是哪種 trigger。若照原寫法加跳轉，還會有第三份欄位清單。

## 編譯器如何切換路徑

`TimelineBook.capture` 把會隨路徑改變的欄位一次讀成 `PathState`，`TimelineBook.restore` 一次寫回。當時在 `f2c93291c` 收錄的是：

- 具名 timeline 的結尾 `ends`、當前 case 用過的名稱 `used`，以及 generator／ADC 的 QICK 時間戳與執行期結尾；
- source／native 時間表達式、unknown ADC，以及 `read_counts` 保存的各 ADC QICK source trigger 計數；
- 進行中的 Repeat frame 記下的推進量與 guard；
- producer 已定義的 register 與 selection，以及 register pin。

已宣告的 module、waveform 和 register 配置在各路徑上相同，只累加、不還原。合併仍由各結構決定。這次未動 [ADR-0083〈Fork／Join 與 Repeat 邊界〉](../adr/0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)的 fork、join、Branch 和 Repeat 語意。

### 為什麼不讓 timeline 各存一份

使用者問：「為什麼要設計成capture/restore，而不是每個timeline維護自己的PathState，這樣切換PathState就不用restore了」。

RB 的 F1、F2 可以在同一發裡 fork，最後再 join。Branch 的兩個 case 則是兩條路徑，每發只走其一。若兩條 timeline 共用一個 generator，重疊檢查要同時看見兩者；unknown ADC 和讀取數屬於 ADC，register 定義與 selection 證明屬於程式位置，pin 則管整個程式的 register 配置。按 timeline 分開保存仍無法個別切換這些狀態。

### 為什麼不換指標

這個設計讓每個 case 各持一份 frozen 值，預定的每條跳轉邊也各持一份。問題是正在編的路徑放在哪裡。QICK macro 在 preprocess 直接讀寫 `prog._gen_ts` 和 `prog._ro_ts`，trigger 遞增 `ro_chs[ch]['trigs']`，producer 直接改 `prog._time_bounds`。換 `prog.current_path` 指標，得改 QICK macro 或攔截屬性，否則仍可能讀到舊欄位。還原只需從一處把值複製回這些位置。按當時設計，還原次數等於 case 數加上跳轉邊數，每次只複製幾個 dict。當時以一支 RB program 約 0.38 s 的編譯時間作比較，判斷還原成本可以忽略。本文沒有記單次還原耗時，也沒有記這是否就是[同日 HW3 原型的 0.38 s](2026-11-20-early-exit-and-control-flow-completeness.md#hw3-spike-的結果)。

另一個方案是仿照當時比較的 MLIR data-flow framework，讓每個程式位置保存自己的狀態值，所有 macro 各自接收並回傳狀態，即 `preprocess(state) -> state`。這得改寫全部 timeline macro，還得包裝 QICK macro，超過這次重構範圍。若日後採用，仍可沿用 frozen `PathState`。使用者同日接受擷取與還原的理由，要求寫入討論紀錄。

## 當時的驗證與後續

- 以已含 ADC 修正的 `abec61d9b` 和重構後的 tree 各編譯同一批 304 支 program，包含 Branch／Repeat 測試與 two-qubit RB 的 reference、interleaved 兩組。ASM 和 metadata 逐位元組相同，`tests/program` 的 3106 個測試都通過。重構實作為 `f2c93291c`；等價檢查的工作檔未入庫。要找這類實作的入口，[狀態物件與存取方法](../../lib/zcu_tools/program/v2/_timeline_state.py)在 `_timeline_state.py`，[Branch case 的存取在 `TimelineBranch.preprocess`](../../lib/zcu_tools/program/v2/_timeline_macros.py)，Repeat 的進場快照則在同檔的 `RepeatLoweringEnter.preprocess`；[reference Repeat 的累計器](../../lib/zcu_tools/program/v2/_timeline_repeat.py)說明進入迭代後如何用該狀態。這些連結指向現行檔案，不是當時的欄位快照或等價檢查產物。
- 這次只保存 QICK source trigger 計數。該數字[不等於每發讀取數，原因見下一次的問題分析](2026-11-20-timeline-read-counts.md#問題)。各路徑計數的推算和會合點驗證留給下一步；後來分別有 [Branch 出口的比較與裁定](2026-11-20-timeline-read-counts.md#考慮過的選項)和[往後跳轉的入邊規則](2026-11-20-timeline-forward-jumps.md#第一版跳轉的範圍與代裁)及[使用者覆核](2026-11-20-timeline-forward-jumps.md#後記)。
- 使用者在[早期提早結束本發的提案](2026-11-20-early-exit-and-control-flow-completeness.md#完備性)選了先抽共用狀態的 K1。原提案併列存、還原與合併，這次落地只共用前兩項，讓 Branch 和 Repeat 各自維持原有結果。當時的計畫是把 `cond_jump`、`jump`、`label` 和迴圈的 continue／break 建在這份狀態上；後來 continue／break 只留在[草稿](../adr/draft/control-flow-completeness.md#迴圈的-continuebreak已設計不實作)。

## 比較所用的編譯器模型

當時用抽象解譯中的資料流分析看這次拆分：`PathState` 是程式位置的抽象狀態，每個 macro 是更新該狀態的 transfer function。[前一篇的術語對照](2026-11-20-early-exit-and-control-flow-completeness.md#對應的專業術語)說明路徑的會合與不可到達性。預定的 label 入邊合併類比 MLIR 的 [block arguments](https://mlir.llvm.org/docs/LangRef/#blocks)。此次比較另參考 [Static Program Analysis §4.2、§5.1](https://cs.au.dk/~amoeller/spa/spa.pdf) 的 lattice 與 dataflow、MLIR 的 [`scf.for` 跨輪參數](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scffor-scfforop) 和 [Data-flow Analysis](https://mlir.llvm.org/docs/Tutorials/DataFlowAnalysis/)。
