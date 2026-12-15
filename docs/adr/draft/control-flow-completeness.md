---
status: draft
---

# Timeline 迴圈的 Continue／Break

## 已定的範圍

現行一般跳轉見 [ADR-0083〈往後跳轉與 label 合併〉](../0083-program-macros-and-timelines.md#往後跳轉與-label-合併)。RB 板上掃 depth 在 PMEM 超量時為何不分塊，見 [ADR-0083〈量測能力不抵可讀性成本時不加分支〉](../0083-program-macros-and-timelines.md#量測能力不抵可讀性成本時不加分支)。

## 迴圈的 continue／break（已設計，不實作）

**規則。** 保留下面的設計，不實作。等有使用方，再裁定〈尚未決定〉的迴圈問題。不為了補齊語法就讓編譯器與模擬器處理跨區塊跳轉。

**依據。** 使用者 2026-11-20 選擇一次設計完整，當時的設計範圍包括 shot 迴圈及 Repeat 的 continue／break 目標。同日裁定沒有使用方就留在草稿；[第一版跳轉的討論](../../discussions/2026-11-20-timeline-forward-jumps.md#第一版跳轉的範圍與代裁)記不實作的原因，不記逐項設計。以下是提案，本文沒有記使用者逐項確認。[更早的 RB 原型](../../discussions/2026-11-20-early-exit-and-control-flow-completeness.md#hw3-spike-的結果)只說明為何需要提早離開 body，不是這套迴圈設計的裁定。

每條結構化跳轉邊都交付[編譯狀態](../../discussions/2026-11-20-timeline-path-state.md)。既有的 [Repeat 轉移](../0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)和 [shot 收尾](../0083-program-macros-and-timelines.md#收尾-wait-與-slack-護欄)不由跳轉取代：

- Repeat 的 continue 到 latch，位於 body 之後、單輪結尾轉移與 QICK 關閉迴圈之前。跳轉和正常路徑在此合併，結果作為本輪轉移交給既有的跨輪 fold。ADC 和 generator 的跨輪不重疊證明要涵蓋每條入邊；例如跳過一個 ADC 視窗可能使下一輪與前一輪重疊。
- Repeat 的 break 到 QICK 關閉迴圈後、出口合併前。第 `i` 輪從 0 起算，出口狀態是入口加 `i` 次整輪轉移，再加本輪已執行的前段。它用迴圈 counter 在執行期算出，再與正常完成及可能的零輪路徑合併。計數器、次數來源與入邊結果的 register 在轉移完成前不得釋放。若次數無上界，只有在 timeline 結尾和 shell WAIT 都不依賴該次數時才接受；否則須給 `range_hint` 或在合法位置同步，消去對未知次數的依賴。若無法用單輪合併結果與 counter 重建出口，不假造本輪走過的路徑，也不新增通用 phi。
- 從內層 Repeat 或 Branch case 跳到外層 Repeat 的 continue／break 或 `shot_continue` 時，每層 Repeat 都用自己的迭代索引、整輪轉移和目前的部分狀態算出交給外層的狀態。跳出 case 的邊不參與 Branch 的正常出口合併；模擬器需要編譯器留下能辨認目標結構的標記。
- `shot_continue` 到 `_body` 之後、收尾同步（`close_adc=True`）之前。這一發仍做 timeline 與 ADC 收尾、shell WAIT、relax 並遞增 shot counter，其餘 reps 與 sweep 照跑。草案建議編譯時拒絕本發的 break：QICK 累加 buffer、`set_reads_per_shot` 和每輪取數收尾都依賴既定 reps、sweep 維度和每發固定讀取數，也不回傳實際完成的 shot 數。要提早結束整個迴圈，得先定部分結果的取數契約。

Repeat 先按 counter 算各入邊到出口的狀態，再合併。這是 Repeat 自己的計算，不是在一般 label 添執行期選值；合併仍依 [ADR-0083〈往後跳轉與 label 合併〉的時間規則](../0083-program-macros-and-timelines.md#往後跳轉與-label-合併)。Continue 在 latch 比對單輪讀取數，break 則在出口比對包含已完成輪的總數，沿用[逐 ADC 的固定讀取契約](../0083-program-macros-and-timelines.md#每發-adc-讀取數)。若只要同步跳走的路徑，在允許一般跳轉之處可以先跳到局部 label，同步後再跳向共用目標；本草案不把這個寫法當成現已開放巢狀作者 label。

介面草案讓 Repeat context manager 改回傳 frozen handle，而非 `None`。Handle 內含 `continue_label` 與 `break_label`，Program 和 builder 各提供 `shot_continue` handle。`jump(target)` 與 `cond_jump(target, arg1, test, op=None, arg2=None)` 保留 QICK 參數順序，目標收作者 label 或 handle。Handle 避免內部目標與作者名字衝突，也不允許跳入其他區塊。

Continue 對應 C 的 `continue` 與 LLVM 的 latch block；break 對應 C 的 `break` 與 LLVM 的 exit block。Repeat 用 MLIR `scf.for` 的 `scf.yield` 類比交給下一輪的狀態；[原型的術語對照](../../discussions/2026-11-20-early-exit-and-control-flow-completeness.md#對應的專業術語)解釋迴圈帶入的 `iter_args`。

## 尚未決定

- 有使用方時，先定本發是否需要 break、要離開 reps 還是全部 sweep、部分結果如何回傳；巢狀跳出可指定任一層 Repeat 還是限於最近一層；以及目標 handle 的命名與形狀。
- Branch 是否改用跳轉和 label 來發出 selector 分派。即使採用，依 selector 選實際結尾仍由 Branch 持有，不改成一般 label 的合併。Repeat 的迭代轉移也保留在 Repeat。
