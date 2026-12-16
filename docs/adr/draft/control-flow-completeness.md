---
status: draft
---

# Timeline 迴圈的 Continue／Break

## 已定的範圍

現行一般跳轉見 [ADR-0083〈往後跳轉與 label 合併〉](../0083-program-macros-and-timelines.md#往後跳轉與-label-合併)。RB 的現行容量限制與迴圈草案無關：板上掃 depth 超量時為何不分塊，見 [ADR-0083〈量測能力不抵可讀性成本時不加分支〉](../0083-program-macros-and-timelines.md#量測能力不抵可讀性成本時不加分支)。

## 迴圈的 continue／break（已設計，不實作）

**規則。** 保留下面的設計，不實作。等有使用方，再裁定〈尚未決定〉的迴圈問題。不為了補齊語法就讓編譯器與模擬器處理跨區塊跳轉。

**依據。** 使用者 2026-11-20 選擇一次設計完整，當時的設計範圍包括 shot 迴圈及 Repeat 的 continue／break 目標。同日裁定沒有使用方就留在草稿；[第一版跳轉的討論](../../discussions/2026-11-20-timeline-forward-jumps.md#第一版跳轉的範圍與代裁)記不實作的原因，不記逐項設計。本文沒有記為何選擇一次完成設計，也沒有記使用者逐項確認以下提案。[更早的 RB 原型](../../discussions/2026-11-20-early-exit-and-control-flow-completeness.md#hw3-spike-的結果)只說明為何需要提早離開 body，不是這套迴圈設計的裁定。

每條結構化跳轉邊都交付[`PathState` 的欄位與擷取／還原](../../discussions/2026-11-20-timeline-path-state.md#編譯器如何切換路徑)。跳轉不改 [Repeat 的名域與同步邊界](../0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)，也不取代 [shot 收尾](../0083-program-macros-and-timelines.md#收尾-wait-與-slack-護欄)：

- Repeat 的 continue 到 latch，位於 body 之後、單輪結尾轉移與 QICK 關閉迴圈之前。跳轉和正常路徑在此合併，結果作為本輪轉移交給既有的跨輪 fold。既有的跨輪不重疊檢查涵蓋每條入邊。例如略過當輪 ADC 視窗的路徑，下一輪的讀取可能和上一輪未結束的視窗重疊。
- Repeat 的 break 到 QICK 關閉迴圈後、出口合併前。第 `i` 輪從 0 起算，出口狀態是入口加 `i` 次整輪轉移，再加本輪已執行的前段。它用迴圈 counter 在執行期算出，再與正常完成及可能的零輪路徑合併。計數器、次數來源與入邊結果的 register 保留到編譯器發出出口轉移及合併。若 count register 沒有可證的有限上界，而 timeline 結尾或 shell WAIT 仍依賴次數，須給 `range_hint` 或先同步消去依賴。同步仍受 [Branch case 的 reference 守衛](../0083-program-macros-and-timelines.md#並行序列與-reference-守衛)限制。無法用單輪合併結果與 counter 重建出口時，草案建議拒收，不補通用 phi。
- 從內層 Repeat 或 Branch case 跳到外層 Repeat 的 continue／break 或 `shot_continue` 時，每層 Repeat 都用自己的迭代索引、整輪轉移和目前的部分狀態算出交給外層的狀態。跳出 case 的邊不參與 Branch 的正常出口合併。編譯器標記目標種類及所屬區塊。模擬器核對目標確在往後且屬於同層或外層，再於 latch、Repeat 出口或 shot 收尾恢復該路徑。
- `shot_continue` 到 `_body` 之後、收尾同步（`close_adc=True`）之前。正常走完和跳來的路徑在這裡會合，比對各 ADC 讀取數。這裡不新增選值規則，不能合併的狀態不交給收尾猜測。這一發仍做 timeline 與 ADC 收尾、shell WAIT、relax 並遞增 shot counter，其餘 reps 與 sweep 照跑。本提案在編譯時拒絕本發的 break：QICK 累加 buffer、`set_reads_per_shot` 和每輪取數收尾都依賴既定 reps、sweep 維度和每發固定讀取數，也不回傳實際完成的 shot 數。要提早結束整個迴圈，得先定部分結果的取數契約。

Repeat 先按 counter 算各入邊到出口的狀態，再合併。這是 Repeat 自己的計算，不是在一般 label 添執行期選值；合併仍依 [ADR-0083〈往後跳轉與 label 合併〉的時間規則](../0083-program-macros-and-timelines.md#往後跳轉與-label-合併)。Continue 在 latch 比對單輪讀取數，break 則在出口依[固定讀取契約](../0083-program-macros-and-timelines.md#每發-adc-讀取數)比對包含已完成輪的總數。若每輪讀一次而 break 使不同路徑完成的圈數不同，總數不符就拒收。只做 pulse、不讀 ADC 則可通過讀取數檢查，但仍須證明時間。不在 jump 前自動同步；不同的 runtime 結尾未對齊便拒收。若只要同步跳走的路徑，可在允許一般跳轉與同步之處，先跳到局部 label，同步後再跳到共用目標。不把此寫法延伸到禁止推進 reference 的 Branch case；這類出口不能合併時，須由編譯器轉移到可證的狀態，否則拒收。

介面草案讓 Repeat context manager 改回傳 frozen handle，而非 `None`。Handle 內含 `continue_label` 與 `break_label`，Program 和 builder 各提供 `shot_continue` handle。`jump(target)` 與 `cond_jump(target, arg1, test, op=None, arg2=None)` 保留 QICK 參數順序，目標收作者 label 或 handle。Handle 避免內部目標與作者名字衝突，也不允許跳入其他區塊。

Continue 對應 C 的 `continue` 與 LLVM 的 latch block；break 對應 C 的 `break` 與 LLVM 的 exit block。Repeat 用 MLIR `scf.for` 的 `scf.yield` 類比交給下一輪的狀態；[原型的術語對照](../../discussions/2026-11-20-early-exit-and-control-flow-completeness.md#對應的專業術語)解釋迴圈帶入的 `iter_args`。

## 尚未決定

- 有使用方時，先定本發是否需要 break、要離開 reps 還是全部 sweep、部分結果如何回傳；巢狀跳出可指定任一層 Repeat 還是限於最近一層；以及目標 handle 的命名與形狀。要使用 break 時，再定義 register 等非加總狀態如何跨輪轉移，以及哪些巢狀出口能先各自同步。
- Branch 是否改用跳轉和 label 來發出 selector 分派。即使採用，依 selector 選實際結尾仍由 Branch 持有，不改成一般 label 的合併。Repeat 的迭代轉移也保留在 Repeat。
