---
date: 2026-10-31
status: active
superseded_by: null
related:
  - docs/adr/0083-program-macros-and-timelines.md
  - lib/zcu_tools/program/v2/timeline.py
  - lib/zcu_tools/program/v2/_timeline_runtime.py
  - lib/zcu_tools/program/v2/_timeline_expression.py
  - lib/zcu_tools/program/v2/ir/passes/loop/unroll.py
  - lib/zcu_tools/program/v2/ir/analysis.py
  - lib/zcu_tools/program/v2/ir/hw_semantics.py
  - lib/zcu_tools/program/v2/ir/instructions.py
  - docs/discussions/2026-10-29-module-to-macro.md
basis:
  - "repo@43813fba3（main）；timeline 程式碼與量測取自尚未併入 main 的分支：wave/timeline-contract/integration 999e42c67 與 a63e1dbf1、lane 06 f318fd448"
  - "openquantumhardware/qick HEAD 80753a9c55142f00b00bc236d91074b5901d9743（firmware/ip/qick_processor/src，2026-10-31 讀取）"
  - "本機 qick Python 套件 0.2.436（tprocv2_assembler.py、asm_v2.py、drivers/tproc.py）"
  - "逐輪裁決記在未入庫的工作檔；本文寫入結論與必要事實"
---

# Timeline 編譯：變數模型、通用 join 與 s14 事件時間

## 結論

2026-10-31，使用者要求把 Branch 尾端的化簡推廣到所有 timeline 合流；同一套 join 先在編譯期化簡，只為未能剔除的分支才生成 runtime max。時間變數以各軸的一維分量相加，證明原先打算保留極值分支，同日改用 Abs 表示。常數事件仍用字面值，執行期才知道的事件時間走 s14；不為了省指令自動推進 QICK 的 `ref_time`。

同時拿掉額外的宣告一致性檢查和 Repeat 的 `advance_ref`。哪類操作改 reference，見 [ADR-0083〈Timeline 只存結尾，與 reference 分開〉](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)；現行時間證明和實際排程的分工見 [〈Runtime end 與範圍證明〉](../adr/0083-program-macros-and-timelines.md#runtime-end-與範圍證明)。

## 先在編譯期縮小 join

舊 lowering 會先把每個 Branch case 的時間重建到 register，再兩兩取 max，每次 max 用 9 條 ALU 指令（SUB、ABS、2×ASR、2×SUB、3×ADD）。化簡只會在變數項完全相同時保留常數較大者，或用獨立區間找出能支配全部的 case。Advisor 提議改用差值上下界剔除被支配的結尾，另把 runtime max 減成 4 條。使用者指出 Branch 結尾只是自動 join，要求替多個線性式設計共用算法。

Fork／join、Branch 結尾、Repeat、pulse 與 readout 結尾的彙整，當時都改走同一種 max。先攤平，提出公共部分，再用差值剔除不可能勝出的分支。剩 k 支才要 k−1 次 runtime max，當時提議每次用 `d=x−y; m=d ASR 15; r=d AND m; max=x−r`。這要 `m` 是完整符號遮罩，本文沒有記差值的適用範圍；這段提案不是現行 lowering。

例如三條線的結尾為 e+L(i)+40、e+L(i)+M(j)、e+2·L(i)，其中 L 在 60..256、M 在 0..80。提出 e+L(i) 後，因為 L−40 至少為 20，常數 40 不必拿來比較。餘下 max(M(j), L(i)) 只用一次 runtime max、4 條指令；原做法兩次 max、18 條。

## 為什麼用軸而不是整張表

使用者起初提議用有方向的範圍和獨立 ID，通常以 loop 名作 ID；同 ID 的值不獨立。Advisor 加上偏差區間來容納非仿射值，卻丟了逐點關係，讓兩個既有測試失敗。選表在 129 與 43 交替，本應通過非負檢查，估出的下界卻是 −40，因而被非負檢查拒絕。同一 loop 的兩張反向表逐點取 max 恆為 100，另給新 ID 後，WAIT slack 從 31 變成 131。

改為沿同一軸逐點存偏差，並讓同一 loop 的運算保留 ID，修掉這兩例，但跨 loop 仍要保留關係。例如 `body=max(left+40, right)` 若重命名成獨立 ID，證明就忘了 body≥left+40，ADC 尾端上界從 30 升到 50。保留符號式再分配，可得 `max(0, min(30, left+70−right))`，上界才回到 30。

使用者先提 n 軸的 n 維可能值，再指出每軸只存自己的一維值就能表達相同關係。最後選擇「軸 → 分量」：已知可能值的軸存一維 numpy 陣列，只知範圍的軸存係數；常數為固定 ID、大小 1 的 `const` 軸。來源變數只有一軸，與計算出的變數同型，不必回推到原始變數才計算。線性式是從變數到變數的計算，join 的對象是變數。加、減與常數倍按軸對齊；獨立軸上下界可直接相加，得精確範圍。同一已知軸（另可含 `const`）上的 max／min、ceil、定點換算可逐點算；跨軸的 ceil 或定點換算則加一個只知範圍的誤差軸。軸與 register 綁定不算運算式節點。

### 先比較極值節點，最後選 Abs

最初打算把跨軸 max／min 留成極值節點，同方向的巢狀節點攤平；交替 max／min 則會隨程式增長而加深，所以子節點是變數或相反方向的極值節點。夾逼對只保留一支下界最高的分支當下界，逐軸包絡當上界，使用者認為退化太快。改提保留上界最高的 m 支，其餘併成殘差包絡 R；證明下界只看保留支，上界另計 R。若有保留支支配 R，便可丟掉 R，節點仍精確。夾逼對是 m=1 的特例。

兩個節點相加最多有 (m+1)² 個候選。先按各支上下界做 O(n) 篩選，再對剩下的分支兩兩相減；一次相減成本按各軸長度之和，不是乘積。當時估 m=8 的最壞情況約 6,500 次比較，每次運算為毫秒級；m=16 約 83,000 次，每次運算約 0.1 秒。因此先選 m=8、候選 K=81。交替 max／min 的葉節點最多為 (m+1)^深度，因此暫定 D=2、總葉節點上限 81。超過就收合最深子節點，只要求保留支不高於真值，下包絡作保留支，另有一支併入 R。這些初值原擬按實測編譯時間與收合頻率再調。用全網格逐點剪枝成本會隨網格變大；依 loop index 比較斷點需條件跳轉，當時估一次約 40 cycle。

同日使用者改選 Abs，提議讓變數當葉節點，`Abs(x)+y` 當有兩個子節點的內部節點，直接對齊底層做法。`Abs(x)+y` 等於 `max(x+y, −x+y)`，而兩個運算式相加時並列 abs 項，不必先展開分支乘積。改成線性部分加 Σ cₖ·|xₖ|，cₖ 是可以為負或 1/2 的有理數。max(a,b) 和 min(a,b) 是 (a+b)/2 加或減 |a−b|/2；相應分子為偶數，除 2 精確。正規化時 |−x| 與 |x| 共用，合併相同項的係數；已知正負號就化回線性部分。

一次只求一個節點的範圍，使用者因而傾向放寬上限並考慮快取。求範圍時才按共用軸切成連通塊，在各塊內用分支定界決定 abs 正負。當時每塊上限是 20 個正負號未定的項，超過用區間；結果按節點快取，支配判斷的相減式以正規化結構作 key。原 m、K、D、R 和葉節點收合方案不再採用。兩個方案都只影響證明精度，不影響排程真值；依當天的提案，runtime join 仍要算出並物化 max；換證明表示法不會替換當時另提的四指令序列。

## 為什麼 s14 不等於自動推進 reference

調查 QICK tProc v2 RTL（`80753a9c5`）發現：s0..s15 讀不到 ref，s11（`s_usr_time`）是截成 32 位的 abs−ref；`inc_ref` 把 32 位增量零擴展再加到 48 位 ref，只能前進；`set_ref` 只能寫 2³² cycles 內的值。TIME 不寫 s14（`s_out_time`），REG_WR 才會寫；port write 沒有 `@t` 時使用 signext32(s14) 加入隊時的 ref。可查 `qcore_reg_bank.sv` 的暫存器讀寫，`qproc_ctrl.sv` 的 ref 更新，以及 `qproc_dispatcher.sv` 的 port write 時間。因此不能先推進 ref、離開循環再還原。

使用者擔心一般常數 timestamp 變多指令。比較後，常數仍用字面值 `@t`，舊 `advance_ref=False` 已把尾端寫進 s14，和 QICK 原生 sweep 的 `set_timereg` 相同；只把原本就要在執行期算的事件直接排到 s14，從每個事件 2 條指令加 1 個 data register 降到 1 條且不占 data register。編譯器記住 s14 的內容，下一事件若共用基準便只寫差值。

顯式推進也能省指令。Integration `a63e1dbf1` 上編譯單一 timeline，sweep 長度 delay 後放 3 個 pulse；用當時的 `delay_timeline` 得 35 條指令、7 個 register，用 `delay` 則為 24 條、4 個 register，事件可用 `@0`、`@28`、`@56`。但 ref 是共用的，推進後其他尚未 join 的 timeline 的常數時間會變成 runtime。使用者堅持由作者決定何時推 ref。原名 `delay_timeline` 改 `timeline_inc`、`sync` 改 `delay_by_timeline`，不用 `extend`／`move_ref`；名稱含 delay 的方法都推進 ref。

## Repeat 與 IR 展開

在 lane 06 `f318fd448` 重現了 register 次數的 `advance_ref=False` 循環：233 條指令、32 字 DMEM，同段 `True` 只要 45 條。當時 `UnrollLoopPass` 以時間窗口扣除 body 指令成本決定展開份數，卻只認常數 `TIME inc_ref`。False 沒有這條指令，餘量被算成不正而展開到上限 32 份，帶 32 字 dispatch table（入口 `TEST r10 - #32`）。

- 給 IR 加 timeline 長度標注會把 IR 綁到上層機制，使用者有疑慮。
- `CarriedUpdate` 讓 IR 顯式知道跨圈 register 增量，合併每兩圈只省一條，卻要補償 dispatch 入口。
- 採用 s14 時間指針，每圈做 `s14 += 圈長`。每圈 body 兩條，與 True 一樣。IR 按硬體語意把字面值 `s14 += #c` 和 `TIME inc_ref #c` 同樣計入窗口；若增量來自 register，當時提案是視窗口為未知而不展開。展開時也不合併 s14 更新。

Repeat 不再收 `advance_ref`。只有進入時循環 timeline 結尾為 0，且 body 最外層最後一步對該 timeline 呼叫 `delay_by_timeline()`，當時才擬編成常數 `inc_ref`；其他情況用 s14。這是當時提案，不是現行指令保證；現行 Repeat 的限制見 [ADR-0083〈Fork／join 與 Repeat 邊界〉](../adr/0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)。這是因為該操作把結尾歸零，不必寫一套不配置資源的分析或重跑 preprocess，也避開自訂 Macro 的副作用。代價是 `sync` 在 body 中間的巧合定點也照變數尾端處理。Branch case 內推進 ref 的操作在 build 時報錯。

## 哪些機制不值得做

使用者最後選擇讓 `TimelineProgramV2` 的 `declare_gen`、`declare_readout` 照 QICK 原生行為由後宣告覆蓋，作者負責。因為一致性檢查需要 owner 追蹤、typed normalization、宣告查詢 API 與 parity 測試，還會發展到拆 `resources.py` 的 DMEM mixin，不值得做。

相反地，下面四個當時尚無實驗使用的機制仍屬合理用法，使用者決定保留。行數是按函式邊界估計；不用時四者都沒有 runtime 成本。

| 機制 | 當時估計的產品碼 | 用到時的成本 |
| --- | --- | --- |
| Repeat 變數尾端 | 約 +250 行 | body 從 2 條增到 5–15 條，每個循環約 3 個 register |
| Readout config runtime 切換 | 0，QICK 原生 | 與發兩次相同 |
| k=8 定點換算 | 約 +292 行 | 每次 7–12 條指令 |
| 不經 DMEM 的合流重建 | 約 190 行，原骨架已有 | 舊做法每次 max 9 條 |

## 當時待驗證的問題

- 實作前要查 QICK pulse 是否和 `trigger(t=None)` 一樣支援用 s14。QICK 0.2.436 的 `asm_v2.py` 已記 `set_timereg`、`inc_timereg` 和 trigger 的用法。
- RTL 顯示絕對時間超過事件時間便觸發，與官方 TRM 說遲到事件不會出現不同，當時沒有模擬驗證。
- IR 的 `TimeInst` 當時把 TIME 記成會讀寫 s14，與 RTL 不符。`dead_write` 把 s0–s14 視為 volatile，`TimedMergePass` 在 s14 讀寫前 flush，所以只是保守；預計和新接線一起修。原生 QICK Macro、raw `asm_inst` 寫 s14 及 Branch 合流會使 s14 游標失效，清單是否完整仍待實作驗證。
- Two-qubit heralding 的 chevron 用 16 個 register 編譯失敗，收尾時 9 個 register 是 timeline 結尾。這次改法有望減輕壓力，但分支疊在 heralding 之上，無法先給它用。

比較的原始編譯腳本與逐輪決定未入庫。IR 窗口選法、排程估算、合併與 TIME 語意可從 frontmatter 所列的 IR 程式和當時快照核對。
