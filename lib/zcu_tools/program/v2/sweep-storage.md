**讀者：** framework-dev、lab-author、agent。核對掃描值如何佔用 register 與 DMEM，以及自訂 macro 的寫入限制。

# 掃描值的 register 與 DMEM

宣告掃描與發射 module 的範例見 [Program V2 的查表掃描](README.md#查表掃描)。硬體時間如何取整，見 [Timeline 取整](README.md#timeline-取整)。

**規則。** `MyProgramV2` 和 `TimelineProgramV2` 用同一套規則替掃描配置 register 和 DMEM，依序決定三件事，各點送到硬體的值不變：

1. 沒有指令讀的值不配置。同一個 loop 的查表時間加延遲、扣推進量或取最大值時，只對結果的整數 cycles 判斷是否需要儲存。
2. 取整成硬體字後，相鄰點的差固定，就在 loop 收尾加這個差，不放 DMEM 表。這只改儲存方式。即使輸入或中間結果等距，`TableParam` 仍逐點取整，不提前套用線性掃描的步長截斷。頻率、gain 和時間都適用，例外見下文。
3. 相同的資料共用一份，條件見下表。

第 1 條只管編譯期的時間。已宣告的波形可能由執行期算出的位址播放，所以沒有直接播放的波形仍會更新。

| 兩份掃描資料 | DMEM 表 | Register |
| --- | --- | --- |
| 同 loop，每點都相同 | 共用 | 共用 |
| 同 loop 的時間，只差一個指令放得下的常數（−2²³ 到 2²³−1 cycles） | 共用 | 共用，常數寫在指令裡；指令不能加常數時，先算到暫存 register |
| 不同 loop，內容相同 | 共用 | 分開，因為更新時機不同 |
| 有任何一點不符合以上關係 | 分開 | 分開 |

線性掃描的起點和各 loop 步長都相同時，也共用 register。

等距的值在下列情況仍放 DMEM 表：

- 波形的 `env` 和 `conf` 欄位，而且各點不全相同。QICK 的 loop 收尾不會加這兩欄。
- Body 可能寫 WMEM 時的所有波形欄位。讀表會把欄位恢復成該點的值，加固定差不會。QICK 和本 package 以外的 macro class 都當成可能寫 WMEM，包括 `Pulse` 等內建類別的子類。
- 時間 register 從最後一點再加一次差會超出 signed 32-bit 時。QICK 的收尾會先多加一次，再回到第一點。

作者只能改寫自己要來的 register。直接寫 `r3` 這類實體名稱，可能改到編譯器放的掃描值。作者自己要的資源永遠獨立，因為作者可能改寫它：每次 `add_reg` 都拿到自己的 register，除非用 `allow_reuse=True` 借用既有的；每次 `add_dmem` 和 `LoadValue` 都拿到自己的 DMEM 區段。編譯器只替 QICK 和本 package 裡確定只讀時間的 macro 共用 register。自訂子類在 `preprocess` 取得的 register 一律獨立。

兩種 Program 都按每次發射隔離編譯器管理的時間、operand 和查詢紀錄。重用同一個自訂 macro 時，作者欄位指向的物件仍然共享。若 `translate` 需要這次發射的資料，在 `preprocess` 用 `self.cache = {"start": start}` 建立新容器。寫入既有的 `self.cache["start"]` 會讓後一次發射覆蓋前一次的值。

同一個 loop 與跨 loop 的時間在哪裡合併，見 [ADR-0083〈Runtime end 與範圍證明〉](../../../../docs/adr/0083-program-macros-and-timelines.md#runtime-end-與範圍證明)。原值已在 register 裡也不改變這個分工。DMEM 不夠時拋 `TProcMemoryError`。[`ProgramResourcesMixin`](resources.py) 決定時間和波形掃描能否用固定步長，並配置 register 和 DMEM。[`MarkedOpenLoop` 和 `MarkedCloseLoop`](macro/structure.py) 提供波形欄位的硬體限制，記錄各 loop 的更新目標並在收尾執行更新。`TimelineProgramV2` 用 [`RuntimeEnd`](_timeline_runtime.py) 和 [`CycleTable`](table_param.py) 表示編譯期的時間。

直接繼承 `MyProgramV2` 的 Program 沿用 QICK 的時間算法，它比較整段掃描的範圍，不逐點比較。因此會推進 reference 或記錄 channel 結尾的查表時間拋 `TypeError`，要改用 `TimelineProgramV2`：`delay`、`delay_auto`、`pulse` 的起點與長度，以及 ADC `trigger` 的起點。查表的頻率、相位和 gain 可以用。`pulse_by_reg` 和 `send_readoutconfig` 不記錄結尾，起點可以用查表。起點只在直接加進程式的 pulse 和 trigger 上檢查；自訂 macro 在自己內部再執行的 pulse 若起點早於前一個輸出的結尾，檢查不到。

`wait` 的指令只能寫一個常數，所以兩種 Program 都沿用 QICK，取查表或線性掃描的最大值，不逐點等待。

**依據。** 使用者 2026-12-20 裁定，包括所有 Program 用同一套規則，見[掃描值存放方式的比較](../../../../docs/discussions/2026-12-20-swept-value-storage.md)。把外來的 macro class 當成可能寫 WMEM，是 designer 代裁，使用者未覆核。
