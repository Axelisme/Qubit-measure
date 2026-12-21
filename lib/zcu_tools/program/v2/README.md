**讀者：** lab-author、framework-dev、agent。建置 QICK V2 Program、選擇掃描方式，並查編譯與取數契約。

# Program V2

## 原生寫法與具名 timeline

用 [`TimelineBuilder`](builder.py) 錄製序列，或繼承 [`TimelineProgramV2`](timeline.py)，在 `_initialize(cfg)` 宣告資源，在 `_body(cfg)` 發射。兩種寫法可混用原生 QICK 操作和 [module](modules/README.md#原生寫法)。跨層分工見 [ADR-0083〈Builder 與 Schedule 的職責〉](../../../../docs/adr/0083-program-macros-and-timelines.md#builder-與-schedule-的職責)；實際呼叫見[實驗作者指南](../../../../zcu_lab/v2/experiment-authoring.md#timeline-program-與-schedule-取數)與 [Rabi core](../../../../zcu_lab/v2/twotone/rabi/amp_rabi/core.py)。

| 要查什麼 | 入口 |
| --- | --- |
| Build、編譯設定、資源重複宣告 | [建構與資源](#建構與資源) |
| Timeline、排 pulse 和 ADC、推 reference | [放置事件與推進 reference](#放置事件與推進-reference) |
| 分支、固定或 register 次數迴圈、往後跳 | [控制流與守衛](#控制流與守衛) |
| 每發 trigger 數、QICK 讀取配置 | [每發讀取數](#每發讀取數) |
| 掃描值佔多少 register 和 DMEM | [掃描值的 register 與 DMEM](#掃描值的-register-與-dmem) |
| 各種掃描的取整、結尾證明 | [Timeline 取整](#timeline-取整)、[時間證明與 shot 收尾](#時間證明與-shot-收尾) |

### 建構與資源

`TimelineProgramV2` 不持有 experiment cfg。建構傳 `soccfg`，`reps` 預設 1；每發外殼用 `final_wait=0`、`final_delay=relax_delay`。`initial_delay` 預設 1.0 µs，明確不用等時傳 `0.0`，不接受 `None`。首發等待不從 `relax_delay` 或實驗 cfg 推導，見 [ADR-0083〈首發等待屬於 Program〉](../../../../docs/adr/0083-program-macros-and-timelines.md#首發等待屬於-program)。Builder 可接編譯選項如 `reps_innermost=True`，布林控制選項以 keyword 傳入。關閉錄製區塊後才 `build()`，開始編譯就凍結，即使編譯失敗也另建 Builder。把取數選項留給 acquire。

手寫用 `declare(module)` 和 `emit(module, timeline=..., tag=...)`；Builder 在第一次 emit 時記下所需宣告。錄製或編譯後不要修改 module 或 cfg。Program 局部宣告與 module 複用的分工見 [ADR-0083〈Program 基底與 module owner〉](../../../../docs/adr/0083-program-macros-and-timelines.md#program-基底與-module-owner)。

Generator／ADC 的重複宣告沿用 QICK 後宣告覆蓋。需要阻止後續再次宣告時，呼叫 [`protect_readout_routes`](resources.py)，module 不會自行啟用。Register 名稱或地址衝突會列出兩個 module。超過 tProc 記憶體時拋 `TProcMemoryError`，可從 `zcu_tools.program.v2` 匯入；`memory` 是 `pmem`、`wmem` 或 `dmem`，`used` 和 `capacity` 以 word 為單位。

### 放置事件與推進 reference

具名 timeline 保存相對 QICK reference 的結尾，`default` 也是 timeline，不是 reference。`with timeline(name)` 只改省略名字時的選擇；明確指定的名字優先。`timeline_inc` 只延長所選結尾；傳 register 名稱時，值是非負 tProc cycles，不是 µs。`delay_by_timeline` 才依所選結尾推進 reference；原生 `delay`／`delay_auto` 仍推 reference。`DelayAuto` module 的放置限制見 [Module lowering](modules/README.md#原生寫法)。兩類時間如何相減見 [ADR-0083〈Timeline 只存結尾，與 reference 分開〉](../../../../docs/adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)。

帶 timeline 的 `pulse`、`trigger`、`send_readoutconfig` 以所選結尾加 `t` 排定；`send_readoutconfig` 把 timeline 結尾移到設定落點，不再加設定長度或 ADC window。Readout 如何把播放和 ADC 尾端分開，見 [Readout configuration](modules/README.md#readout-configuration)。沒有選出 timeline 的原生操作沿用 QICK。原生 `pulse(t="auto")` 接在具名查表 pulse 之後時，以同一個 generator 在該點的實際結尾排程。`pulse_by_reg` 若選到 timeline，須交配對的 [`SelectedPlayback`](modules/README.md#pulse-length-tables-and-selected-playback) 關係。

普通 pulse 在同 generator 播放重疊會報 `pulse overlap`，換 timeline 也一樣。後一個 trigger 帶 timeline 時，必須證明不碰到同 ADC 前一視窗。前一個原生 `t=None` 或任一 Branch 出口留下未知 ADC 結尾時，後續同 ADC 的具名 trigger 無法通過檢查；未知標記不捏造 shot 收尾的 runtime 結尾。純原生 trigger 不新增具名 timeline 的等待保證。

### 控制流與守衛

| 方法 | 如何選擇 |
| --- | --- |
| `fork(source, into=...)`、`join(*sources, into=target)` | 從共同結尾開始平行排程，寫完各線再合併結尾。合併不會補 padding 或推 reference。 |
| `with repeat(name, n, *, timeline=None, range_hint=None)` | 用非負整數或既有 count register。register 不可和 counter 同名。零圈不發射 body；Builder 仍記錄 body 的宣告，初始化資源不等於發射。 |
| `with branch(by=..., align_timeline=..., timeline=None) as cases` | 用 `cases.case(index)` 指定零基掃描點。沒寫的是空 case。`align_timeline=True` 合併所有 case 的最大結尾，`False` 用實際 case；兩者都只執行選中的 case。 |
| `label`、`jump`、`cond_jump` | 在 `_body` 最外層跳往後面的 author label，不能跳入 Repeat 或 Branch。`cond_jump` 接受 `Z`／`NZ`／`S`／`NS`；operand 與 build 診斷見 [`TimelineProgramV2.cond_jump`](timeline.py)。 |

Fork、join 和 Repeat 的同步責任見 [ADR-0083〈Fork、join 與 Repeat 邊界〉](../../../../docs/adr/0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)。Case 和 Repeat 只看母結構允許的 timeline 及局部 fork；離開後局部名字失效。Repeat 入口和回邊不會自行同步。省略 register count 的 hint 只略過 generator 回邊的同 channel 重疊證明，ADC 回邊仍須證明不重疊。若最大圈數小於 2，兩項回邊檢查都省略。要讀編譯後固定圈數、counter 與 writer metadata，用 [`fixed_loop_indices`](timeline.py)，它不新增頂層 sweep 軸。

無條件 `jump` 後只能放 label，直到有可達入邊的 label 使路徑恢復。合流只保留各入邊共有的名字；若要各路徑按自己的結尾推 reference，要在抵達 label 前各自作 `delay_by_timeline`。合流的等值要求見 [ADR-0083〈往後跳轉與 label 合併〉](../../../../docs/adr/0083-program-macros-and-timelines.md#往後跳轉與-label-合併)。`_body` 外的跳轉沿用 QICK。

Branch case 內即使巢狀 Repeat，也不能經 Program owner 推 reference。並行 module children 受同一[守衛](../../../../docs/adr/0083-program-macros-and-timelines.md#並行序列與-reference-守衛)。Raw `asm_inst` 和自訂 `Macro.translate` 不走 timeline 記帳或這個守衛，作者須保證時序。

### 每發讀取數

Build 後的 `ro_chs[ch]["trigs"]` 已是每發實體讀取數；`set_reads_per_shot` 核對，不覆寫。Register 圈數只有在 `range_hint` 兩端相等時才當固定次數。Branch／label 的每發等數與非固定 Repeat 的限制見 [ADR-0083〈每發 ADC 讀取數〉](../../../../docs/adr/0083-program-macros-and-timelines.md#每發-adc-讀取數)；需要觀察可見的 readout 或處理 raw trigger，見[取數與 readout observation](#取數與-readout-observation)。

## 查表掃描

在 Builder 或 `_initialize` 用 `add_table_sweep(name, values)` 建頂層 loop 並取回 `TableParam`。要線性掃描則用 `add_sweep(name, spec)`；要在同一條 loop 多帶一組值，直接建 `TableParam(name, other_values)`，不要再宣告 loop。兩種 sweep 都按宣告順序由外到內，也可掃同一 waveform 的不同欄位。只需用索引逐點選值時，直接宣告 `add_loop` 並配 [LoadValue](modules/README.md#dmem-tables)。值的型別、長度和算術限制見 [`TableParam`](table_param.py)。NumPy 序列先用 `.tolist()` 轉成內建數字。模組接受哪些掃描見[建構參數與 table sweeps](modules/README.md#constructor-overrides)。

```python
from zcu_tools.program.v2 import PulseReadout, TableParam

freq = builder.add_table_sweep("freq", freqs_mhz)
gain = TableParam("freq", gains)
builder.emit(PulseReadout("readout", readout_cfg, freq=freq, gain=gain))
```

範例用尚未 build 的 `builder` 和 native `PulseReadout.Cfg`。兩張表都要與 loop 等長。每點的硬體字要符合以該物理值獨立編譯的純量。頂層 loop 與 QICK 編碼規則見 [ADR-0083〈查表掃描與 QICK 協定〉](../../../../docs/adr/0083-program-macros-and-timelines.md#查表掃描與-qick-協定)，DMEM 旋轉表與 register metadata 見 [IR 快照](ir/README.md#pre-optimization-compile-snapshot)。

比較 linear/table parity 時，先以 `get_pulse_param(..., as_array=True)` 或 `get_rounded` 取實際線性點，再在同一 profile 驗證純量回編的字。Gain 等截斷取整欄位可能差一個最小單位；等浮點參數不保證等硬體字。

### 掃描值的 register 與 DMEM

**規則。** `MyProgramV2` 和 `TimelineProgramV2` 用同一套規則替掃描配置 register 和 DMEM，依序決定三件事，各點送到硬體的值不變：

1. 沒有指令讀的值不配置。查表時間加延遲、扣推進量和取最大值，都先在編譯期逐點算成整數 cycles。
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

同一個 loop 的查表時間合併後，結果一律在編譯期逐點算好，再照上面的規則決定放哪裡。原來的值已在 register 裡時，也不改在板上比較。DMEM 不夠時拋 `TProcMemoryError`。[`ProgramResourcesMixin`](resources.py) 決定時間和波形掃描能否用固定步長，並配置 register 和 DMEM。[`MarkedOpenLoop` 和 `MarkedCloseLoop`](macro/structure.py) 提供波形欄位的硬體限制，記錄各 loop 的更新目標並在收尾執行更新。`TimelineProgramV2` 用 [`RuntimeEnd`](_timeline_runtime.py) 和 [`CycleTable`](table_param.py) 表示編譯期的時間。

直接繼承 `MyProgramV2` 的 Program 沿用 QICK 的時間算法，它比較整段掃描的範圍，不逐點比較。因此會推進 reference 或記錄 channel 結尾的查表時間拋 `TypeError`，要改用 `TimelineProgramV2`：`delay`、`delay_auto`、`pulse` 的起點與長度，以及 ADC `trigger` 的起點。查表的頻率、相位和 gain 可以用。`pulse_by_reg` 和 `send_readoutconfig` 不記錄結尾，起點可以用查表。起點只在直接加進程式的 pulse 和 trigger 上檢查；自訂 macro 在自己內部再執行的 pulse 若起點早於前一個輸出的結尾，檢查不到。

`wait` 的指令只能寫一個常數，所以兩種 Program 都沿用 QICK，取查表或線性掃描的最大值，不逐點等待。

**依據。** 使用者 2026-12-20 裁定，包括所有 Program 用同一套規則，見[掃描值存放方式的比較](../../../../docs/discussions/2026-12-20-swept-value-storage.md)。把外來的 macro class 當成可能寫 WMEM，是 designer 代裁，使用者未覆核。

## 型別與 cfg 契約

[`utils.is_qick_param()`、`QickParamLike`](utils.py) 同時供 runtime guard 與型別收窄，不各自 cast 第三方 stubs。`SweepCfg` 要求有限且與 expts 一致的 start、stop、step。`RangeCfg` 只要求有限的 start、stop，不含點數，端點可遞增、遞減或相等。兩者的物理單位由使用端決定。Cfg 複製、覆寫和型別分工見 [Module constructor overrides](modules/README.md#constructor-overrides)。

`MyProgramV2.add_pulse` 在 QICK 轉換前查 `[-1, 1]`。純量或 `QickParam`／`TableParam` 運算後的範圍超界時，拋 `ValueError` 並列 pulse、generator、實際及允許範圍。Host 逐點傳給 constructor 的純量由 `Gain` 驗證，超界點以 `ValidationError` 拒絕、不進取數。兩條路徑的錯誤不必相同。Mux 的 `declare_gen(mux_gains=...)` 不走 `add_pulse`；`MuxReadoutTone.gain` 在建構與賦值時驗證。

## Pulse 表示的輸出尺度

切換 `const`、`flat_top` 和 `arb` 又要保留理想峰值時，原 gain 乘原表示的 `pulse_output_scale`，再除以新表示的比例。從 `zcu_tools.program.v2` 匯入 [`pulse_output_scale(soccfg, gen_ch, style)`](output_scale.py)，查與 DDS `const` 的比值；flat-top 回傳 ramp 與平台的較大峰值，單獨查平台用 `flat_top_plateau_scale`。不含較低的實際 envelope 峰值、gain word 量化或場積。這是編譯前的表示換算；[Simulation output amplitude scale](simulation/README.md#output-amplitude-scale) 解讀已量化的字，不再套一次此比例。Generator 設定的 owner 見 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)。

## 呼叫端 YAML 編譯設定

離線建構 `soccfg` 用 [YAML compile profiles](../README.md#yaml-compile-profiles)。要知道絕對頻率落在哪個 PFB 輸入 bin，用 [`pfb_channel(soccfg, ro_ch, frequency_mhz)`](mocksoc.py)；不要預先 folding 或轉成 DDS offset。裝置、路由與 SoC 的接線見 [Simulation acquisition](simulation/README.md)。

## 取數與 readout observation

`reps` 和 `rounds` 要用正整數，bool 不算。取數輸出、逐發 mask 和 reducer 選法見 [Program acquisition](../README.md#native-acquisition)。已編譯的 Program 可以用 [`observe_readouts(prog)` 或 `observe_readout_paths(prog)`](readout_observation.py) 查看 readout provenance、Trigger 順序與 scope，不需自行剝 compiler wrappers。這是靜態觀察，不是 runtime trace。前者走訪每個 case 和 Repeat body 一次；後者保留可行的 selector／case 組合與空 case。同 selector 的多次 Branch 共用 case index；`repeat_counts` 由外到內，整數為固定次數，字串為 count register。

### Mux IQ sums

**規則。** 在建置 `MuxReadout` 前依需要的順序選 active tones，build 後把 [`mux_iq_sums(prog, read)`](mux_iq.py) 傳給 `acquire_summed`。每 tone 的六矩從同批已完成的校正 shots 計算，讓平均與其線性投影 SEM 共用一份資料。輸出 `(*point_dims, tones, 6)` 跟 cfg tone 順序，不按 ADC 編號排序。每個 tone 只做一次無條件積分；拒絕額外 ADC、edge counting 和 shot mask，不算跨 tone 外積。各 ADC 的積分長度和當輪 offset 見 reducer 的 docstring。模擬用[同輪 required raw](simulation/README.md#raw-materialization)，不從第二批 shots 配 compact mean，也不要求兩條路徑用同 seed 得到相同 IQ。

**依據。** 使用者 2026-11-22 裁定點平均要呈現其不確定度，2026-11-23 覆核採用同批逐 tone 校正矩的方案。[Mux 逐 tone 校正 IQ 矩與 R11](../../../../docs/discussions/2026-11-22-mux-iq-moments-and-r11.md) 記的是覆核前的方案與取捨。公式見[逐點 shot SEM](../../analysis/README.md#逐點-shot-sem)。

<a id="timeline-rounding"></a>

## Timeline 取整

具名 timeline 的事件起點與各次操作的結尾各向上取整到 tProc cycle。若未取整的結尾為 `R + f`，`R` 為整數，加 post-delay `t` 後取 `R + ceil(f + t)`，不先取整 `f`。近整數換算容差為 `rel_tol=1e-12`、`abs_tol=1e-10`。靜態 waveform 和 ADC 長度先用有理數時鐘比換算，再把 post 納入結尾取整。原生時間轉換沿用 QICK nearest，線性 sweep 沿用 start rounding 與 step 截斷。

`delay`、`delay_auto`、`timeline_inc`、pulse `t`、`pre_delay`、`post_delay` 與 `trig_offset` 接受查表時間。查表 length 保留 generator cycle 格點。具名 duration 逐點 ceil；原生 delay、可還原成查表時間的 ADC 結尾和 native channel follower 沿用 QICK 轉換。若 trigger 起點已不能還原成查表值，但有 runtime 時間表示，ADC 結尾用 runtime ceil。這不是 `t=None` 的未知標記，不會從未知起點造出結尾。不把上一份表沿用到新寫入的非查表結尾。

Runtime 跨 generator 格點長度以 `ceil(n*W/256)` 作上界換算，`W` 和 shifts 的選擇見 [`_timeline_runtime.py`](_timeline_runtime.py)。500 µs 內合法長度至多晚 1 µs；更長不沿用此誤差界。中間值要符合 signed32，已知時刻與結尾須在 `[0, 2**31)`。同格點不發換算指令。這不新增任意 length register 或 ADC runtime length API。

`TimelineProgramV2.get_time_param(tag, "t")` 回傳量化後的時間（µs）。常數回傳 `float`，線性掃描回傳 `QickParam`。編譯期已知且能用單一 loop 表達的非等距時間回傳 `TableParam`。查表時傳 `as_array=True` 可依點序取得陣列。只有執行期才知道的時間，以及不能用單軸表表示的非仿射時間，仍拋 `RuntimeError`。

## 時間證明與 shot 收尾

排程依實際真值，不用證明上界代替；未知時間及 `range_hint` 的責任見 [ADR-0083〈Runtime end 與範圍證明〉](../../../../docs/adr/0083-program-macros-and-timelines.md#runtime-end-與範圍證明)。`range_hint` 是作者保證的整數閉區間，不加硬體檢查。已知 producer bounds 配合實體 channel 結尾和路徑約束。依軸 ID 對齊後由 [`_timeline_expression`](_timeline_expression.py) 求 `Abs` 式的極值，不展開 sweep 的笛卡兒積。每個連通塊未定號的 `Abs` 項超過預算時改用區間界，不改真值。`LoadValue` 的證明從當輪實際執行 lookup 後才存在。Runtime 事件接 s14，見 [Runtime event time](../README.md#runtime-event-time)。

Body 同步具名結尾及無有限上界的實際 ADC 結尾；有限 ADC tail 留給 shell WAIT。依 [ADR-0083〈收尾 WAIT 與 slack 護欄〉](../../../../docs/adr/0083-program-macros-and-timelines.md#收尾-wait-與-slack-護欄)，從每條路徑扣除已消耗時間後才取界。常數剩餘量不警告；可證明的 slack 等於 `relax_delay` 仍只警告，超出才拒絕。不能用保守界拒絕。實作見 [`TimelineBook.check_shell_wait`](_timeline_state.py)。[WAIT 驗收案例](../../../../tests/program/v2/test_timeline_wait.py) 比較共同軸抵銷後的精確 slack，及未知時只報上界。

## IR 與硬體對齊

[IR README](ir/README.md) 說明快照、linking 和最佳化。要獨立量算已連結指令的 event、body end 與 shot end，使用 [Compiled timing analysis](ir/README.md#compiled-timing-analysis)。模擬則讀[優化前快照](simulation/README.md#compiled-request-builder)，不重走 module lowering。

### 打包的 data-memory lookup

tProc v2 ALU 只用 shift count 的低四位，包括 register operand。`LoadValue` 因此把高位 slot 的擷取拆成至多 15-bit shifts。值域及空表契約見 [DMEM tables](modules/README.md#dmem-tables)，回歸案例見 [LoadValue 壓縮閾值](../../../../tests/README.md#loadvalue-壓縮閾值)。

## 頻率 word 解碼

用 [`utils`](utils.py) 的 cfg-based decoder 解 scalar、paired 或 array words。從 `PulseReadoutCfg` 只拿通道、mixer frequency 和 Nyquist zone，不改 cfg。`readout_freq_words` 編碼需直接提供這些硬體設定。已有硬體資料時，`generator_frequencies_from_words` 接已取整的物理 mixer 頻率；`readout_frequencies_from_words` 用同形狀的物理 reference 找最近的 ADC DDS image。模擬如何選 reference、何時拒絕 raw word，見 [Compiled request builder](simulation/README.md#compiled-request-builder)。

## Macro 與資源

[`MetaMacro`](macro/meta.py) 用 `regs` 指出要解析為 canonical register 的欄位。Info 其他欄位不解析；`record_meta` 在當前位置記 metadata，不發 ASM。大 PMEM 的跳法由 [IR hardware semantics](ir/README.md#serialization-boundary) 統一。

[`ProgramResourcesMixin`](resources.py) 的 `add_dmem()` 回傳 Program 共用 buffer 的 word offset；`compile_datamem()` 回傳 QICK 用的一維 `np.int32` array，無資料時回 `None`。遠端傳輸由 [`MyProgramV2`](base.py) 轉成 built-in `list[int]`，保留 signed int32 bit pattern。Lookup、候選播放及 Arb 取樣的作者入口見 [Module README](modules/README.md)。
