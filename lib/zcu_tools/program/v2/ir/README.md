**讀者：** framework-dev。從 QICK ASM 查 IR 編譯、優化前快照和連結後的時序分析。

# Program V2 IR

| 要改的邊界 | Owner |
| --- | --- |
| QICK `prog_list`、labels、metadata 與 flat IR 互轉 | [`IRLinker`](linker.py) |
| Flat IR 切區塊、區塊建樹、樹降回區塊 | [`IRLexer`／`IRParser`](factory.py) |
| 指令、operands 和 QICK 欄位 | [`instructions.py`](instructions.py)、[`io_instructions.py`](io_instructions.py)、[`operands.py`](operands.py)、[`instruction_fields.py`](instruction_fields.py) |
| IR tree 與 clone scope、label 配置 | [`node.py`](node.py)、[`labels.py`](labels.py) |
| 時間與指令當量估算、liveness | [`analysis.py`](analysis.py)，pass 優先使用共用 helper |
| 結構展開與分派表 | [`dispatch.py`](dispatch.py)、[Pipeline](#pipeline) |

## Pre-optimization compile snapshot

編譯成功後，`prog.compiled_stream` 回傳 [`CompiledStream`](compiled_stream.py)。`records` 依原編譯順序保存優化前的指令、label 和 metadata；`p_addr` 是優化前 PMEM word offset，不是最終跳轉地址。零 word 的 marker 可與其他 records 同址。每次讀 `CompiledRecord.instruction` 都取得 detached deep copy；大量解讀時每筆讀一次再預解碼，不在逐 lane 迴圈反覆複製。舊快照不受重新編譯影響。若需真正重編，先設 `binprog = None` 再 `compile()`，不是只呼叫可能命中快取的 `compile()`。在沒有 compiled binary 時讀快照會拋 `RuntimeError`。

| Marker | 編譯器提供的資料 |
| --- | --- |
| `SOURCE_START`／`SOURCE_END` | `name` 是 module 的診斷名或 native pulse 來源。巢狀事件用最內層來源。原生 pulse 用 tag 或 `native:pulse:<ordinal>`，原生 pulse 從 1 計，有 tag 的呼叫也占一個序號。Module 用 `source_scope(name)`，內部 pulse 不占原生序號；實際重編重置 scopes 和序號。 |
| `LOOP_START`、`LOOP_BODY_START`、`LOOP_BODY_END`、`LOOP_END` | `native=True` 代表外殼由 QICK 指令實作，含初始化、sweep 更新、還原和回邊。Body markers 分別在 counter 初始化後和更新／回邊前，`LOOP_END` 在整個外殼後。 |
| `CONTROL_LABEL` | `label` 是 author label，在對應的 machine label 前同址，兩者可有不同名字。 |
| `CONTROL_JUMP` | `target` 為 author label，`conditional` 為 bool，`test` 為條件測試名稱或 `None`。Marker 在整段跳轉實作的第一個指令前。Raw ASM 不提供 marker。 |

Native `LOOP_START` 提供已解析的 counter `counter_reg`、圈數 `n`、`range_hint=None` 和 `sweeps`。`sweeps.registers` 按 canonical register address 索引；`sweeps.waves` 按 WMEM word address 與 field index 索引，field 順序與 [WMEM 分析輸入](#compiled-timing-analysis) 相同。每個欄位有解析後的整數起始 `start` 和每圈增量 `step`；內層 IR loop 的 maps 為空。查表 loop 另提供 `tables[wave_address][field_index] = dmem_offset` 和 `register_tables[register_address] = {"offset": dmem_offset, "values": words}`。`words` 是原順序的 signed int32，長度為 `n`。掃描點 0 用 WMEM／register 初值，點 `i > 0` 才讀旋轉後的 DMEM `dmem_offset + i - 1`。內容相同的表可以指向同一個 offset。編譯器把等距的表改成固定步長時，該欄位或 register 只列在 `sweeps`；波形欄位的步長是零時，兩邊都不列，值就是 WMEM 初值。條件見 [Program V2〈掃描值的 register 與 DMEM〉](../README.md#掃描值的-register-與-dmem)。該 loop 的各張表每圈獨立更新，即使這發沒播放波形；最後更新讀回第一點。[`ProgramResourcesMixin`](../resources.py) 配置兩類 native 表。[`MarkedOpenLoop`／`MarkedCloseLoop`](../macro/structure.py) 記錄各 loop 的 metadata 並執行收尾更新。

[`IRCompileMixin`](base.py) 在優化前擷取快照，binary 編成後才發布。它移除診斷來源、作者控制與帶 `native=True` 的 loop annotations，不移除實際機器指令或 labels。非 native 的結構 loop／branch 仍進 IR parser；`TIMING_BOUNDARY` 走 anchor/link 路徑。快照與模擬消費端的責任見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。

## Compiled timing analysis

用同一次編譯的 `prog_list`、`labels` 和 `timing_layout`。需要讀 DMEM 的程式另外傳 `compile_datamem()`；需要看波形硬體字才傳 `compiled_wmem(prog)`。不傳記憶體不代表補零。

```python
from zcu_tools.program.v2.ir import CompiledTimingInput, analyze_timing, compiled_wmem

analysis = analyze_timing(CompiledTimingInput(
    prog.prog_list, prog.labels, prog.timing_layout,
    dmem=prog.compile_datamem(), wmem=compiled_wmem(prog),
))
```

`prog` 是已編譯的 `TimelineProgramV2`。`TimingLayout` 由 link 後 `body_start`／`body_end` 和含 reps 的外到內 loop axes 組成。Producer 用 `TIMING_BOUNDARY` 標 body，不從 opcode 或指令數猜。Pipeline 用不可移除的 label anchors 保留邊界，最後恢復 metadata。這些屏障可改變指令布局，不改變排程的輸出。Loop axes 為 shots 標座標，實際路徑仍由指令決定。

[`analyze_timing`](compiled_timing.py) 回傳按執行順序排列的 wave-port writes、data-port masks 和 trigger edges，含實體 tProc port、linked address 與絕對排程 cycle。Wave 事件可為 ADC config 或 flat-top 的一段，不等於一個 Module。Reference 從 cycle 0 開始，WAIT 不推進 reference。`body_end` 不含 QICK shot 外殼；shot 結尾取下一個 `body_start` 的 reference，最後一發則取程式終止時的 reference。較晚的 port 事件或 ADC 視窗可以在這個 reference 之後。分析也可看第一發前的輸出。

DMEM 使用零基 word address。WMEM 是零基 waveform address 到六個 unsigned words 的 mapping，順序 `freq, phase, env, gain, length, conf`，寬度 `32/32/24/32/32/16` bits。分析私下追蹤執行中的寫入；`wave_words` 只回 WPORT 實際輸出的六個字，不轉物理單位。不傳 WMEM 則為 `None`。有效的讀取、已知跳轉／時序、裝置暫存器如 Resync 的 s11 和錯誤條件，見 [`CompiledTimingInput`、`analyze_timing`](compiled_timing.py)。分析唯讀，不推 waveform 或 ADC 的物理結束，不模擬 CPU latency 或量測值，也不能代替 gain／frequency consumer 測試。驗收責任見 [ADR-0083〈IR analysis 與驗收責任〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#ir-analysis-與驗收責任)與 [Module 的 compiled timing 驗收](../modules/README.md#compiled-timing-驗收)。

## Pipeline

`IRCompileMixin.optimize_asm()` 用 [`make_default_pipeline`](pipeline.py)。原生與 module lowering 已能發出可執行的 ASM，`disable_all_opt=True` 略過優化。[IR pass 案例](../../../../../docs/reference/ir-pass-behavior.md) 示範部分 pass 的觸發與保留條件。

`IRPipeLine` 依序切 chunk、優化 chunk list、parse、優化樹、unparse、去掉結構 markers，再優化 chunk list 並 flatten。`IRParser.unparse` 是合法 `IRNode` 根節點的降階入口，包括 pass 產生的 `IRDispatch`。普通 `IRLoop`／`IRBranch` 可 parse／unparse round-trip。`AbsChunkPass` 只轉單一 block；`AbsChunkListPass` 可看鄰接和跨 block 引用。`AbsIRTreePass` 採 post-order：回 `None` 試下一個 pass，回新節點則由 pipeline 再走該子樹。要估未展開的 body，在自己的 transform 開頭讀取，不接手遞迴。

### Output offsets and scheduling windows

TIME 推進 reference，不替 s14 建立或殺死定義。無 `@T` 的 port write 用 s14；不得移掉跨 TIME 後仍會使用的 s14 write。這是時序語義，不是拿 `@T` 剔除每個 instruction 的 `reg_read`。Timeline 產生 s14 的方式見 [Runtime event time](../../README.md#runtime-event-time)。

[`UnrollLoopPass`](passes/loop/unroll.py) 用 `IRLoop.n` 區分靜態次數與 register 次數，不從外殼猜圈數。排程窗可從 literal `TIME inc_ref` 或 literal s14 增量估計；register 增量的窗未知，不據此做 time-margin unroll，各複本仍保留增量。要計指令數，計優化後的 stream，不計 QICK 產生的暫時 self-copies。

[`TimedMergePass`](passes/timeline/timed_merge.py) 的 docstring 說明 literal reference increment 如何折進 `@T`，以及使用 s14、WAIT 或其他無法透明通過的指令何時 flush。只清除純 self-copy 的條件見 [`DeadWriteEliminationPass`](passes/dataflow/dead_write.py)。[`ZeroDelayDCEPass`](passes/timeline/zero_delay_dce.py) 只移除低階 literal `TIME inc_ref #0`，不以零延遲為由丟 register 時間、`set_ref` 或顯式 `Nop`。

## Pass 不變量

- `Operand.regs()` 只列涉及哪些 register；讀寫由 instruction 的 `reg_read`／`reg_write` 決定。
- `MetaInst` 在 flat／chunked 結構層，不放入 `BasicBlockNode.insts`。固定 dispatch stubs 保留物件與 PMEM word 數；含 `HERE`／`NEXT`／`SKIP` 的 block 也不可改位置計算所依賴的內容。
- `IRLoop.body` 是整次 iteration，不能假設 counter update 在最後。`IRBranch.cases` 是 `IRNode`，可直接是 basic block 或巢狀結構。
- 結構 region 外不能跳入或取內部 label 的地址，包含 parent 跳進 nested child。條件 `JumpInst` 不和 `-op` 寫在一行；先用 `TEST` 更新 flag，再以 `JUMP` 測試。
- `s15`（含 `s_addr` alias）是 lowering scratch，不能當 branch compare 或 dispatch selector。

## Serialization boundary

[`IRLinker.position`](linker.py) 按指令 word 數計算地址和 assembler line，回傳 views，不釘住 payload 的快照。`link` 寫 `P_ADDR` 和 `LINE`，不輸出 `ADDR_INC`。WAIT 占兩個 words，不可用指令筆數當地址。在 QICK 指令 dict 看到 `CMD` 連同 `LABEL`，那是引用或取址；本層的定義走 `meta_infos` 中 `kind="label"` 的獨立資料，不把它當指令。`from_dict` 缺必填 key 拋 `KeyError`，解析失敗拋 `ValueError`。輸出遵循 QICK assembler 的欄名（例如 `DST`），也要帶 `WW`／`WP` 等副作用。

[`needs_big_jump(pmem_size)`](hw_semantics.py) 用 `pmem_size > 2048` 選透過 s15 的跳轉；小 PMEM 用直接 label jump。Loop lowering 和 [branch lowering](passes/control_flow/unpack_branch.py) 共用此條件；後者傳 `PipeLineConfig.pmem_capacity`。判斷用板卡容量，不用編成後的實際用量。條件跳轉若經 s15，先把目標位址寫入 s15，再執行更新 flag 的 `TEST` 和讀該 flag 的 `JUMP`。硬體細節查 [tProc V2 ASM reference](../../../../../docs/reference/tprocv2-asm-notes.md)；Program 不把 assembler 接受的 shift operand 當作硬體可執行的 shift count，見[打包的 data-memory lookup](../README.md#打包的-data-memory-lookup)。
