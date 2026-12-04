# `zcu_tools.program` — QICK integration

**Last updated:** 2026-12-04，從 YAML 載入板子 profile

**讀者：** framework-dev。QICK 整合、程式建構與 acquisition 依賴速查。

這份筆記整理 `lib/zcu_tools/program` 對 QICK 的實際依賴，目的是讓後續開發能快速定位「應該看哪個 QICK 類別/方法」，而不用每次從頭追。

## Program 層定位

`acquisition.py` 擴充 QICK 的 `AcquireMixin`，負責 acquisition 的型別封裝、逐 shot 遮罩、提前停止與 round hook。`v2/base.py` 定義 v2 program 基底 `MyProgramV2`；它使用這些 acquisition mixin，但負責的是 v2 program 結構，兩者不是同一種 base。`v2/timeline.py` 的 `TimelineProgramV2` 繼承 `MyProgramV2`，提供原生作者 hooks，提供可選的具名 timeline，所有指令共用既有 IR 管線與 acquire 擴充。`ProgramResourcesMixin` 提供 dmem 配置及 readout route 保護。

`v2.builder.TimelineBuilder` 記錄宣告、線性動作、巢狀 repeat／branch 與最外層往後跳轉。`build()` 產生 `TimelineProgramV2`，不取數或依賴 experiment runtime。

`MyProgramV2` 只透過 [`SimulationAcquireMixin`](v2/simulation/README.md) 接入模擬。模擬專用的邏輯、參數與型別留在 `program.v2.simulation`。Lab 用共用的取數介面，不傳模擬專用參數。依 [ADR-0072〈真實 acquire 與模擬邊界〉](../../../docs/adr/0072-module-boundaries.md#真實-acquire-與模擬邊界)，Program 其他模組不得直接 import `zcu_tools.simulate` 或 `zcu_tools.simulators`。既有的框架禁令仍禁止 mixin 依賴 `zcu_tools.simulators`。

## YAML compile profiles

`load_soccfg(path)` reads a UTF-8 board YAML file and delegates to
`build_soccfg(profile)`, which accepts a decoded mapping without doing I/O.
Both return a detached `QickConfig`. Neither selects a model, creates an
acquisition SoC or connects to hardware. Every profile field is required,
including QICK software metadata and tProc revision; the builder never substitutes
the installed version. Invalid or missing fields raise `ValueError` with dotted
paths such as `generators.0.fs_mult`. Unknown fields are rejected, including
redundant derived clocks, so a supplied `f_dds` cannot contradict the clock ratios.

The complete ordinary and mixmux8/PFBv4 examples live in
[`zcu_lab/simulation_envs/profiles/`](../../../zcu_lab/simulation_envs/profiles/).
Tests own independent YAML fixtures under `tests/program/profiles/`.
The root contains `board`, `sw_version`, `fw_timestamp`, `refclk_freq`,
`extra_description`, `tprocs`, `generators`, `readouts`, `rf` and `mux`.
`refclk_freq` and tProc clocks use MHz. `tprocs` preserves explicit QICK processor
metadata, including memory sizes, pins and clocks. `rf` supplies `dac_power` and
`clk_groups`; the builder supplies its per-converter entries.

Each item in `generators` or `readouts` defines one channel, in QICK channel
order. Items supply their QICK capability fields and positive integer clock ratios.
The caller writes each channel's wiring; the builder does not infer connections
from channel order.

| Item | Required wiring fields | Meaning |
| --- | --- | --- |
| Generator | `dac`, `tproc_ch`, `tmux_ch` | Two-digit DAC name, nonnegative wave-output port, nonnegative tmux selector or `null` |
| Readout | `adc`, `tproc_ctrl`, `tmux_ch` | Two-digit ADC name, nonnegative control wave-output port or `null`, nonnegative tmux selector or `null` |
| Readout | `trigger_type`, `trigger_port`, `trigger_bit` | `dport` or `tport`, nonnegative trigger port and bit |
| Readout | `tproc_ch`, `b_phase` | Readback input at least -1, positive phase bit width or `null` |

Nullable fields must still appear in YAML. `null` means that connection or
capability is absent, so the builder omits its key from the QICK channel entry.
`tproc_ctrl: null` describes a readout without tProc control, as used by PFB.
`tmux_ch: null` describes an unshared wave port without a selector.
Readback `tproc_ch: -1` means no readback input; the output keeps the -1 value.

`fs = refclk_freq * fs_mult / fs_div`.
Generator DDS divides fs by `interpolation`; logical fabric divides fs by
`fabric_div`, while RF fabric divides fs by `rf_fabric_div`. These separate
fabric ratios preserve the existing compile profile. Ordinary readout DDS divides
fs by `decimation`, and output divides DDS by `samps_per_clk`. Readout `coupling`
is RF metadata. Other capability fields pass to QICK without clock overrides.

`mux` is an explicit list, empty for an ordinary board. Each block selects one
unused `gen_ch` and ordered unique `ro_chs`, and supplies `generator` and `readout`
capabilities. Selected generators use the mux interpolation. PFB output divides
ADC DDS by `pfb_nch / 2`, so `pfb_nch` must be positive and even. Output-side PFB
DDS uses this output clock; input-side DDS retains the ADC DDS clock. Selected
readouts must already have `tproc_ctrl: null`, or the builder raises `ValueError`
at `mux.N.ro_chs`. The builder assigns `pfb_port` in `ro_chs` order. It preserves
each readout's explicit trigger wiring and `b_phase`; `mux.readout` supplies no
`b_phase`. RF converter settings do not change when a logical channel becomes mux/PFB.
These mappings describe virtual compile capabilities, not an attached board.

The builder checks converter and wave-port consistency before returning:

- Each generator must have a unique `dac`.
- Readouts sharing an `adc` must derive identical RF entries for `fs`, `fs_mult`,
  `fs_div`, `decimation`, `f_fabric` and `coupling`. The builder creates one
  `rf.adcs` entry per ADC name, and one `rf.dacs` entry per DAC name.
- Generator `tproc_ch` and non-null readout `tproc_ctrl` share one wave-output
  namespace. A port has either one user with `tmux_ch: null` or users with
  distinct non-null selectors. Mixing null and non-null selectors is invalid.

A conflict raises `ValueError` at the later user's dotted field path.
`program.wave_ports` owns the sharing rule. The profile builder applies it to
all board channels; compiled simulation applies it only to declared channels
and retains its instruction-level diagnostic.


## Native acquisition

`acquire(soc, rounds=1, ...)` returns physical IQ in ADC declaration order,
with final axis `[I,Q]`. It retains QICK's `remove_offset` policy and native
`threshold`/`angle` projection. Projection returns excited fraction in I and
zero in Q, using QICK's angle sign, offset and equality rules.
Callers supply native projection options explicitly in ADC declaration order.

Host classification uses `acquire_summed` with read axes, not an acquire option.
`centroid3_classifier(cfg, ro_ch=...)` returns detached g/e/f calibration
from native Pulse or Mux cfg by ADC number. Missing calibration, wrong type and
unknown ADC raise ValueError. It never reads the live library.

## Registered shot masks

Use `register_shot_mask_source(consumed_reads, source)` on a program or
`TimelineBuilder`. The declaration maps ADC channel numbers to zero-based physical
read indices. For each completed round, the source receives only its declared
reads as float64 `(points, reps, reads, 2)` IQ divided by integration length,
without IQ-offset subtraction. It returns a bool `(points, reps)` array. Sources
run in registration order, and a shot is kept only if every source returns True.
Program registration rejects non-integer or negative indices. Builder records
its explicit registrations and transfers them at build. A module can register
its own sources through `Module.register_shot_mask_sources(prog)` after the
program assembles the body.

The integrated result and round hook omit consumed reads and any ADC with no
remaining reads. They keep the other ADCs and reads in declaration and trigger
order. Each point is the sum of the kept length-normalized IQ, after the usual
`remove_offset` correction, divided by all reps across completed rounds, not
the number of kept shots. `get_raw()` still returns physical integer buffers
with all triggers. `get_shot_result()` instead returns the unfiltered integer IQ
of visible reads in `(points, reps, reads, 2)` order, plus the round's bool mask.
With no sources, the mask is all True and the native averaging path is unchanged.
Native `threshold` projection and decimated acquisition reject programs with
registered sources. `check_shot_mask_options` applies the same rejection
before a caller starts acquisition or retries. Summed acquisition passes the
mask to the reducer.

## Summed acquisition

Pass one `acquisition.ShotReducer[State]` as `reducer=` to
`acquire_summed(soc, reducer=..., rounds=1, step_rounds=False, **qick_options)`.
The framework calls `start(points)` once per acquire and stores its return value.
`points` is the product of the non-rep loop sizes, or 1 with no sweep. Additive
reducers start with float64 zeros shaped `(points, *axes)`.
Each completed round calls `add(state, shots, mask)` and replaces the state with
the return value. The framework calls `output(state)` for round hooks and the
final result, without averaging. It restores the point dimensions to give
`(*point_dims, *axes)` and detaches the array from the reducer's state.

The `shots` mapping keys are ADC channel numbers. Consumed reads and mask-only
ADCs are omitted. Each float64 array has shape `(points, reps, reads, 2)`. Values
are integer ADC integrals divided by the integration length, without IQ-offset
subtraction. Non-reps loops are flattened in C order. The bool `(points, reps)`
mask marks kept shots and is all True when no sources are registered.
Reducer outputs must be float64 `(points, *axes)` with a fixed shape and no
empty axes. Invalid outputs raise ValueError with expected and actual values.

Hardware and simulation share this processing and accumulation path. Cancellation
discards incomplete rounds and preserves completed sums. Other modules report an
interrupted round through `EarlyStopMixin._stop_interrupted_round()`, which ends
the round loop without setting the caller's Stop flag. `EarlyStopMixin.finish_acquire()`
raises `StoppedPartialAcquireError` if acquisition stopped before any round completed
([ADR-0083](../../../docs/adr/0083-program-macros-and-timelines.md)).
Hardware stepped acquisition returns None at
preparation, then `finish_acquire()` returns the summed ndarray. Simulation keeps
its existing stepped-acquisition rejection. Explicit `threshold`, `angle` and
`herald` options are rejected. Native `acquire` retains its IQ contract.

`v2.shot_sums(prog, axes)` resolves reads after compilation. Each `v2.Classify`
axis contributes a one-hot vector, while `v2.IQ` contributes
`(1, I, Q, I², IQ, Q²)` in that order by default. `v2.IQ(read, order=3)`
appends `(I³, I²Q, IQ², Q³)` for a ten-component axis. Use one cubic axis
on the terminal read to compute g/e separation SNR and skew from the same
completed-round sums used for live updates. The reducer sums ordered outer
products over kept shots. The first IQ component counts those shots. See
[per-point shot SEM](../analysis/README.md#逐點-shot-sem) for how analysis uses
raw sums from a single default IQ axis.
Two default IQ axes give a `(points, 6, 6)` array, including each
read's second moments and their cross moments. Classify uses a detached explicit
classifier or the readout cfg's classifier. Both `Classify` and `IQ` with `tone=None` select a pulse
readout or their mux readout's only tone. Multi-tone mux requires a zero-based cfg
tone position and lists available positions on error. Pulse axes require
`tone=None`. Circle requires GE Post radius and emits
g/e/other; linear emits g/e; centroid3 emits g/e/f. Classification boundaries match
`v2.modules.readout.classification_processor`.

`v2.IQ(read, offset_corrected=True)` subtracts the same QICK DC offset from I
and Q after normalization, before forming the six quadratic components.
Use it as the only axis for one Pulse or single-tone Mux read, with one ADC
and one integrated read per shot. For a static PFB, QICK must configure the
ADC registers for the active acquire. If they are missing when the reducer
consumes a round, it raises `RuntimeError`. Edge counting, extra axes, cubic
moments and shot masks are rejected. Other axes and native `acquire` are unchanged.

For a mux readout whose cfg contains only its participating tones, pass
`v2.mux_iq_sums(prog, read)` to `acquire_summed`. It returns
`(*point_dims, tones, 6)` in cfg tone order, not ADC order. Each tone has its
own six corrected sums and can be decoded with `v2.split_sums`. The program
must have one unconditional integrated read per shot on each of those ADCs,
with no extra ADCs, edge counting or shot masks. This opt-in uses the existing
required-raw simulation path, not a second pass after a compact mean. Count
and moments describe only completed rounds.

Timeline read labels use emit tags, falling back to module names for untagged
emissions. Missing or ambiguous labels
raise ValueError listing available labels. Explicit tags retain QICK's global
compile-time uniqueness check and RuntimeError, including collisions with native
timed macros. Branch paths may share an untagged module name when each selected
read keeps the same ADC-local index, ADC channel, frequency, integration window,
phase and cfg classifier. Generator gain and waveform may differ: a zero-gain
`PulseReadout("r1", cfg, gain=0.0)` retains its generator time slot and ADC trigger.
The timeline compiler requires equal counts on every ADC at each Branch exit
and author label. It fills QICK's per-shot acquisition layout with physical
counts, including reads consumed by mask sources. Build the program, construct
`shot_sums`, then acquire. The reducer uses logical indices and counts after
those reads are removed. Missing labels or unequal indices or ADC settings
raise ValueError naming the cases and the differing item. Triggers in Repeat or
between a jump and its target label remain unsupported on selected ADCs. Other
ADCs may still use control flow. The reducer checks source trigger coverage
against the physical layout on each selected ADC and rejects opaque triggers
rather than guessing a read index.
`v2.split_sums(sums)` requires a final six-component IQ axis and uses only
count, ΣI and ΣQ to return counts and complex conditional means. Other lengths
raise ValueError. Zero counts stay zero, and unmeasured NaN counts stay NaN.
Both give NaN means without divide warnings.
`v2.split_cubic_sums(sums)` requires a ten-component IQ axis and returns the
counts and uncentered per-shot moment arrays used by SNR analysis.

`v2.chain_sweep_sums(prog, read)` selects a tagged or untagged `PulseReadout`
inside one fixed body `repeat` of at least 16 reads. The selected ADC must
have no other triggers. The reducer sums moments from kept dwells across
rounds. Feature definitions, array layout and validation are in the
[`chain_sweep_sums` docstring](v2/chain_sweep.py).

`v2.thermal_chain_sums(prog, read)` selects exactly 16 consecutive reads of
one PulseReadout, unrolled or in one fixed Repeat. Its 108 columns
contain shot count and 107 sums: all 16 I/Q read means, R1 self moments,
all 15 adjacent pairs and the three early long-lag pairs (R1,R3..R5).
Each pair retains all four cross components. The reducer sums kept reps across
completed rounds without averaging or applying analysis weights. The caller owns thermal
relaxation and the absence of drives or extra waits within the shot. The three
thermal-chain ro_optimize experiments set K through relax_delay and retain every
adjacent pair for offline scoring; the reducer does not choose the best setting.

`v2.chain_cycle_sums(prog, read)` selects one `PulseReadout` owner whose 16 reads
per shot form one thermalised `(D R R)^8` cycle per rep, either unrolled or as two
reads in a fixed Repeat of eight. The selected ADC must have no other triggers.
The reducer maps each kept cycle to 65 numbers and accumulates their per-point
augmented sums across rounds. Slot layout and validation are in
the [`chain_cycle_sums` docstring](v2/chain_cycle.py).

`v2.rpi_sums(prog, read)` 將每個 rep 當作一個獨立 Rπ cycle，
只加總保留的 cycle，回傳 35 欄摘要。Lag 1..15 只在 cycle 內配對，
統計量跨 reps 與 rounds 累加。多 setting 必須使用 `reps_innermost=True`。
Caller 排程 Rπ、設定 `relax_delay=0` 並校準 π。Rep 之間的斷流不影響 lag，
reducer 無法偵測 cycle 內未出現在輸入的物理斷流。
固定 H=1 的 metadata 由總 reads／segment 次數恢復單段長度，不能合併不同長度。
欄位與建構限制見 [`rpi_sums` docstring](v2/rpi.py)。

Build first, then resolve labels and call
`sched.run_acquire_summed(program, soc, reducer=..., rounds=...,
options=RunOptions(converter=...))`.
The optional converter receives both cumulative and final reducer outputs.
It owns any normalization and signal-slot shape. Without a converter, Schedule writes the output unchanged.
Retry, progress and stop conditions follow the other Schedule run methods.
See [Stop and retry](../experiment/v2/runtime/README.md#stop-與-retry) for Schedule's stop and retry rules.

## Shot time

`shot_time_s(rounds=..., reps=..., shot_lengths_us=..., relax_delay_us=...)`
從各 sweep 點的 shot 長度與共同 relax 計算完整 acquisition 的 shot 秒數。
輸入時間單位為 µs，rounds 與 reps 為正整數；不計 acquisition 固定開銷與 flux ramp。
`PulseReadoutCfg.nominal_duration_us()` 以 `pre_delay + waveform.length + post_delay` 估算 readout 的 generator 結尾。
此估值不含 ADC 視窗或時脈取整。Timeline readout 不等待 ADC 才開始後續 pulse，但每個 shot 收尾仍等待所有 ADC。
後一個 trigger 帶 timeline 時，同 ADC 視窗重疊或無法證明不重疊會在編譯期報錯。純原生 trigger 保留 QICK 行為。
整數 request 的[單輪 pacing](v2/simulation/README.md#round-pacing)由 `program.v2.simulation` 負責，不經 `shot_time_s`。

## Conditional readout

Declare separate read labels for herald and terminal emissions. One readout
module may be emitted twice with distinct emit tags. Every herald class is kept:

```python
from zcu_tools.program.v2 import Classify, IQ, shot_sums, split_sums

reducer = shot_sums(prog, [Classify("herald"), IQ("terminal")])
sums = prog.acquire_summed(soc, reducer=reducer, rounds=2, progress=False)
counts, means = split_sums(sums)
ground_counts = counts[..., 0]
conditional_iq = means[..., 0]
```

The last axis stores count, sum I and sum Q for each herald class. Classifier
and IQ axes remain in the requested order. Ground conditional means divide
the accumulated IQ sums by ground counts, so rounds with more ground shots
carry more weight. Zero accepted shots produce NaN means. No shot is removed
from the stored class totals. Raw integer transport sums remain available via
`get_raw()`, including every read.

Decimated acquisition keeps native traces and software-round averaging.
Nonempty `herald` raises ValueError because post-selection needs integrated
shots.

## 主要依賴面

- `ImproveAcquireMixin` 直接擴充 `qick.qick_asm.AcquireMixin`，是 `program` 層最核心的 QICK 接點。
- Accumulated acquire 在寫入 chunk 前拒絕超過預期的累計 shots，拋出 `program.acquisition.AcquisitionContractError`。訊息包含預期 shots、先前已收 shots、本次 shots、各 channel 的 IQ 列數與從 0 起算的 round index。錯誤 chunk 不寫入、不裁切，先前 raw chunks 保留，不發布未完成的 round。
- 主要加值分成三類：
  - 型別友善封裝（`TypedAcquireMixin`）：補強 `acquire()` / `acquire_decimated()` / `get_raw()` 等回傳型別。
  - 提前停止（`EarlyStopMixin`）：透過單一 `cancel_flag` 在 `finish_round()` 內中止後續 rounds；accumulated acquisition的內部reps進度走共用`progress_bar.make_pbar` factory，GUI ambient factory與terminal fallback使用同一生命週期，正常或停止都會close並移除暫時進度項。
  - 每輪 callback（`RoundHookMixin`）與 joint-ADC shot reduction（`ImproveAcquireMixin`）。`round_hook(round_count, raw, cancel_flag)` 只收到 completed round，可呼叫 `cancel_flag.set()` 表示不開始下一 round。

## `AcquireMixin` 行為對照（常見踩點）

- 生命週期：
  - `acquire()`/`acquire_decimated()` 先建立 `acquire_params`，再進入 `prepare_round()` + `finish_round()` 迴圈。
  - `finish_acquire()` 負責 rounds 聚合（accumulated 或 decimated）。
- 擴充掛點：
  - `RoundHookMixin.finish_round()`：每 completed round 呼叫 `round_hook`，輸入增量摘要資料與同一個 stop flag。
  - `ImproveAcquireMixin._process_accumulated()`：更新 shot reducer state 或計算遮罩平均，其餘委派原生 IQ／threshold 路徑。
- 相容性關鍵：
  - 擴充層維持 `AcquireMixin` 的 `extra_args` 傳遞模式，避免破壞原生 acquire 參數流。

## soccfg 摘要顯示（`describe_soc`）

- `describe_soc(soccfg)`（`soc_summary.py`）是 `print(soccfg)`（QICK `QickConfig.description()`，很長）之外的精簡替代：generator / readout 各一張表，每列一個 channel，欄位為 type / 物理 port label / sample rate / max pulse 或 buffer length。
- port label（如 `0_230`）採 ZCU216 RF-DC 慣例 `block_(tile+228)`（DAC）/ `block_(tile+224)`（ADC），是 board-specific 假設，故 **只支援 ZCU216**，其他 board 直接 `raise NotImplementedError`（fast fail），不靜默產生誤導標籤。

## 快速查表（需求 -> 優先看哪裡）

- 想改「每回合後做什麼」：先看 `ImproveAcquireMixin` 各 `finish_round()`，再對照 `AcquireMixin.finish_round()`。
- 想改「accumulated 輸出格式」：看 `ImproveAcquireMixin._process_accumulated()` 與 `AcquireMixin._average_buf()`。
- 想改「時間軸或原始資料格式」：看 `AcquireMixin.get_time_axis()`、`get_raw()`。
- 想改「執行控制（early stop）」：看 `EarlyStopMixin.acquire()` 的 `cancel_flag` 參數與 `finish_round()`。

## Runtime event time

Timeline runtime 事件直接用 s14 保存輸出 offset，不另配事件時間 data register。
Pulse、ConfigReadout、Trigger 在 preprocess 後以 `t_regs['t'] = 's_out_time'` 交回 QICK expand。
同基準的下一事件只加差值。原生 macro／raw 寫 s14 或 branch 合流後會重新載入基準。
一般 Repeat 用 s14 作時間指針。TIME 更新獨立的 reference clock，不讀寫 s14。

## QICK ASM dict 注意事項

- 在 QICK asm v2，label definition 和 label reference 都可能使用 `LABEL` key，但需要靠 `CMD` 區分：
  - label definition 通常是只有 `LABEL`、沒有 `CMD` 的 dict。
  - `jump()` / `cond_jump()` 會產生 `{"CMD": "JUMP", "LABEL": ...}`。
  - `call()` 會產生 `{"CMD": "CALL", "LABEL": ...}`。
  - 大 program memory 模式可能先用 `REG_WR` + `SRC: "label"` / `LABEL` 寫入 `s15`，再用 `ADDR: "s15"` 跳轉。
- IR parser 以 `CMD` 區分 label 的用途。有 `CMD` 時保留 instruction 並把 `LABEL` 視為 reference；只有 label definition 才建立標籤。

## IR pass 維護注意事項

- `IRBranch` 只有 `cases: list[IRNode]`，不含 `insts`；有 `insts` 的是 `BasicBlockNode` / `BlockNode`。
- `UnrollLoopPass` 依 `IRLoop.n: Union[int, Register]` 決定是否可展開；`n` 為 `Register` 時無法靜態展開，不要從 QICK loop control 指令猜 iteration count，除非後續已建立可靠的 typed instruction model。
- `ZeroDelayDCEPass` 只刪除 lower-level `TIME C_OP=inc_ref LIT=#0` 這類 reference-time zero increment，不刪 tagged、register-driven、`set_ref` 或 `NOP`。
- `TimedMergePass` 將 literal `TIME inc_ref #N` 吸收入下游指令的 `@T` 欄位（`TimeOffset += pending_lit`）。`PortWriteInst`/`DportWriteInst`/`WmemWriteInst` 等帶 `@T` 的硬體寫入指令可吸收；不帶 `@T` 但不讀寫 `s14` 的同類指令則透明通過（不中斷累積）；只有讀寫 `s14` 或 `WaitInst` 才會強制 flush。

## 原始碼出處

### 本專案中的對應實作

- `lib/zcu_tools/program/acquisition.py`
- `lib/zcu_tools/program/v2/base.py`
- `lib/zcu_tools/program/__init__.py`

### QICK upstream（.venv 來源）

- `/.venv/lib/python3.13/site-packages/qick/qick_asm.py`
  - `class AcquireMixin`
  - `acquire()`, `acquire_decimated()`, `prepare_round()`, `finish_round()`, `finish_acquire()`
  - `_average_buf()`, `_apply_threshold()`, `get_raw()`, `get_time_axis()`
- `/.venv/lib/python3.13/site-packages/qick/__init__.py`
  - `QickConfig`, `AveragerProgram`/`RAveragerProgram`/`NDAveragerProgram` 匯出入口

## 維護建議

- 若 QICK 升版後 `AcquireMixin` 介面變動，優先比對：
  - `acquire_params` 欄位名稱
  - `finish_round()` 回傳語意（是否仍為「還有下一 round」）
  - `_average_buf()` 的輸入 shape 假設
- `EarlyStopMixin._finish_accumulated_round` 鏡射 QICK `AcquireMixin.finish_round` 的 accumulated branch，因為上游 loop 沒有提前退出的 seam。QICK 升版時，維護者須人工對照上游 `AcquireMixin.finish_round` 並移植相關變更。維護者也須透過現有公開介面的測試驗證 acquisition 與 early-stop 行為。
- 改變 mixin 組合時，以 `tests/program/test_acquisition.py` 的公開取數案例驗證完成輪次、round hook 與取消行為。
