**讀者：** framework-dev。將編譯好的 QICK Program 接到模擬 SoC，或維護 request、round 和取數 transport。

# Program V2 simulation

[ADR-0072〈真實 acquire 與模擬邊界〉](../../../../../docs/adr/0072-module-boundaries.md#真實-acquire-與模擬邊界) 規定模擬只能由 mixin 接入，Lab 不傳模擬專用取數參數。[ADR-0083〈Compiled snapshot 與 simulation 入口〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口) 規定快照到取數的分工。[ADR-0094〈Integrated raw〉](../../../../../docs/adr/0094-simulation-readout.md#integrated-raw) 分開 raw 介面與實際取樣的 owner。

## 接上 Program

框架 `MyProgramV2` 已有模擬入口。原生 QICK v2 `AveragerProgramV2` 則把 `zcu_tools.program.v2.simulation.SimulationAcquireMixin` 放在既有 Program base 之前。原生入口已驗證 QICK 0.2.436，不承諾其他版本；可對照 [`ReadoutProgram` 與 `SimReadoutProgram`](../../../../../tests/program/v2/simulation/test_native_acquisition.py) 的完整宣告、播放與取數。

```python
class SimulatedProgram(SimulationAcquireMixin, ExistingProgram):
    pass
```

建構用環境的 `soccfg`，`acquire` 或 `acquire_decimated` 傳配對的 `soc`。只有 [`SimulationSoc`](soc.py) 轉換 request；其他 SoC 沿用原生 QICK transport。兩種模擬模式都不接受 `step_rounds=True`，在建立 request 或耗用 RNG 序號前拒絕。禁止對作用中的 Program 或 binding 重入。同步呼叫結束或失敗時釋放 request 與取消查詢，保留最後已發布結果。

### Build and own an environment

Program 不選物理模型。用 [Simulators〈Environment ownership〉](../../../simulators/README.md#environment-ownership) 查 `SimulationEnvironment` 的 SoC／裝置組合、可信 Python builder 及清理責任；要單獨驗證取數格式，可從 [White-noise 環境 builder 範例](../../../../../zcu_lab/simulation_envs/white_noise/README.md) 建立 `env`。把 `env.soccfg` 交給 `TimelineBuilder`，錄製 readout 後 `build()`，再用 `prog.acquire(env.soc)` 和 `prog.get_raw()` 取平均與最後完成輪的逐發 IQ。White-noise 的數值與 seed 派生見 [`WhiteNoise.execute`](../../../simulate/white_noise.py)。GUI 資源移交另見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](../../../../../docs/adr/0064-process-startup.md#啟動腳本交付的資源歸-gui)。

[`SimulationSoc`](soc.py) 用 `routes` 綁 `(generator, ADC)`，`drive_generators` 允許不接 ADC 的 DAC 發射。編譯只挑用實際宣告的通道，不靠名字猜物理角色。不在程式端添一套物理接線。

### Admission 與背景編譯

[`SimulationBinding.acquire(cancel=...)`](binding.py) 先取得單次呼叫的 admission，再以 caller 的只讀 Stop query 呼叫 `SimulationCallbacks.wait_ready`。沒有 caller query 就傳 `None`。之後才跑 `on_begin`、取零基 RNG 序號、建 request。Wait／`on_begin` 失敗時不耗用序號、不呼叫 `on_end`；取得序號後的失敗不回收序號。背景編譯由組裝端明示呼叫 `env.start_warmup()`，不是取得 admission 時才啟動。依 [ADR-0097〈背景編譯〉](../../../../../docs/adr/0097-simulation-environment.md#背景編譯)，Stop 只結束當次等待，暖機失敗仍可按需編譯。若量測要排除暖機等待，見 [Simulators〈Background compilation〉](../../../simulators/README.md#background-compilation) 的 `env.wait_warmup()`。

## Compiled request builder

[`build_compiled_request(prog, mode, binding, sequence, routes=...)`](compiled.py) 讀 QICK 編譯後的值，不呼叫 backend 或重跑 `_body`。框架用[優化前 `CompiledStream`](../ir/README.md#pre-optimization-compile-snapshot)；原生 QICK 的 mixin 在同一次編譯保留 body、loop、label、jump 標記，不改機器指令。其分工及原生與擴展共用路徑見 [ADR-0083〈原生 QICK 與 repo 擴展共用編譯紀錄〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#原生-qick-與-repo-擴展共用編譯紀錄)。沒有 runtime frontend selector 或 fallback。

### 掃描、控制流與診斷

Frontend 預解碼一次，用非 reps 的掃描格點作獨立陣列 lanes。線性點及查表點用實際 register／wave words 與 DMEM 定義；初值和回邊必須和快照記錄相符。Reps 不進解譯迴圈。Marked inner loops 逐輪執行 active lanes，保留巢狀 iteration 座標；Branch 依指令的 register／flag 選 case。關於線性 vs. 純量回編差異，見 [Program 查表掃描](../README.md#查表掃描)。

Shot 內可以讀 prologue 常數，或先寫入再讀取。若 register 或 memory 在 shot 內先讀後寫、會跨點或 reps 傳值，就拒絕；即使寫回等值或更新未被觀察也一樣。禁止讀 outer reps counter；sweep index、shot-local counter 及符合 native table 定義的 register 可用。只有所有入徑都先定義的 shot-local 值才在合流後算已知。

`CONTROL_JUMP` 依實際 TEST／JUMP 將各 lane 送往自己的 `CONTROL_LABEL`。跳過的 lane 不更新 register、memory、輸出、ADC config FIFO 或 reference。作者 label 必須唯一，控制 marker 限最外層 body，且條件、目標和位置要對應緊接的直接跳轉或 s15 序列。目標必須是後面有 marker 的 label。未知 marker 與未標的 body jump 即使不可達也拒絕；外部旗標 `F`／`NF`、量測依賴條件、body wait／resync、硬體時鐘讀取和非法跨 shot 狀態均不進 backend。終止 self-jump 後不能留指令，其他支援位置可有 NOP。錯誤會附指令、快照位置與可用的 loop、case 或 source 脈絡。原生與 Module 的支援按指令效果，不按類別名稱判定；reset wrapper 只發射脈衝，不重設量子態。`ARITH` 的 A、D 取 signed 27 位，B 取 signed 18 位，C 取 signed 32 位；pre-adder 結果超出 signed 27 位就拒絕，`s3` 取得結果的低 32 位。`DIV` 以 unsigned 32 位計算，`s4` 是商，`s5` 是餘數，除數為零就拒絕。這是解譯模型，不是 DSP 或除法器的逐位保證。

### ADC 路由與頻率

Wave write 用 `(port, tmux_ch)` 解到已宣告的 generator 或 runtime-controlled ADC。共用 port 取 conf bits 8–15 當 selector；不共用的 port 不讀這組 bits。未註冊或各 lane 選不同 port／selector 會報錯。同 port 混用有／無 selector 或重複鍵時，`WPORT_WR` 的 preopt setup 診斷會列 port 與 `tmux_ch`。Mux 的 tone mask 仍是 bits 0–7。`DPORT_WR` 只觸發相符 port／bit 的 `dport` ADC，`TRIG set` 只觸發相符 port 的 `tport` ADC，`clr` 不增加讀取。Lane 之間不能換 trigger port。

每個 ADC 在每點的讀取數必須等於已宣告的每發讀取數，不能用整個 sweep 的總數抵銷。缺 generator route 時診斷列 read 和時間；讀取數不符列 ADC、宣告數和實際數。已宣告 ADC 沒有 trigger 也會拒絕，不悄悄移除。帶自訂[積分權重](../modules/README.md#integration-weights)的 ADC 同樣拒絕，要模擬就把 `weights` 留空。對 runtime ADC，視窗起點生效的具名 config 提供解 DDS word 的物理頻率 reference，透過 WMEM／`r_wave` 更新的衍生值仍保留其來源。不用 generator carrier 猜；起點只剩 raw word 時，因同一 word 有多個 image 而報 ADC 和 trigger 時間，應改用具名 config。Static ADC 用 QICK `calc_ro_freq`；沒有可用 matched generator 時 mixer offset 為零，仍須有路由。頻率來源的規則見 [ADR-0084〈取捨與範圍〉](../../../../../docs/adr/0084-simulation-integer-time-base.md#取捨與範圍)。

Runtime ADC config FIFO 的生效時間是命令時間與該 ADC 上次生效時間的最大值，不加 waveform 長度或 pipeline latency。視窗起點採最後一個已生效的 config。嚴格落在起點與終點之間的更新只容許 DDS 和 phase words 都不變；缺起點設定或在開區間改任一 word 都報錯。Shot 內可變的 port 不能沿用 prologue 或上一發的 config，pending 更新也不能跨點或 reps。這是 frontend 模型，不宣稱逐 sample 對應硬體。

### Generator 事件

一般 generator 命令從 timestamp 與同 generator 前一命令結尾的最大值開始，flat-top 的同時戳片段依序播放；各 generator 分開記帳。零輸出仍占原命令時長。Periodic、外部輸入 output selection、phase reset 不能表示為這套有限事件；held final sample 必須恰為零。不模擬 dispatcher、CDC 或 interpolation filter transient。`ComputedPulse` 的輸出依實際選到的 waveform，不補到最長。

Mux 從編譯後的 mixmux tone words 產生同 generator 的同時事件，對應 static PFB 的 ADC slots。要把 request 的 ADC 軸轉為 cfg 的 tone 軸，使用 [Mux IQ sums](../README.md#mux-iq-sums) 或[模組的 collection 介面](../modules/README.md#readout-configuration)。可解讀 Mux 指令不等於任一 backend 能提供物理回應，見 [ADR-0094〈ADC plan〉](../../../../../docs/adr/0094-simulation-readout.md#adc-plan)。

### 同一 Program 的重複取數

解譯結果只看編譯後的輸入，和取樣身分無關。因此 [`SimulationAcquireMixin`](mixin.py) 在 Program 上留一份[模板](_request_template.py)：解譯好的 request，加上當時輸入的副本。下次取數先比對輸入，全部相同就沿用模板，只換 `root_seed`、`sequence` 和 `rng_version`；有一項不同就丟掉模板重新解譯。

- **比對的輸入。** 編譯紀錄、waveform words、DMEM、envelope 樣本、generator 與 ADC 宣告、loops 與資料 layout、板子設定、具名讀出 config 的頻率、每發等待、頻率慣例、SoC routes 和取數模式。無法辨認的型別視為不同。Builder 若新讀 Program 的一個值，就要同時加進 `compiled_inputs`，否則改了那個值仍會播放舊內容。
- **丟棄的時機。** 每次實際編譯一開始就清除，解譯失敗也不留。模板隨 Program 釋放，不引用 Program、結果、取消查詢或環境狀態，也不跨 Program 共用。
- **唯讀陣列。** 前後幾次 request 共用同一份 `TimelineTemplate`，其陣列為唯讀，改寫會拋 `ValueError`。

直接呼叫 `build_compiled_request` 一律重新解譯。模板歸 Program 的理由見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。

### Output amplitude scale

`EventSlot.gain` 與 `PulseEvent.gain` 都是 signed compiled gain word 除以該 generator 的 `maxv`，已包含 QICK 的 style-specific 量化。DDS 用 `envelope=None` 表示 unity。DDS × envelope 則用 signed I/Q samples 除以 **65536**，不做 peak normalization。乘上 event gain，所得是相對於 direct DDS 滿量程的複數振幅，尚未乘 carrier phase。

普通 v4/v5/v6 的 `maxv=32766`、`maxv_scale=1`；同 gain word、滿幅 envelope 下，product 峰值相對於 DDS 峰值是 `32766/65536`。QICK 0.2.436 的 `asm_v2.py` 對 flat-top 平台先取一半 gain，再乘 `maxv_scale`；int4 的 `maxv_scale=0.9`，`get_maxv=floor(maxv*maxv_scale)` 的預設值是 29489，前端不再扣一次 headroom。這是連續振幅模型，不逐次模擬硬體截斷；ramp 和 plateau 的峰值只在 gain-word 量化範圍內相符。Int4 的 FIR-flush dummy command 仍受 held-sample 限制。

下表定位 [QICK `d0e456793b77b8ffb741545f9c1a0078921e017a` 韌體](https://github.com/openquantumhardware/qick/tree/d0e456793b77b8ffb741545f9c1a0078921e017a/firmware/ip) 的振幅來源。其他 generator 型別未對照。

| Generator | 係數依據 |
| --- | --- |
| `axis_signal_gen_v4`／`v5`／`v6` | `src/signal_gen.v` product bits `[31:16]`，依版本可查行 419–435、328–343、341–376。 |
| `axis_sg_int4_v1`／`v2` | `src/signal_gen.v` 行 346–374，插值前取 product bits `[31:16]`。 |
| `axis_sg_mux4_v1` | `src/dds_top.v` 行 100，直接 DDS，沒有 envelope 係數。 |
| `axis_sg_mux4_v2`／`v3`、`axis_sg_mux8_v1`／`axis_sg_mixmux8_v1` | `src/dds_top.v` 的 DDS × **tone gain** 取 `[30 -: 16]`，不是乘 envelope。 |

## Numeric contract and extension points

[`simulate.boundary`](../../../simulate/boundary.py) 擁有 immutable records。`AcquireRequest` 固定 QICK `loop_dims`、`avg_level`、非 reps 的 `point_dims`／`point_names`、點模板、ADC 宣告順序、每 ADC 的 trigger 順序和取樣身分。`materialize_point(point)` 可展開一個獨立的 `PointTimeline`，不展開 reps。`EventSlot` 用量化時間、frequency MHz、phase degrees、signed gain 和 envelope selection 表示各點。`PulseEnvelope` 在實際 DAC sample clock 上存 immutable complex samples，常數 DDS 用 unity。取樣線性插值，pulse 結尾前保留最後一個 sample，事件外為零。模板分組不是公開的 waveform 分段契約。`ReadoutWindow` 的 sample count 與 period 不依 generator duration。

Request 的 `TimeBase` 由 tProc 和已宣告的 generator fabric／envelope 及 ADC output clocks 形成。加一種時鐘可以改 tick 單位，不可改同一通道的物理網格。起點、長度、phase origin、sample period、FIFO、重疊及收尾都用整數 ticks；何時換 ns，見 [ADR-0084〈時間契約〉](../../../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)。編譯後 envelope 在 binding 的 [byte-bounded pool](_envelope_pool.py) 依內容、時鐘、正規化和 duration 共用。Pool 不按 Program 或 template 名猜一致；淘汰不會修改已交付 request。

### 每輪交接

[`SimulationBinding(capture_snapshot, execute, ...)`](binding.py) 在呼叫端 thread 為每輪先讀一次 snapshot、組 `RoundRequest`，再呼叫 `execute`。Round hook 改裝置值後，下一輪會看到新 snapshot，但不改已固定的控制與 layout。依 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)，數值 backend 的 request 不帶 Program、driver、GUI 或 callback；`RoundRequest.cancel` 只有 `is_set()`。Binding 依 mode 要求 `IntegratedRound` 或 `RoundSignals`，不替 backend 平均。

### Compact timelines and statistics

每個 sweep 點一份解譯控制，reps 和 rounds 重用；不支援 rep-dependent timeline。Integrated mode 的 [`IntegratedRound`](result.py) 交出 `RoundStatistics` 與獨立的 `RawShots` source。SoC 驗證並 detach 各 ADC 統計：每點 noisy totals、總和為 reps 的 category counts、每 read／category 的 noiseless per-shot sums，以及每 ADC 單發積分雜訊的 `(2, 2)` covariance。這些不是逐發 IQ；跨讀取配對要用 raw source。[`StatisticsCopier`](signals.py) 只快取 conditional-sum／covariance 驗證的證明，不快取 borrowed arrays；成功時仍一律複製。實際生成 category、populations 和取樣見 [ADC 的 projection/readout 取樣](../../../simulate/adc/README.md#projection-readout-and-sampling)。

沒有 threshold、mask 或 reducer 時，mixin 由 compact totals 除以 reps，再按 QICK 設定處理積分長度與 IQ offset，把 read 軸移到前面，不配置逐發 `acc_buf`。正規化所用的編譯 metadata 每次 acquire 準備一次。QICK 整合設定不把 envelope／weight arrays 序列化成板端資料。要求 upload 時檢查 int16 和 envelope address + length 不超過 generator `maxlen`，等於容量可用；`load_envelopes=False` 略過 upload 驗證。Integrated window 不受 decimated buffer 的單窗長度限制。

### Raw materialization

有 native threshold、mask 或 reducer 時，Program 使用 `SimulationSoc.run_round(require_raw=True)`。它驗證統計及 raw，完成最後一次 Stop 檢查才結算時鐘、發布並前移 round index。Raw 只生成一次，SoC 和 Program 各持自己的可寫 buffers；使用 reducer 或遮罩見 [Program acquisition](../../README.md#summed-acquisition)。

[`RawShots.materialize(reps, avg_level)`](result.py) 提供每 ADC 的 `(*loop_dims, reads, 2)` int64，含每發未正規化的積分 IQ。來源保留已完成輪的數值輸入與取樣身分，不重新執行 backend，也不把 raw 平移成 compact totals。可選 `materialize_cancellable(..., cancel=...)` 只在當輪必要 raw 借用 Stop query，來源不得保留它。兩參數來源仍可用但不能在同步呼叫中查 Stop。`get_raw()` 和 `get_shot_result()` 可延遲取得已完成輪的 shots；從快取複用或用原來源產生，不帶當輪的 Stop query，即使在 round hook 中也一樣。實際 ADC 取樣的重現條件與 plan lifetime 見 [ADC〈Integrated raw shots〉](../../../simulate/adc/README.md#integrated-raw-shots)。

QICK `start_readout()` 也明示要求 raw，輸入的 shot 數、ADC 和 reads 必須符合 request。`poll_data()` 在成功後交付一次，不等待；沒有待取資料回 `[]`。格式及每 ADC `(total_shots * reads_per_shot, 2)` writable IQ 的契約見 [`SimulationSoc.poll_data`](soc.py)。

### Decimated acquisition

Backend 用 `RoundSignals` 交各 ADC 的 float64 `(execution, read, sample, 2)` traces。Execution 合併所有 loop 軸，包括 reps。Adapter 重排到 request 的 ADC 次序、驗證並複製 traces；companion raw 由同一 trace 沿 sample 軸加總、nearest-even 轉 int64。缺／重複／額外 ADC、形狀錯誤、非有限或整數 overflow 均拒絕。每個窗口須嚴格小於 `buf_maxlen`；QICK 另核對總 sample 數。原生與框架 decimated 都用既有 QICK trace 路徑，不進逐發 reducer。停止時兩者的收尾不同。

### Stop 與零輪

當輪 numeric backend 或必要 raw 可拋 `Cancelled`，不用先改 caller flag。原生 mixin 傳遞錯誤；框架 mixin 對當輪中斷通知 `EarlyStopMixin`，不把中斷當完成輪，也不設定 caller flag。Readiness 等待若遇 Stop，框架在耗用 RNG 序號前以零輪報 `StoppedPartialAcquireError`。一般的[框架零輪判定](../../README.md#完成輪與停止)在 finalize；其中斷發布邊界見 [ADR-0083](../../../../../docs/adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。

必要 raw 失敗或發布前取消時保留前一完成輪和 index。Compact totals 在最後 Stop 檢查後才入平均並更新 deferred raw。必要 raw 成功且通過同一檢查後才發布，兩路都在完成輪時結算時鐘。發布後才看見 Stop 不回滾結果；框架仍交這輪給 hook，不再開始新一輪。若只有 pacing 被打斷，積分不把這輪入帳，decimated 保留已成功計算的 trace。原生 decimated 遇 backend `Cancelled` 則向 caller 拋出；框架 decimated 仍以已完成的 traces 平均，零輪報錯。其他 backend／驗證、reducer 或 hook 的錯誤照常傳出。

### Round pacing

[`SimulationTiming(time_scale=...)`](clock.py) 用 `time_scale * request_round_time_s(request)` 當一輪目標秒數。Binding 扣掉 snapshot 與 numeric execute 所用時間，只等正的剩餘量；啟動、編譯 request、raw 物化和 round hook 不計。失敗不等；有 Stop query 時 pacing 的每次 sleep 至多 10 ms，這不是整個取數的 Stop 延遲保證。`1.0` 跟物理時長；`0.0`（通用預設）關閉 pacing。正倍率即使沒注入 `ExperimentClock` 仍用 `time.monotonic` 量經過時間；倍率為零且沒注入 clock 才不讀輪次時間。實際處理可超過目標。各模型設定不由 Program 決定。

[`request_round_time_s`](round_time.py) 以 Python int 加總掃描各點的 ticks 與每點一次 relax，再乘 reps。總和可超過 int64，最後才用 `TimeBase.seconds`。原生路徑要同時涵蓋已執行的 shot tail 與物理 ADC／pulse 結尾；QICK 沒發 shot tail delay 時不另補 relax。界線與理由見 [ADR-0084〈模擬 round 時長〉及〈原生 QICK shot 時長下界〉](../../../../../docs/adr/0084-simulation-integer-time-base.md#模擬-round-時長)。

### Completed round credit

Binding 使用環境提供的 [`ExperimentClock`](../../../utils/README.md#實驗時鐘)，每輪依未縮放物理秒數結算。計時從 snapshot 開始，包含 execute 與 pacing。SoC 完成 compact 統計或 decimated 訊號的驗證後才結算。整合取數在發布前檢查 Stop，取消時不發布該輪。輪內只讀基礎耗時，不能查實驗時間。必要 raw 的驗證與物化在計時結束後進行，通過最後 Stop 檢查才結算。取消或失敗保留原餘額。未配置 clock 時不追蹤物理時間。見 [FTF acquisition clock](../../../simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)。

### Raw materialization timing

[`SimulationCallbacks.on_end`](binding.py) 收一次已入序號的 `AcquireOutcome`，在清理後、釋放 admission 前。`rounds` 是曾捕捉的輸入，包含後來執行失敗的輪。`complete=True` 代表 acquire body 正常返回，包括有結果的提前停止，不表示完成所有預定輪。整體 `wall_s` 不含 readiness、`on_begin` 和 observer。`compile_wall_s` 算取得這次 request 的時間：重新解譯，或[比對輸入後沿用模板](#同一-program-的重複取數)；`materialize_wall_s` 只算 acquire 內 raw 生成及 detach，兩者都計失敗呼叫，沒有嘗試則是 `None`，實測零仍是零。

稍後 `get_raw()` 物化成功可由 `on_materialize` 另報原 `acquire_id` 和耗時；`get_shot_result()` 等結果組裝成功才發通知，組裝時間不算物化。普通 observer `Exception` 最多警告一次，不蓋過取數錯誤；`BaseException` 傳出但仍釋放 admission。省略 observers 可略過對應計時。Binding 的 seed、backend/RNG 版本和每輪輸入用於診斷，不寫入一般 Run、GUI 或 MCP metadata；另存工件見 [Simulators〈Debug capture〉](../../../simulators/README.md#debug-capture)。
