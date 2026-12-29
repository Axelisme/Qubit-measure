**讀者：** framework-dev、lab-author。編排 host sweep、選擇取數入口，或判斷部分資料、停止和重試的效果。

# `zcu_tools.experiment.v2.runtime`

`Schedule` 管理 host 迴圈與停止範圍，`SignalBuffer` 存放結果並通知即時圖，`run_acquire*` 函式取數並寫入作者指定的位置。Buffer 與 Schedule 互不認識，理由見 [ADR-0083〈Builder 與 Schedule 的職責〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#builder-與-schedule-的職責)。Core 與前端的 Stop 分工見 [ADR-0069](../../../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)，shot reducer 和遮罩見 [ADR-0093](../../../../../docs/adr/0093-acquisition-reduction-and-masks.md)。

要查保存時用哪份裝置設定或採集時間，見 [Experiment〈擷取 Run 證據〉](../../README.md#擷取-run-證據)。

## Schedule

用 `with Schedule(scope=context.scope) as sched` 進入停止範圍，再用 host 迴圈取數：

```python
buffer = SignalBuffer((len(gains), len(freqs)), on_update=update)
with Schedule(scope=context.scope) as sched:
    for i, gain, step in sched.scan("gain", gains.tolist()):
        run_acquire(step, build(gain), soc, out=buffer[i], rounds=cfg.rounds)
```

`scan` 交付索引、掃描值和 step，`repeat` 交付索引和 step。每層索引從 0 起算，在 step 上可再開巢狀迴圈。迴圈順序不決定結果的軸，作者用索引選位置。這些迴圈不改硬體 program sweep。

兩種迴圈在每一步之前查 Stop，並各自顯示進度條。`repeat` 等待間隔時也查 Stop。`env` 是可選的 typed run dependencies，不放每步的值。`Schedule` 不持有 cfg，需要改 cfg 時由作者深拷貝。各方法的錯誤見 [`Schedule`、`ScheduleStep`](schedule.py)。

## Buffer 與 live update

| 需要的資料 | 入口 |
| --- | --- |
| 一個 NumPy 陣列 | [`SignalBuffer`](signal_buffer.py) 初始為 NaN，從 `buffer.array` 讀。用 `buffer[i] = data`、`buffer[i] += data` 或切片寫入，整份用 `buffer[...]`。資料要和選取範圍同形狀，不 broadcast，否則 `ValueError` 且不改陣列。`+=` 不把 NaN 當零。 |
| 每點含多個具名結果 | [`ResultTree`](result_tree.py) 用 `list[dict[measurement_name, Result]]`。`ResultNode` 定位子樹，`measurement_node(name)` 訂閱各 measurement。更新只送相關 measurement，root flush 廣播。發布事件需要 run env。 |

每次寫入通知 `on_update` 一次，它收到完整陣列。通知受 `update_interval` 節流。`run_acquire*` 會讓 Schedule 在正常退出時（含合作 Stop）補送最後一次被節流的更新，已交付的不重送。Body 拋錯時不補送，以免 callback 的錯蓋住原錯。補送時 callback 的錯會傳播，scope 仍釋放。

不經 `out=` 而直接寫 buffer 時，作者在 `with` 區塊結束後呼叫一次 `buffer.flush_pending_update()`。`ResultTree` 由 caller flush。

## Schedule run acquisition

從 `zcu_tools.experiment.v2.runtime` 匯入下表函式。第一個參數是 active 的 `Schedule` 或 step，接著是同步 program 和借用的 SoC。原生 `acquire*` 不管理寫入位置、live update、重試或 data stop。Native keywords 照傳，policy 用 [`RunOptions`](run_acquisition.py)。`progress`、`round_hook` 和 `cancel_flag` 由這些函式控制，直接傳入時在取數前拋 `TypeError`，並指出該用的寫法。

| 要取的資料 | 入口 |
| --- | --- |
| Integrated IQ | `run_acquire(step, program, soc, out=buffer[i])`。`default_raw2signal_fn` 只接受一個 ADC、每 shot 一個 read，轉成 complex；其餘用顯式 converter。 |
| 每輪給 reducer | `run_acquire_reduced(step, program, soc, reducer=reducer, out=buffer[i])`。Reducer 收可見 IQ 和 keep mask，不先平均；預設直接寫 reducer 輸出。 |
| Decimated trace | `run_acquire_decimated(step, program, soc, out=buffer[i])`。預設轉單 ADC 的 I/Q，保留 repetition、read、sample 軸；多 ADC 要顯式 converter。 |
| 一輪 raw shots，直接回傳 | `run_acquire_shots(step, program, soc)`。沒有 `out`。`rounds` 省略或整數 1，不收 converter 或 stop_condition。成功回 `ShotResult`，合作取消回 `None`，成功但沒有 raw buffer 報 `RuntimeError`。 |

`out` 收整個 `SignalBuffer` 或 `buffer[i]`、`buffer[i, j]`、切片等可寫範圍，每輪寫入截至當輪的結果。

### 在外層重掃

預設每次取數覆寫 `out`。想讓每輪依序量完所有點，就在外層 `repeat`、內層 `scan`，每點取一輪並傳 `accumulate=True`：

```python
for _, rep in sched.repeat("round", cfg.rounds):
    for i, length, step in rep.scan("length", lengths.tolist()):
        run_acquire_reduced(
            step, programs[length], soc, reducer=reducer, out=buffer[i], accumulate=True
        )
```

累加的是取數開始前的值加上本次的實收值。還是 NaN 的格子直接寫入首次結果。Attempt 失敗時，`out` 先回復到取數開始前，再重試或拋錯，所以失敗的 attempt 不計入。未量到的點維持 NaN，中途停止時各點可有不同發數。只累加總和或計數。`run_acquire` 預設寫入的是平均 IQ，跨次相加不是總平均。

需要等整趟掃完才能入帳時，不用 `accumulate`。先覆寫一份暫存，整趟完成再加到結果，例如 [`ReadoutTuneLengthExp.run`](../../../../../zcu_lab/v2/chain/ro_optimize/length/core.py)。

[`ShotResult`](../../../program/acquisition.py) 的 docstring 定義 raw shots 與 keep mask 的形狀。Raw-shot 入口不套 mask，caller 自決取捨。[Program〈Registered shot masks〉](../../../program/README.md#registered-shot-masks)定義讀取隱藏、threshold 與 decimated 限制；Integrated converter 收到的是套用遮罩後的 IQ 平均，不接 mask；只有 `run_acquire_reduced` 的 reducer 與 `ShotResult` 直接取得 mask。Raw shots 多輪由 caller 迴圈，不把 `rounds` 設大於 1。

## Stop 與 Retry

從 `context.scope` 建 Schedule child，每次 acquire 的 attempt 又有自己的 child。結束釋放 child，不把停止原因、資料完整度或錯誤交回父 token。Scope 選擇見 [Experiment〈Shared async script host〉](../../README.md#shared-async-script-host)；[`StopSignal`](../../stop_signal.py) 定義 reason 和只清本 token 的 `clear_stop()`。`Schedule` 在 host step 之前查 stop，`AcquisitionRunner` 在 producer acquire 傳 composite `cancel_flag`，不是把 Stop 交給 `TimelineBuilder`。

- **外部停止。** `out` 保留已交付的資料；未寫入維持 NaN。首輪前停止也會合作返回，raw-shot 入口不再讀 raw buffer。只有 Schedule 自己的 token 停止才記 `stopped`；只停 acquire 不阻止下一次 acquire。想觀察單次合作停止，用 [`RunOptions.on_stop`](run_acquisition.py)，在 scope 與 progress 清理後、返回前呼叫一次。純 data stop 或例外不呼叫；callback 自身的錯不重試，也不改 outcome。
- **資料達標。** `stop_condition` 在已完成的 round 寫入後判斷，命中只停止下一輪，`Schedule.outcome` 仍為 `completed`。回 bool 或 `StopDecision`；真的提早結束才記 info，含已完成 rounds 和可用的有限 scalar。外部停止、失敗或最後一輪才達標不記這筆。這不是 [GUI Run 的外部停止 `completion`](../../../gui/app/measure/services/README.md#run-證據)，也不進 [Workflow operation wire](../../../gui/app/measure/remote/README.md#workflow-operation-facts)。
- **取數失敗。** `RunOptions(retry=N)` 的 N 是額外次數，預設 1，0 為不重試。Retry 從第一輪重跑同一 program 的 acquire，用新 producer buffer，不重新 build。超量 shot 將 `out` 回復到本次 acquire 開始前，此時 Schedule 已停止也一樣；`accumulate=True` 時任何失敗都回復。回復時若 Live callback 出錯，該錯成為原 producer 錯的 cause，原錯照原規則重試或拋出；warning 記原因和下一次 attempt，超量另有 shot 診斷。耗盡或此時 Schedule 已停止，原 producer 錯照樣拋出，不當作 stopped partial。Converter、update callback、build 和 `KeyboardInterrupt` 不重試，也不改成 acquisition failure。`KeyboardInterrupt` 直接傳出，保留已寫 buffer；Notebook 的 SIGINT 政策見 [Notebook〈共用實驗入口〉](../../../notebook/README.md#共用實驗入口)。

[`ScheduleOutcome` 與 `RunStatus`](outcome.py) 是作者工具狀態，不是前端 run 終局；可從 runtime 或 `runtime.schedule` 匯入。`AcquisitionRunner` 和 [`AcquireOptions`](acquisition.py) 的 docstring 說明 progress、停止觀察及 producer 例外的先後；要保留實收 shot 矩，選 [Program〈Reduced acquisition〉](../../../program/README.md#reduced-acquisition) 的 reducer，不從設定的 reps／rounds 補算。
