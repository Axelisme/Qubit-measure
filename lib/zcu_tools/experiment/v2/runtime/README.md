**讀者：** framework-dev、lab-author。編排 host sweep、選擇取數入口，或判斷部分資料、停止和重試的效果。

# `zcu_tools.experiment.v2.runtime`

`Schedule` 編排 host 迴圈，`run_acquire*` 函式在其中取數。兩者的分工見 [ADR-0083〈Builder 與 Schedule 的職責〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#builder-與-schedule-的職責)，core 與前端的 Stop 分工見 [ADR-0069](../../../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)，shot reducer 和遮罩見 [ADR-0093](../../../../../docs/adr/0093-acquisition-reduction-and-masks.md)。

要查保存時用哪份裝置設定或採集時間，見 [Experiment〈擷取 Run 證據〉](../../README.md#擷取-run-證據)。

## Schedule

從 `zcu_tools.experiment.v2.runtime` 匯入 `Schedule` 和 `SignalBuffer`。用 `with Schedule(buffer, scope=context.scope) as sched` 取得 active scope，交預建的 buffer；也可在區塊內 `sched.buffer(shape)` 建唯一 root buffer。`Schedule` 不複製 cfg。需要改 cfg 時，由作者深拷貝再改。

`scan` 和 `repeat` 是 host-side 迴圈，不會改硬體 program sweep。`ScheduleStep.value` 是目前 control coordinate，`index`／`path` 定位結果；巢狀迴圈累積索引。`env` 是可選的 typed run dependencies，不放每步的值。`repeat` 等待時會查 Stop；等待中的圖形刷新由 caller 呼叫 buffer。控制、buffer 與錯誤見 [`Schedule`、`ScheduleStep`](schedule.py)。

## Buffer 與 live update

| 需要的資料 | 入口 |
| --- | --- |
| 一個 NumPy 陣列 | [`SignalBuffer`](schedule.py) 初始為 NaN，`on_update(data)` 收完整陣列、可節流。`set` 或 slot `set` 不 broadcast，目標與輸入 shape 要相同，否則 `ValueError` 列出兩個 shape；純量 slot 的 shape 為 `()`。 |
| 自訂結果儲存 | [`BufferProtocol`](schedule.py) 只要求 `data` 和 `trigger_update(step, flush=False)`。用 `step.child("field").buffer(shape)` 可建 local 陣列，寫入會回填 root 對應路徑。Root `SignalBuffer` 的預設 slot 只收整數索引。 |
| 每點含多個具名結果 | [`ResultTree`](result_tree.py) 用 `list[dict[measurement_name, Result]]`。`ResultNode` 定位子樹，`measurement_node(name)` 訂閱各 measurement；root flush 廣播，step update 只送相關 measurement。發布事件需要 run env。 |

用 `step.data` 讀子樹，`step.set_data(..., flush=True)` 寫入，`step.array_data` 用於需要 ndarray 的讀法。`flush=True` 不改 `SignalBuffer` callback 的參數形狀。Root update 不帶 step。Schedule 正常退出時（含合作 Stop）只替 root `SignalBuffer` flush 尚未呈現的更新；已交付的不重送。Body 拋錯就跳過自動 flush，不以 callback 錯遮住原錯。其他 buffer（包括 ResultTree）由 caller flush。正常退出的 callback 錯會傳播，scope 仍釋放。

## Schedule run acquisition

從 `zcu_tools.experiment.v2.runtime` 匯入下表函式。第一個參數是 active 的 `Schedule` 或 step，接著是同步 program 和借用的 SoC，例如 `run_acquire(step, program, soc, rounds=rounds)`。原生 `acquire*` 不管理 slot、live update、重試或 data stop。Native keywords 照傳，policy 用 [`RunOptions`](run_acquisition.py)。`progress`、`round_hook` 和 `cancel_flag` 由這些函式控制，直接傳入時在取數前拋 `TypeError`，並指出該用的寫法。

| 要取的資料 | 入口 |
| --- | --- |
| Integrated IQ 寫 slot | `run_acquire`。`default_raw2signal_fn` 只接受一個 ADC、每 shot 一個 read，轉成 complex；其餘用顯式 converter。 |
| 每輪給 reducer，再寫 slot | `run_acquire_reduced`。Reducer 收可見 IQ 和 keep mask，不先平均；預設直接寫 reducer 輸出。 |
| Decimated trace 寫 slot | `run_acquire_decimated`。預設轉單 ADC 的 I/Q，保留 repetition、read、sample 軸；多 ADC 要顯式 converter。 |
| 一輪 raw shots，不寫 slot | `run_acquire_shots`。`rounds` 省略或整數 1，不收 converter 或 stop_condition。成功回 `ShotResult`，合作取消回 `None`，成功但沒有 raw buffer 報 `RuntimeError`。 |

[`ShotResult`](../../../program/acquisition.py) 的 docstring 定義 raw shots 與 keep mask 的形狀。Raw-shot 入口不套 mask，caller 自決取捨。[Program〈Registered shot masks〉](../../../program/README.md#registered-shot-masks)定義讀取隱藏、threshold 與 decimated 限制；Integrated converter 收到的是套用遮罩後的 IQ 平均，不接 mask；只有 `run_acquire_reduced` 的 reducer 與 `ShotResult` 直接取得 mask。Raw shots 多輪由 caller 迴圈，不把 `rounds` 設大於 1。

## Stop 與 Retry

從 `context.scope` 建 Schedule child，每次 acquire 的 attempt 又有自己的 child。結束釋放 child，不把停止原因、資料完整度或錯誤交回父 token。Scope 選擇見 [Experiment〈Shared async script host〉](../../README.md#shared-async-script-host)；[`StopSignal`](../../stop_signal.py) 定義 reason 和只清本 token 的 `clear_stop()`。`Schedule` 在 host step 之前查 stop，`AcquisitionRunner` 在 producer acquire 傳 composite `cancel_flag`，不是把 Stop 交給 `TimelineBuilder`。

- **外部停止。** Slot 保留已交付的資料；未寫入維持 NaN。首輪前停止也會合作返回，raw-shot 入口不再讀 raw buffer。只有 Schedule 自己的 token 停止才記 `stopped`；只停 acquire 不阻止下一次 acquire。想觀察單次合作停止，用 [`RunOptions.on_stop`](run_acquisition.py)，在 scope 與 progress 清理後、返回前呼叫一次。純 data stop 或例外不呼叫；callback 自身的錯不重試，也不改 outcome。
- **資料達標。** `stop_condition` 在已完成的 round 寫入後判斷，命中只停止下一輪，`Schedule.outcome` 仍為 `completed`。回 bool 或 `StopDecision`；真的提早結束才記 info，含已完成 rounds 和可用的有限 scalar。外部停止、失敗或最後一輪才達標不記這筆。這不是 [GUI Run 的外部停止 `completion`](../../../gui/app/measure/services/README.md#run-證據)，也不進 [Workflow operation wire](../../../gui/app/measure/remote/README.md#workflow-operation-facts)。
- **取數失敗。** `RunOptions(retry=N)` 的 N 是額外次數，預設 1，0 為不重試。Retry 從第一輪重跑同一 program 的 acquire，用新 producer buffer，不重新 build。超量 shot 將 slot 回復到本次 acquire 開始前；warning 記原因和下一次 attempt，超量另有 shot 診斷。耗盡或此時 Schedule 已停止，原 producer 錯照樣拋出，不當作 stopped partial。Converter、update callback、build 和 `KeyboardInterrupt` 不重試，也不改成 acquisition failure。`KeyboardInterrupt` 直接傳出，保留已寫 buffer；Notebook 的 SIGINT 政策見 [Notebook〈共用實驗入口〉](../../../notebook/README.md#共用實驗入口)。

[`ScheduleOutcome` 與 `RunStatus`](outcome.py) 是作者工具狀態，不是前端 run 終局；可從 runtime 或 `runtime.schedule` 匯入。`AcquisitionRunner` 和 [`AcquireOptions`](acquisition.py) 的 docstring 說明 progress、停止觀察及 producer 例外的先後；要保留實收 shot 矩，選 [Program〈Reduced acquisition〉](../../../program/README.md#reduced-acquisition) 的 reducer，不從設定的 reps／rounds 補算。
