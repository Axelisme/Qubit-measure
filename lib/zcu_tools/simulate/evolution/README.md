**讀者：** framework-dev、agent。組裝演化輸入，查出一段為何走某個 family，或取得實際執行的紀錄。

# Segment evolution

| 要做什麼 | 從哪裡開始 |
| --- | --- |
| 演化到讀出起點 | [公開入口](#public-entry-points)、[精度、失敗與生命週期](#accuracy-failures-and-lifecycle)、[OpenCL 裝置](#gpu-backend) |
| 查一段的候選與拒收 | [選路查詢](#dispatch-inspection)、[選路圖](#decision-graph)、[family 適用域](#kernel-summary) |
| 核對實際執行 | [路由 telemetry](#routing-telemetry)、[Engine capture](#engine-capture)、[存檔](#capture-persistence) |
| 重建凍結輸入或讀參考解 | [凍結數值與參考解](#frozen-numeric-inputs-and-references) |
| 查過去的比較或重測 | [歷史工作負載](#recorded-real-workload-evidence)、[重測單一場景](../../../../tools/simulation-benchmark.md#single-scenario-remeasurement)、[成對計時](../../../../tools/simulation-benchmark.md#paired-engine-benchmark) |
| 新增或修理 family | [Kernel 維護入口](kernels/README.md)，按選路、放行、接縫和準備壽命查找 |

[ADR-0078](../../../../docs/adr/0078-evolution-module-boundary.md) 定義公開邊界、選路、guard 與演化改動准入。[ADR-0096](../../../../docs/adr/0096-simulation-validation.md) 定義驗證、family 去留與場景庫。

## Public entry points

從 `zcu_tools.simulate.evolution` 取數值記錄與 `Engine`，從 [`zcu_tools.simulate.routing`](../routing.py) 取選路入口。用 `routing.evolve(engine, source, batches)` 傳入一個 `ModelSource` 與本次 acquire 的所有 `TimelineBatch`，讓選路看見完整用量。`EvolutionResult` 回傳讀出起點的 DC 能量基底 density，不是積分軌跡。需讀出布居時，明示目標基底再呼叫 [`batch_populations`](state.py)；ADC 的容差、採樣與 I/Q 屬 [ADC](../adc/README.md)。

| 輸入 | 契約入口 |
| --- | --- |
| 執行資源 | [`Engine`](engine.py) 的 `workers`、`chunks_per_worker` 與 `backend`。不使用後呼叫 `close()`。 |
| 量化 flux 與初態 | [`ModelSource`、`SecularModel`、`FluxSchedule`、`FluxWaveform`](secular.py) 有 DC 初態、逐 level 的 H/h（GHz）、能量基底的驅動矩陣與浴。`NumericModel` 是另一種[固定座標紀錄](model.py)，不是 evolve 輸入。 |
| 驅動 | [`DriveTrack`、`EnvelopeSpec`](engine.py) 有 port、帶符號 GHz carrier（含零）、增益、逐點 rad 相位與共用的精確 `phase_reference_ns`。相位在參考時刻成立，不隨 pulse 或續算重設。`SecularDrive` 的 I/Q 矩陣各乘以複數 drive 的實部／虛部。取樣包絡用 pulse-local ns 線性插值，末樣本維持到脈衝結束。 |
| 分段與位移 | [`segment_spans`、`TimelineBatch`](engine.py) 查完整分段，含使用者的 `segment_boundaries`。`segment_shifts` 必須對上查到的整個 span；缺的 shift 視為零。Shift 不加分段、不轉基底、不改物理 flux level；影響模型、準備及 gate 用量的識別。 |
| 首控時刻 | [`first_control_ns`](_control_onset.py) 回傳每點在指定區間內第一個微波或偏離 DC 的磁通控制。無控制時回區間終點。 |
| 續算 | 同時給 `start_ns` 和 `initial_densities`。每點由零或有效分段邊界開始，不重播前綴。查詢 `segment_spans` 仍涵蓋 `[0,end_ns]`，傳入 density 不會先修正。續算輸入納入 acquire digest，但不改 model-only prepare key。 |

[套件匯出](__init__.py)列完整公開名稱。首次匯入會初始化[共用 Numba 快取](../README.md#numba-machine-code-cache)，該節列出觸發匯入、版本隔離和儲存失敗語意。

Drive 使用 `gain·envelope(t_local)·exp(i·(phase_rad+2π·frequency_ghz·(t_ns−phase_reference_ns)))`。`t_ns` 是整發座標；換時間原點時，事件與 `Fraction` 參考同移，`phase_rad` 不動。省略參考表示精確的 `Fraction(0)`。有原始 tick 的來源用 [`DriveTiming`](drive_timing.py) 傳入精確的脈衝端點與已知樣本格點。分段在來源事件上取相位時先做精確減法；只提供浮點的事件不反推 tick。兩個不同的精確事件若在同一點投影成同一個浮點分段座標，會拒絕演化而不任選其中一個。Drive 的整數時基在 [ADR-0084〈時間契約〉](../../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)，轉成 API 的 ns／GHz／rad 由數值輸入的 producer 負責，可查 [FTF 的控制轉換](../../simulators/ftf/environment/README.md#control-conversion)。

浴輸入見 [`SecularModel`](secular.py)。`coherence_groups` 的有序 `(target, source, amplitude)` 躍遷線保留同浴相干轉移，方向率已包含其功率。Shift 保留原群組和固定基底。`collapse_operators` 是另外的完整複數跳躍矩陣（ns⁻½）；同一個跳躍的相干分量留在同一矩陣。固定 flux 且不提供 waveform 才支援完整跳躍，只能選 CPU `dop853`，不會退回 secular 近似。哪些 family 套用相干轉移見[算法 owner](kernels/README.md#算法-owner)。`SecularModel.identity` 是 caller 的 namespace，不是完整物理鍵；`content_identity` 在有浴附加項時把有序的相干群組和完整跳躍矩陣計入。虛擬 ports 只在本次 evolve 生效，跨次的路由鍵用 drive recipe。

`families` 是全呼叫的白名單，不是偏好順序，含前綴和延後選路的列。`None` 不限制，空集合只允許空工作。用 `routing.resolve_families` 可在建 Engine 前檢查名稱。`routes={RowKey(0, 17, 2): Use("dop853")}` 只指定這一段。從 `routing` 取 `RowKey`、`Use`，按[查詢的列座標](#dispatch-inspection)填鍵，不用裁切前的序號。未知 family、列不存在或指令超出白名單都引發 `ValueError`。不同 timeline 的前段物理輸入相同時可共用演化後的輸入 density，稱為共享前綴。前綴上的指令也必須相同才能合併。`Use(family, check_guard=False)` 只略過精度檢查。

有 `SegmentShift` 導致相鄰能量次序倒轉時，保持原狀態索引，使用修正後的能量演化。`PathDiagnostics.stark_order_inversions` 記最先出現的點與段、次數及最緊的 Stark 位移差上限（下態減上態，GHz）。能量相等不警告。組合多次 evolve 時用 `Engine.defer_stark_order_warnings()` 延後彙報。包裝好的環境入口見 [FTF cavity drives](../../simulators/ftf/environment/README.md#cavity-drives)。

## Accuracy, failures and lifecycle

`budget` 預設 `1e-3`，是有限正數。[逐段測試契約的 `assert_budget`](../../../../tests/simulate/evolution/contract/kernel_suite.py)對全部布居及能量基底前四態（索引 0 到 3，不足四態則全取）的 density block 各取最大元素差，各自與預算比較，不把兩者相加。執行時各 family 用自己的 guard 估計，不為每列求獨立參考解。此預算不證明整條序列的 full-density 誤差，也不驗證物理模型或基底收斂。以下是 [ADR-0078〈前置條件、guard 與數值失敗〉](../../../../docs/adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)在 API 的可觀察結果。

| 情況 | 呼叫端看到什麼 |
| --- | --- |
| 沒有可執行候選，或 checked 查詢沒有通過候選 | [`NoValidKernel`](exceptions.py) 是 `RuntimeError`，只報第一個耗盡候選的列群：結構 `domain`、來自 caller 的 `points`、內部表的 `segments`。`attempted` 是該群最後一輪的提案清單；有白名單時也列適用但先前拒收或被成本略過的候選。空 tuple 表示無候選。這份例外不能還原各輪順序；[選路查詢](#dispatch-inspection)若能回傳才會列候選。要看實際失敗前的 caller／worker 事件，用 [capture](#engine-capture)。 |
| 演化在用盡候選後照跑精度遭拒的 family | `paths.guard_failed_by_family` 按實際播放的 family 記段數。成功返回時發一則警告。不可執行的前置不符沒有這條退路。 |
| 明示略過精度且完成 | `paths.guard_unchecked_by_family`，不警告；沒有獨立精度 guard 的 family 也記指令，不算通過。 |
| 數值準備或播放失敗 | 傳出例外，不改選；已完成才發現超標則保留輸出，列在 `paths.exceeded_by_kernel` 並發一則 `RuntimeWarning`。只有 guard 在看到實際段首 density 後拒收、且該列還未推進的情況（live refusal）可以重選。 |
| 取消 | `cancel` 接受唯讀 `is_set()` 查詢；檢查時已取消便拋 `simulate.boundary.Cancelled`，不回傳部分結果。 |

讀出點轉回 DC 基底後，以 Hermitian `1e-10`、trace `1e-8`、最小本徵值 `−1e-8` 為合法容差。合法值原樣回傳。無效的有限矩陣取 Hermitian 部分、剪負本徵值並歸一。若不能歸一或最大複數元素改動超過 `budget`，拋出帶點 ID 的 `RuntimeError`。這是[輸出合法性](../../../../docs/adr/0078-evolution-module-boundary.md#evolution-輸出合法-density)，不是對參考解的誤差。內部段界與前綴不投影。`paths.max_trace_error` 在投影前計算，空工作為零。[Direct 積分](kernels/README.md#direct-積分)說明作用中取樣 knots 的停步、重啟與原座標相位。

一個 Engine 的呼叫序列化。Joblib pool 只在多 worker、多 timeline 時按呼叫開關；CPU kernel 不開自己的 pool。預設 preparation 每 worker 六個 chunk。Timeline 也是每 worker 六個，只有完整分類符合 [`timeline_layout` 的合批條件](_parallel.py)才改一個；該函式列平均列數、最少 timelines、便宜 gate／idle 的比例，以及 shaped/static 的例外。明示 `chunks_per_worker` 改 CPU 準備和 timeline 切塊，不改 GPU wave。Evolve 期間 native BLAS 限一緒；重疊的 Engine 共享限制，最後一個結束才恢復。不要在執行中從外部改 threadpoolctl。`close()` 可重複呼叫，等待 active work 並釋放裝置。

取消檢查在入口、geometry 批次間及合併後、WorkPlan 填入期間、準備與執行 chunk 邊界及回傳前。檢查不搶占單次計算，不能由此推出[整次取數的 Stop 目標](../../../../docs/adr/0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)。

`routing.RoutingHistory` 計同一 model namespace 下**相異的完整輸入**用量。每個內容 digest 只納入一次；該輸入在 canonical gate／multitone 鍵的列數照完整 inventory 記錄，含拒收、未駐留和借用的前綴。不為一樣的輸入再灌冷準備用量，不因快取清除而失憶。樣本序列與快取狀態不在 digest。歷史不是 LRU；相異內容和用量一直留到 `history.clear()` 或釋放。跨 Engine 或 source 借用同一份 history 時也須序列化。`ModelSource.close()` 清自有歷史，不清借來的歷史。`history.clear()` 使先前的 routing reuse 失效，即使路由選擇不變；不清模型、不重設 RNG 或時鐘。呼叫端保留結果時見[精確重用](#evolve-local-preparations-and-caller-reuse)。

## GPU backend

OpenCL 只替 `dop853` 執行合格列，不增加 family。Windows／Linux 用支援 `cl_khr_fp64` 的 driver；套件 extra 的安裝方式在 [ZCU-Tools 安裝入口](../../../../README.md#其他執行環境)。`gpu` extra 安裝 `pyopencl`，不安裝 driver，且不包含在 `all` extra。

| `Engine(backend=...)` | 裝置選擇及失敗 |
| --- | --- |
| `"auto"` | 首個合格列才偵測，按 CPU／GPU 工作量與 wave 大小比價。找不到可用裝置走與 `cpu` 相同的路徑。執行前 build 失敗只讓該維度／tableau 退回 CPU。 |
| `"cpu"` | 不做 OpenCL 偵測，適合 CPU 對照。 |
| `"opencl"` | 建 Engine 時就要求通過裝置偵測。合格列不比價；所需 program 建構失敗報錯。不合格的列仍可用 CPU。 |

GPU 執行中錯誤直接拋出。用 [`opencl_rows`](_dop853_dispatch.py) 查完整條件：固定 DC、無完整 collapse operators／flux waveform／shift、兩個覆蓋整列的 sampled tone、獨立未串鏈的 interaction-frame endpoint、100 ns 至 10 µs、至多 32 維，合併取樣網格至多 960 knots。`budget ≥ 1e-3` 用 DP5(4)，兩個局部容差各除以三，否則用 DOP853。每次 evolve 的 OpenCL tableau 在估價、build、執行和計數一致。

[裝置測試與快取](kernels/_dop853_opencl.py) 用固定三態案例將兩種 tableau 分別對 CPU 比對，容許每項 `1e-5`。探測及編譯快取位於 `<user-cache-root>/opencl/dop853/<digest>/`；digest 含裝置、driver、kernel 與編譯選項，包含維度和 tableau。磁碟冷暖不參與路由。按已就緒的列、維度和模型鍵組 wave，依觀測的 dispatch 時間控制批次，目標約 0.1 s，不讀 driver timeout。每步起始的 interaction-frame phasor 用 FP64，步內用 FP32。交回前轉回模型能量基底、對稱化並歸一 trace。

[CPU／GPU 比價](_dop853_dispatch.py)對 GPU DP5(4) 矩陣工作乘 0.68，launch／transfer／trial floors 不變。此係數依 [Intel Arc 上 d=24／32 的固定量測](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#gpu-backend)，與別次 paired FTF wall median 不混用。FTF 的[背景編譯](../../simulators/ftf/environment/README.md#ftf-的背景編譯)可預建兩個 tableau 的 program，只暖 cache，不自檢或選路。裝置分工見 [ADR-0078〈執行裝置與取消〉](../../../../docs/adr/0078-evolution-module-boundary.md#執行裝置與取消)。

## Dispatch inspection

[`routing.inspect_dispatch`](../routing.py) 接受與 evolve 相同的模型、整批輸入、`families`、`budget` 與 `cancel`，不接受 `routes`。它不演化使用者的 timeline、不記歷史用量，也不建立 reuse 事實。但 guard 可積分自己的 Floquet 週期及 sampled RWA 探針，必要時做 OpenCL 自檢，並可寫裝置偵測及自檢 program 快取，不編譯 workload point variant。CPU-only Engine 不偵測裝置。模型快取和 shift 登記仍可更新。

`rows` 依 batch、點、chronological split-span 排列。`RowKey(batch_index, point_id, segment_index)` 的 batch 和段從零數起，空 batch 仍佔 index，續算只數保留的段。每列另有絕對 `start_ns` 和 `duration_ns`。只有 `selected` 有最終 `family`。`deferred` 要等 timeline worker，`needs_prefix_input` 要等驅動前綴的輸入，`needs_state` 要等 Floquet 段起點的實際 density。

[`DispatchCandidate`](_inspection.py) 按首次提出排序，狀態為 `accepted`、`rejected`、`deferred` 或 `untested_after_short_circuit`。成本略過及結構上不適用者除非被提出，否則不列入；`multitone_gate` 可在查詢獲選而未建 gate。`scheduling_cost` 只衡量排 chunk 的相對工作量，DOP853 取 CPU 路徑的權重；短路未試時是 `None`。不能從這個欄位反推選路，因為查詢不提供用以選候選的冷建構攤提報價。完整流程見[選路圖](#decision-graph)。

### Constant RWA guard diagnostics

[`single_tone_rwa_diagnostic` 與 `SingleToneRWADiagnostic`](kernels/single_tone_rwa.py) 接受一個固定 flux 的 `SecularModel`（包含適用的 shift）、port、帶符號 GHz、gain、ns 時長及預算。用這個查 50 MHz／kappa2、strength、phase、pruning、維度和未計算欄位；kappa2 用最終 retention mask 之外的邊，含對角項，不以 phase graph 剪枝替代。低載波是拒收，不是非法參數。

### Constant-pair RWA guard diagnostics

[`multitone_rwa_diagnostic` 與 `MultitoneRWADiagnostic`](kernels/multitone_rwa.py) 查兩個常數 tone，含最終 mask 的 transfer、phase、維度與 `ε_dom²·Ω_ret·duration`。指標用帶 gain 的耦合，單位是 cycles，不乘 `2π`。同 port 的常數 pair 不通過。Sampled pair 不用這個查詢，改看整批 dispatch 或 capture 的群與抽查。

### Common-frame guard diagnostics

[`common_frame_diagnostic` 與 `CommonFrameDiagnostic`](kernels/common_frame.py) 查兩個 tone 的 denominator、coherent 與 bath 比較及第一個拒收的 `reason`。可重複 port；給完整 `EnvelopeSpec`，即使目前的段只用其中一部分。預算不改這些比較，不由起相、切片偏移或傳播初態決定。

RWA 指旋轉波近似，common-frame 檢查是把兩音搬到共同載波座標後估算省略誤差。三個查詢都從套件根目錄取用，同 guard 共用數值判斷；不改歷史、不選 family。`RWAGuardMetric` 有值、門檻和通過狀態；`RWAUncomputed` 沒有值，不當作零。看到某個值只代表算過，不代表它是停止比較的原因。實際錄製的候選狀態不包含這些數值或拒收原因。

## Routing telemetry

`routing.evolve(..., telemetry=True)` 在 `result.paths.routing` 提供唯讀 [`FamilyRouting`](telemetry.py)。未啟用時 mapping 為空，不讀 thread CPU clock。不啟用 telemetry 仍有 [`PathDiagnostics`](engine.py) 的 family 段數、物理 `duration_ns_by_kernel`、guard 計數、`reselected_by_family` 與 `execution_device`。成功重選的列，段數和長度算給實際執行的 family，重選次數算給拒絕 live input 的 family。

| 核對什麼 | 讀哪些欄位 |
| --- | --- |
| 邏輯用量和實際執行 | `rows`／`duration_ns` 包含共享前綴的每個 adopter；`dp54_rows`、`dop853_rows`、`opencl_rows` 計實際端點，前綴只執行一次。`opencl_detection_error` 記自動偵測或該維度／tableau build 失敗原因，無失敗為 `None`。`execution_device` 無 GPU 時是 `cpu`，有 GPU 時含裝置、driver、kernel 與 pyopencl 版本。 |
| 工作與時間 | `estimated_cost` 是相對排程單位；雙音計畫才另外給部分 `estimated_cpu_s`。`actual_cpu_s` 為 `prepare_cpu_s + apply_cpu_s`，含 guard 與 input binding，不含選路記帳、ADC 或 I/O。`frontend_cpu_s` 另記 caller 的 geometry 與 WorkPlan CPU；兩者不是 wall time。 |
| 重建或重拒了多少 | `prepare_key_builds` 計交給排程的 key slots 和 guard handoff（含丟棄的產品），相同 key 重建會再計；不是獨立光譜建構數。`multitone_gate` 計完成的 key build。`prepare_builds` 在 common frame 和 Floquet 計產品／frame 嘗試，含全拒收。`rejected_rows` 不含成本跳過。 |
| Sampled RWA 試算 | `admission_rows` 計實際跑完的 spot 檢查；在 common frame 則計指標評估。`probe_memo_hits` 另計借來的 spot 結果。`probe_integration_cpu_s` 是 `prepare_cpu_s` 內的兩路 probe 積分，不可再加一次。 |

[`merge_path_diagnostics`](engine.py) 合併邏輯用量和實際工作、聯集 point IDs、對 trace error 取最大值。CPU 與 GPU 合併保留 GPU 身分，兩個不相同 GPU 身分不可合併。完整結果重用保留邏輯段數、長度、產生結果的裝置和超標報告，不重計實際積分、準備、重選或 guard 警告。`cache_hits` 計 caller 保留的完整結果，不表示 Engine 跳過數值演化。環境只投影[明示的 acquire JSONL 欄位](../../simulators/README.md#acquire-telemetry)，不存逐列 method 或上述 tableau 計數。

## Engine capture

把 [`CaptureBuffer`](_capture.py) 傳給 `routing.evolve(..., capture=buffer)`。返回或擲出例外後讀 `buffer.records`，沒有 buffer 不凍結輸入。同次不能從兩個呼叫共用一個 buffer；可以依序累積。呼叫一開始在選路和前綴播放之前逐 batch 凍結，包含空 batch。每次有新 `capture_id`，每個 batch 一筆 `FrozenRecord`。

- `CaptureMetadata.complete` 標記這次是否成功完成。失敗時已凍結的批次留事件及 null guard 計數，沒成功凍結的批次沒有項目。成功時 guard 計數按 `capture_id` 計一次，勿按 batch 重複加總；空 mapping 是已知零。
- `routes` 留 caller／worker 各次分類與候選；provisional Floquet 先記 `deferred`，worker 另記實際狀態判定。`unchecked` 是使用者略過 guard，不是通過。`prefix_runs` 按共同前綴指定代表與 `{batch, point, segment}` adopters；不能將代表事件當成每個 adopter 各執行一次。
- `sampled_rwa_admissions` 留首個成員的 record，成員和 spot 可指向別的 batch。`max_density_error` 是 spot 兩路的最大複數元素差。`accepted`／`rejected` 是數值檢查，不是最後 route；`cost_skipped`／`not_probed` 留 null 差值。不補跑 guard，也不記探針 density 或成本。

底層檔案一律用 [`read_frozen_manifest`](frozen.py) 讀，capture 沒有另一個 manifest reader。再把個別 `FrozenRecord` 交給 [`read_capture_metadata`](_capture.py) 驗證 metadata，缺欄位、錯誤型別或多餘欄位會拋 `pydantic.ValidationError`。它不核對數值或欄位關係。舊的未版本化 metadata 讀成 null 版號及 null guard 計數。[跨批次前綴測例 `test_capture_records_prefix_representative_and_cross_batch_adopters`](../../../../tests/simulate/evolution/test_capture.py)展示 `routes[].prefix_run` 如何索引代表批次的 `prefix_runs`，以及 adopter 批次怎麼只留自己的續算事件。用[錄製檔檢查工具](../../../../tools/simulation-run.md#simulator-capture-inspection)檢視現有事件或接同 acquire 的 telemetry，不重新求解。事件選擇見 [Engine capture 討論](../../../../docs/discussions/2026-11-17-engine-capture-events.md)。

## Capture persistence

[`write_capture(buffer, metadata=...)`](capture_writer.py) 取一次 snapshot，原子發佈到 `capture_directory()` 下的新 `capture-<uuid4 hex>.json.gz`。空 buffer 也會寫零-record manifest。明示輸出路徑時改用 `write_frozen_manifest(path, buffer.records)`。`metadata` 為整份檔案的 JSON metadata，`read_frozen_manifest` 只回傳 Engine records。

`capture_directory()` 回傳絕對路徑 `<user-cache-root>/simulator-debug/v4/routing-guards-v1`，無副作用。`ZCU_TOOLS_CACHE_DIR` 與 [Numba cache](../README.md#numba-machine-code-cache) 用同一套 root 規則。Writer 不刪、不截斷、不做自動保留上限。累積紀錄要留 RAM，發佈同時配置整份 JSON 與 gzip。需要清理時，由使用者選擇並刪除檔案。讀不在目錄裡的 v4 檔要明示路徑。舊檔用相符 checkout 的工具，見[格式歷程](../../../../docs/storage-format-history/2026-12-19-simulator-physical-v4.md)。

無效的 cache 設定或取 records 時的錯誤向上拋出。發佈的 `OSError` 或編碼的 `ValueError`／`TypeError` 至多發一次 `RuntimeWarning` 後回傳 `None`，即使 warnings-as-errors；其他錯誤向上拋出。發佈理由見[寫檔討論](../../../../docs/discussions/2026-11-17-capture-publication.md)。環境何時發布見[共用 debug capture](../../simulators/README.md#debug-capture)。

### Capture measurements

[固定版本的 capture 量測](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#capture-measurements)分開冷／暖 Engine 和三種合成 acquire。只量這些批次的時間、壓縮檔大小及記憶體，不是容量上限。

## Frozen numeric inputs and references

[`FROZEN_PHYSICAL_VERSION`](frozen.py) 用於解譯物理輸入；[`SCENE_CACHE_VERSION`](scene_cache.py) 辨識 scene index 及目錄格式；`SEGMENT_NUMERIC_VERSION` 辨識算法數值語意，不用來檢查容器相容性。跨工具、獨立 solver 與缺件的責任分界見 [ADR-0096〈凍結數值輸入與參考解交接〉](../../../../docs/adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

| 操作 | 核對什麼 |
| --- | --- |
| [`physical_input`／`read_physical_input`](frozen.py) | 重建初始 density、排程 flux levels（含 DC）、連續 waveform 用的 expansion、slow subdivisions 和完整 batch。保留分段 shift 和續算輸入，不存 source shift registry。新 source 有自己的空 history；未列 model level 拋 `KeyError`，呼叫端用畢關閉 source。 |
| [`write_frozen_input`／`read_frozen_input`](frozen.py) | 單筆容器核對 physical version 與 `physical_sha256`。`canonical_json` 排 key 並以 real/imag 編複數；`digest` 為 SHA-256。`oracle_sha256` 排除 model namespace，並省略恰為零的相位參考，不等於 reference key。 |
| [`write_frozen_manifest`／`read_frozen_manifest`](frozen.py) | 有序 gzip JSON，以物理版號、完整與 oracle hashes 核對每筆 `FrozenRecord`。拒絕重名、重複 flux level 或畸形的浴；metadata 不交物理 decoder 解釋。 |
| [`read_scene_records`／`write_scene_record`](scene_cache.py) | 依 `FrozenIndexEntry` 顯式列出的名字、physical／oracle／metadata digest 讀寫單筆 manifest。檔名用 physical／metadata 的 16 字元前綴，核對則用全值。缺件的 `FileNotFoundError` 列出名字及身分；不修補或重算。 |
| [`reference_key`／`load_reference`／`write_reference`](reference_cache.py) | NPZ cache key 使用 identity-free physics、兩組 solver tolerance 和 convergence limit，不含 history 或 solver identity。只讀指定匹配檔，缺件直接報錯；寫入不會求解。 |

物理 v4 的每個 track 必須寫 `phase_reference_ns`，為 `[numerator, denominator]` 的最簡整數比，分母為正。獨立參考解的數值身分省略 `[0, 1]`，沿用零參考舊 key；任何非零參考都參與 key。可選 `exact_timing` 物件帶 `time_base`（MHz 最簡整數比）、`start_ticks`、`duration_ticks` 和 `sample_period_ticks`（與包絡候選對齊，未知週期為 `null`；全未知可用空清單）。寫入時無精確時間就省略物件，讀取時顯式 `null` 不合法。有精確時間時，完整和參考解身分都保留它。模型列中，**缺欄位**的 `coherence_groups`／`collapse_operators` 解成空 tuple；**顯式空清單**、null 或型別錯誤皆拒絕。JSON 存在時須為非空有序 list，記憶體的 decoder 也接受非空 tuple。群組的每條線是 `[target, source, amplitude]`，振幅 ns⁻½；完整跳躍為模型維度的有限複數矩陣，單位相同。舊容器即使 hash 一致也拒絕。背景見[v4 格式歷程](../../../../docs/storage-format-history/2026-12-19-simulator-physical-v4.md)。場景位置與生成步驟見[凍結場景工具](../../../../tools/simulation-benchmark.md#freeze-numeric-scenes)。

### Reference solver limits

獨立的 [lab-frame `reference_timeline`](../../../../tests/simulate/evolution/contract/reference.py) 和 [interaction-picture `interaction_density`](../../../../tests/simulate/evolution/contract/interaction_reference.py) 都解全 drive、方向率、純退相干和共同浴，不取產品的 bath maps。兩者把群組的功率從 rank-one recycling 扣除，再以完整跳躍矩陣或按線對加總恢復交叉項。兩者皆拒絕 `segment_shifts`、完整 `collapse_operators`、full superoperator 或帶 `exact_timing` 的輸入；不以捨入後的時間替精確事件產生參考解。用[測試側 producer](../../../../tests/simulate/evolution/contract/family_pareto_reference_producer.py)選 solver 的方式在[凍結場景工具](../../../../tools/simulation-benchmark.md#freeze-numeric-scenes)。

## Decision graph

[Kernel 維護頁的選路圖](kernels/README.md#選路圖)按固定／移動 flux、折疊後 tone 數、完整用量、數值 guard 與 live refusal 找 dispatch owner。明示路由的用法見[公開入口](#public-entry-points)。

## Kernel summary

[Kernel 的 family 表](kernels/README.md#family-適用域與放行)查每一族的適用域、guard 和備援，含雙音 Floquet 的三種放行及逐列 kick 計價。想看某列實際是否合格，用 [dispatch inspection](#dispatch-inspection)。

[精度矩陣](../../../../tests/simulation.md#evolution-精度矩陣)以讀出點的完整複數 density 最大元素差對獨立 Lindblad 解，不是逐段或布居誤差；參考解的收斂條件也列在該節。

### 選路校準的歷史證據

[固定版本的 kernel 表及 guard-edge 數字](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#kernel-summary)保留 kappa2、common-frame 合成邊緣以及耗散 DC 冷估價的測量條件。[同版選路圖的低載波校準](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#decision-graph)量的是布居，不是新 family 或 guard 的 full-density 驗收。

### Constant-pair guard evidence

[常數雙音 guard 討論](../../../../docs/discussions/2026-11-16-constant-multitone-guard-diagnostic.md)記 A16 與門檻的來源。用 [A16 builder](../../../../tests/simulate/evolution/contract/multitone_cases.py)與 [checked admission](../../../../tests/simulate/evolution/kernels/test_multitone_rwa.py)查拒收；[精度矩陣的 `test_constant_multitone_guard_edge_density`](../../../../tests/simulate/evolution/contract/test_accuracy_matrix.py)用 `constant_multitone_guard_case`，不是載波邊緣案例。完整數值、C2b／O1 的估價範圍見[固定版本的 guard 證據](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#constant-pair-guard-evidence)。

### Family advantage evidence

[Family 優勢場景](../../../../tools/data/family_pareto/README.md#family-優勢場景)列合格優勢和未找到優勢的候選；[雙音 Floquet 重驗](../../../../tools/data/family_pareto/README.md#雙音-floquet-重驗)只適用於該場景。去留規則見 [ADR-0096〈Family 去留〉](../../../../docs/adr/0096-simulation-validation.md#family-去留合格只比耗時)。

### Recorded real-workload evidence

[固定版本的實際工作負載表](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#recorded-real-workload-evidence)保留 L／I 等歷史結果，按 mode、clock 和相同 companion 比較，另列不重測時間的 kappa2 固定候選驗收。不把拒收、被 companion 阻擋或未驗列當合格或零誤差。這份歷史表的 Floquet 列早於[共用浴後的重驗](../../../../tools/data/family_pareto/README.md#雙音-floquet-重驗)。新場景用 [Pareto 場景庫](../../../../tools/data/family_pareto/README.md#場景範圍)，不把舊表的優劣套到新輸入。

### CPU DP5(4) accuracy

[DP5(4) 討論](../../../../docs/discussions/2026-11-18-short-dop853-dp54.md)記 FTF 和局部容差選擇的脈絡；[固定版本的精度摘要](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/evolution/README.md#cpu-dp54-accuracy)區分 CPU spike、矩陣與 OpenCL 對照。這些不是更緊預算、較長列或完整序列的通用誤差界。現行 tableau 的條件見 [Kernel 表的 direct 積分](kernels/README.md#direct-積分)。

### t6 只保留 direct

`t6` 在恆幅單音域只走 direct，不按重用數另建 channel，不為 channel 掃 acquire 或比價。這不限制其他 family 的 period channel。若有高重用場景，可依新證據重評，不留相容性分支。**依據。** 使用者 2026-11-15 裁定，見 [t6 channel 移除討論](../../../../docs/discussions/2026-11-15-t6-channel-removal.md)。[Direct 積分](kernels/README.md#direct-積分)有 `t6` 的 guard、準備鍵與播放。

## Adding a family

依 [Kernel 維護流程](kernels/README.md#新增-family)找 classifier、kernel 和測試位置，[ADR-0078〈演化改動的准入〉](../../../../docs/adr/0078-evolution-module-boundary.md#演化改動的准入)規範何時需要獨立驗證。

## Row plans and the kernel seam

[Kernel 內部接縫](kernels/README.md#內部接縫)列 `Prepared`、`RowPlan`、guard handoff 與未演化才可重選的條件。

## WorkPlan and cache ownership

[Kernel 的 WorkPlan 與準備壽命](kernels/README.md#workplan-與準備壽命)說明完整 acquire 的群組、資源、workspace、probe memo 和退役。Caller 保留完整結果的契約在下一節，不是保留 kernel 產品。

### Facts and algorithm groups

[Kernel 的分組與 spectral 重用](kernels/README.md#facts-與演算法分組)列 CF4 anchors、carrier workspace、Sambe 共用頻譜和 Floquet frame 的分組，也說明單音 RWA 借用稀疏分區的壽命。CF4 anchor 座標不因快取冷暖或部分列拒收改變。

### Evolve-local preparations and caller reuse

有點的 `routing.evolve` 隨結果回傳一份不可變的 `RoutingFacts`。紀錄不含密度，也不延長 `ModelSource` 的壽命。保留結果時一起保存 `EvolutionResult.routing_facts`；合成多次結果時依演化順序接起來。換 Engine 或物理輸入改變時，由呼叫端丟掉保存的結果和紀錄。

以原 `ModelSource`、保存的紀錄、相同的 `budget`、有效 `families` 和 `routes` 呼叫 [`routing.reuse`](../routing.py)。它以目前 history 的用量逐段比價，不建 geometry，也不演化。全部通過才回 `True`。路由改變、history 清除，或用量增加到[單音成本下界](kernels/README.md#成形單音)不足以確認原選擇時，回 `False`，呼叫端要重算。重算仍可能選到原路由。第一份不通過就停止，已通過的用量會記入；相同內容不重複計數。沒有點的演化不帶紀錄，拿空紀錄要求重用會拋 `ValueError`。

模擬環境如何保存和淘汰結果與紀錄，見 [Simulators〈Preparation cache〉](../../simulators/README.md#preparation-cache)。

## Algorithm ownership and reuse

[Kernel 算法 owner](kernels/README.md#算法-owner)列共用浴的相干轉移、各 family 的對接方式和共用數值模組；[ADR-0078〈算法內聚，共用數值有單一 owner〉](../../../../docs/adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)定義跨模組責任。

## Joint-Fock prototype

[`joint_fock_spectrum`、`JointFockRequest`、`JointFockDiagnostic`](joint_fock.py) 是獨立入口，不接 Engine、acquire 或 ADC。主路徑用 `[0,2]`、兩個量子腔，在探測前先照射以建立腔場，這段稱 prefill；主路徑從其結束後掃 cutoff。[`analytic_prefill`](_joint_fock_two_level.py)用解析腔場與指數躍遷權重積分一次向下跳躍的貢獻，不把 prefill 切成數值時間步；若向上率乘 prefill 時長大於 `1e-12` 即拒絕。診斷則從物理 vacuum 起數值推進，可保留 `[0,2]` 或 `[0,1,2,3]`。診斷使用完整模型算 RWA 係數及虛態再投影，故兩路的差不只來自截斷。

時間步長上限為 1 ns；診斷可指定更小的 `step_ns`，每段等分，零時長不演化。不剪布居、不修 density、不自動縮步重試；非有限值引發 `FloatingPointError`。Cutoff 選取取樣無跳與單跳路徑對應的位移 coherent 腔態（pointers），不證明含所有多階躍遷的截斷誤差。原實驗見 [joint Fock 效能研究](../../../../docs/discussions/2026-10-21-joint-fock-performance-study.md)；原型的時間量測不可當成現行步長下的速度。
