# `zcu_tools.experiment` — 實驗層

**Last updated:** 2026-12-04，實驗 cfg 與首發等待

**讀者：** framework-dev。實驗介面、Run 資料、持久化映射與裝置操作邊界。

`experiment/` 定義實驗介面、Result 與保存資料之間的映射，以及實驗 cfg 的支援機制。這個位置不表示其現有程式碼均與 QICK 無關。`cfg_assembler.py` 提供 Run mapping 的共用值型別，`utils/sweep.py` 使用 `program.v2` 的 `SweepCfg`。程式指令的建構與 acquire 由 [program/v2](../program/v2/README.md) 及 [experiment/v2/runtime](v2/runtime/README.md) 接合。

## Shared async script host

`script_host.ScriptHost(scope)` 接 caller 以 catalog 名建立的 workflow／recipe 根，建構時不啟動 thread 或 loop。`run(coroutine)` 在呼叫它的 worker 執行一次作者 coroutine，完成 finally 與 executor drain 後返回或 raise，不能重用。`await call(fn, scope=None, name=None, on_completed=None)` 在 executor 執行 `fn(CallContext)`，回 CallResult。未填 scope 時 operation 掛根，不預建 iteration。Context.scope 是該 operation child。子層取消由 owner 合作回傳，Host 不判斷資料完整度。Root 與 live_paths 是公開讀取介面。正常 executor completion 回到 worker loop 時先呼一次 on_completed，再檢查根取消；fn 或 hook 的真錯誤原樣傳播。作者 Task 不會被 cancel，finally 留在同一 worker。

`await ask(question)` 以唯一 request id 等待具名 Answer，`answer(request_id, answer)` 驗證當前問題；錯誤、重複或遲到答案不消耗新問題。根取消會釋放 Ask 並 raise 普通 ScriptCancelled，作者 ask 不回 Optional。根取消前已開始的 call 先 drain，發布 completion 後再 raise。ScriptCancelled 不存進 Host.error。

`control(fn)` 把數微秒級的 memory-only callback 排入與 cancel／answer 相同的 loop 序列，呼叫端等待回傳值或原例外。Fn 不 await、不阻塞、不 I/O，也不重入作者程式。Worker 上 inline 執行，foreign thread 經 call_soon_threadsafe 與 acknowledgement；run 前或 loop 關閉後 raise RuntimeError。`cancel(scope=None, expected=None)` 的 child 選擇器在 loop 序列匹配。根取消則在 Host lock 內設 token 並記 typed ack，第一次呼叫也不等 loop notification。根 ack 的 active_path 固定為根路徑，重複請求回同一 ack，不再排 notification。Loop 稍後釋放 Ask。Ack 不表示作者 finally 或 executor 已 drain。Scope 也可填 label#N。省略 scope 選根，明填時使用 Scope resolver 與 `CancelResult(cancelled, reason, active_path, candidates)`，acknowledgement 不表示 operation 已 drain。Acquire 只停一次取得，Schedule 停該段後續取得，iteration 停本輪，下一個顯式 iteration 使用新 token，run 是當前 operation 的別名。Recipe runtime 另用 control 原子檢查當前 tab.run token，analysis／Ask／閒置時 run cancel 是 no-op。`close()` 合作 drain，off-worker 等到 coroutine／finally／executor 完成，worker 自己呼叫時只請求停止，不自等。

CallResult 原子擷取 fn 完成時的 stopped 事實，只表示 operation 自己的 token 已 set，不推斷子孫取消或資料完整度。Host 與 Workflow env 每個 operation 只呼叫一次，不丟棄合作停止的回傳值，也不自動重跑外部效果。Scope.commit 同步寫 snapshot，不更換 iteration。根取消後作者 finally 可同步保存已有成果。

`Scope(kind, name=None, stop=None)` 建立 workflow、recipe 或 run 根。`child(label)` 建作者 child，`branch(kind, name=...)` 建 iteration、operation、schedule 或 acquire。兩者都以 with 或 release 收尾。Name 若非 None 必須非空，且不得含 #、/、:，作者 label 也不得使用保留 kind。路徑使用 `workflow:<name>/iteration#1/operation:T1#1`，同 parent 的各 kind 從 1 編號。`active_path` 在第一個 fork 停下，`live_paths` 列出所有存活葉的完整路徑。

WorkflowEnv 繼承同一個 Scope，host.root is env。Child 透過注入的 ScopeRuntime 執行 call／setup_device／wait_until，沒有目前 scope 或 experiment 到 workflows 的反向 import。共用 outcomes、facts、identity 與 RunFunction 由 operations.py 擁有。Scope 的 identity 與 get_device_cfg 由根提供並給 child 繼承，缺能力在使用時 raise MissingCapability。需要 workflow 圖的 helper 明收 plots。

Scope.dir 第一次使用才建目錄，按 kind／作者 label 與六位 sequence 鏡射，name 不進目錄名。每個 scope 同步 commit 一次，record.json 保存 scope_path、name 與全 run commit_seq。後續 record mutation 不改快照。Root commit 寫 data root。作者用 env.iterations() 決定 iteration 壽命，generator 的 next／close 釋放前一趟／最後一趟。

`scope.cancel(selector)` 搜尋整棵存活子樹，唯一匹配後設定 stop。Selector 可用 kind、kind#N、operation:name 或完整葉路徑。多筆命中回 reason="ambiguous" 與 candidates，不任選最新 child。`scope.cancelled` 表示自身停止，`scope.stop` 供低層 bit API 使用。StopSignal 負責出生繼承與向下停止。release 只解除父子關係。Host 不追蹤子孫取消來判定資料完整度。

`Schedule(buffer, scope=..., name=None)` 在 context 入口建立 schedule child，每次 acquire 建立 acquire child，退出時 release。`RunContext.scope` 將當次 run 或 operation 的顯式 scope 交給 core；底層 driver、clock 與 program builder 仍只接 stop bit。

Recipe 與 workflow 都使用此 host，作者以原生 async／await 等待，不使用 generator protocol 或 ScriptDriver。Workflow 在作者 finally 與 executor drain 後嘗試關閉所有 progress bars，再發布終態。Cleanup 失敗保留原始執行錯誤並附 note；沒有執行錯誤時，cleanup 失敗使 run failed。

## Explicit simulation environments

`simulation.py` provides `SimulationEnvironment`, `white_noise`,
`load_environment` and `closing_environment`. A trusted Python file defines zero-argument `build_environment`.
It returns a bound SoC, its matching compile config, the exact populated
`DeviceManager` and a public description. GUI and Notebook share this bundle;
there is no controller argument, registry discovery or runtime mode switch.
`create_device(type_name, address)` retrieves explicitly addressed startup
FakeDevices from their process-wide class container, preserving model bindings
and settings after disconnect/name changes. The environment keeps only modeled
address metadata, not another instance registry. Unknown types/addresses fail
explicitly. Anonymous startup devices have no reconnect identity.
Successful builder return transfers cleanup to the host. Read the
[acquisition environment contract](../program/v2/simulation/README.md) before
writing a builder or numeric source. Public Run metadata contains only the
optional opaque `simulation_id`; private acquisition inputs remain on the binding.
`white_noise(soccfg, *, std_adc, seed, routes)` requires a caller-built QICK
profile, ADC sample standard deviation, seed and wiring. `routes` is a tuple of
(generator, ADC) pairs or `"all"` for every generator × ADC pair. The environment
does not infer board settings or select a profile file. WhiteNoise numeric code lives in `simulate.white_noise`. This composition root
wraps its statistics and complete raw source in program's `IntegratedRound`.
Decimated acquisition keeps per-execution `RoundSignals`. ADC and white_noise
structurally satisfy program's `RawShots` without importing program. Processing
or a getter requests shots from a separate retained identity. Direct means keep
their existing moment calculation and RNG stream.

The physical models live in [`simulators`](../simulators/README.md), above the framework.
The `framework-no-simulators` import contract prevents framework packages from importing them.
[`ftf`](../simulators/ftf/environment/README.md) composes a named YAML sample, fixed V/A memory devices,
fixed-coordinate joint circuits, explicit evolution/population conversion and the
single-receiver ADC. It uses the same bundle and acquisition contracts, without
adding GUI physics or exposing state labels to ordinary Run metadata.

[`single_fluxonium`](../simulators/single_fluxonium/environment/README.md) plans complete microwave/fast-flux
timelines and assembles a one-source mock environment. Its source composes DC-basis
population conversion, one-cavity ADC statistics, deferred raw shots and decimated
traces. Hosts can call the optional `SimulationEnvironment.close_backend` after
acquisition drains; device cleanup remains separate.

[`six_fluxonium`](../simulators/six_fluxonium/environment/README.md) composes six independent single-cavity
sources with six local DC drivers and one shared coil. Each circuit uses the sum
of its local and coil reduced flux. The caller's model YAML selects mux and
pulse generator/ADC routes; gen0/ADC0..5 and gen13/ADC6 are the supplied YAML
example, not fixed runtime channels. The independent board YAML owns channel
counts, types and clocks; the caller must keep both YAML files consistent.
Readout uses per-point nearest-bare-cavity routing. Sparse integrated histograms preserve
marginal counts without building a joint model; raw shots retain physical ADC
sources independently of backend lifetime.

`readout_plan.py` owns shared QICK drive/readout waveform conversion without
settings or circuit physics. `drive_track` converts compiled start and duration
ticks separately, so identical duration ticks give identical durations at any
onset. The track ends at `start_ns + duration_ns`, which can differ by one ulp
from converting the absolute end tick. The readout planner converts absolute
start and end ticks separately. Neither path resnaps to 2 ns. All three
environments share this timing, carrier-phase and envelope contract.
See [ADR-0084](../../../docs/adr/0084-simulation-integer-time-base.md#時間契約).
`classify_readout` separates terminal blocks, triggered nonterminal projective
reads and untriggered cavity drives at each point. Projective reads group the
coherent tones and bound receiver triggers at one projection time. The planner
uses the ADC conversion to subtract the receiver's flight time from the window
endpoints without moving the sample grid. A block's pairing interval starts at
emission and includes ringdown until the next block starts or the point ends.
The planner records each window's intersecting blocks separately. The last
intersection sets its owner. At one point, windows with the same ADC and owner
share one event and one pulse history: the union of their intersecting blocks,
once per block. An earlier member pulse can leave a field in a later window that
does not intersect that pulse's block. Membership never comes from another ADC
or owner. ADCs observing the same event share the CTMC path, not pulse lists or
receiver noise.

A window entirely before the first block produces only its receiver baseline.
It uses an existing event without field grids for that ADC at that point.
Across points the planner first fills the per-event grid counts set by field
windows. Remaining baseline grids use an event with no field grids at any point,
preferring terminal. The planner neither mixes baseline and field grids nor adds
a projection. It rejects an unrepresentable placement with the ADC, trigger and
reason.
`ReadoutPartition.terminal_pulses` retains terminal tones even when no ADC observes
them. Projective block counts and each ADC's per-event grid counts must match
across points.
`read_event_contents` detaches each trigger's matched pulses and grid.
`readout_contents` detaches terminal pulses and ADC grids without pairing.
Callers can opt in to `allow_receiver_only` on `classify_readout` and
`readout_contents`. If the selected generator has no active pulses at any point,
classification returns no pulse blocks and contents retain the bound ADC grids
with empty pulses. Each point's first trigger supplies its endpoint. Missing
terminal pulses at only some points still raise `ValueError`.
Both content functions pass each trigger's demodulation frequency and phase to
its sample grid. `logical_event_contents` retains chronological physical events
and each grid's original channel-local trigger column. `map_readout_events` localizes phases,
expands point/event contents and supplies the per-content output permutation.
Single and FTF share this mapping; six uses single's preparation interface.
The shared planner converts common-origin carrier phases to pulse-local phases. Environment planners supply
`ReadoutDrive` calibration and retain responsibility for receiver binding,
physical models, evolution and sampling.

Before evolution or sampling, each environment also requires equal projective
counts and per-ADC/event grid counts across templates in one numeric preparation.
Conflicts name the templates and layouts. Six applies this rule per routed
physical source, not across independent cavities. Single's public `preflight`
validates a cavity's complete ADC observation set; `prepare_readouts` builds one
shared projection chain. Six preflights all routed sources before preparing any.
All ADCs retain the same logical-event axis, using empty grids for events they
do not observe. No ADC must observe terminal, but each must observe some event.

Environment runtimes apply rank-1 DC energy projections at the start of each
triggered nonterminal readout block. FTF resets the cavity field to vacuum at
each projection and continues each DC state whose probability meets the floor
once per point and layer. ADC samples one chain per shot for raw
and trace, keeping herald and terminal reads paired. Compact integrated bins
encode per-event state counts, not a physical joint across events. Program uses
single-shot IQ for masks, classification and reducers when those require shots.
ADC CTMC jumps during herald affect IQ only, not later density evolution. The
projective model excludes MIST, IQ-clustered projection and data-dependent
feedback for active reset.
Pruning thresholds and diagnostics belong to the
[single](../simulators/single_fluxonium/environment/README.md#complete-timelines),
[six](../simulators/six_fluxonium/environment/README.md#routing-and-acquisition) and
[FTF](../simulators/ftf/environment/README.md#cavity-drives) settings/runtime contracts.
Templates without projective reads retain their existing raw, integrated and
decimated outputs.

## Offline experiment probe

`probe` 是可獨立呼叫階段的 Python package，不提供 CLI 或全流程 wrapper。
操作、靜態檢查與看圖驗收見 [tests](../../../tests/README.md#實驗定義)，
腳本片段與命令見 [lab 驗收說明](../../../zcu_lab/README.md#實驗定義的離線驗收)。

| API | 輸入與效果 | 回傳 |
| --- | --- | --- |
| `probe.run_stage(experiment, cfg, environment)` | 借用 caller 的 SimulationEnvironment 執行公開 run，驗 Result shape／dtype 與 AXES_SPEC，更新 live 圖。不存檔或分析。 | RunStageResult 的 record、elapsed_seconds 與 pngs。 |
| `probe.save_stage(record, spec, directory)` | 寫 directory/data.h5，再 native restore 並逐欄比較。不執行 run 或 analyze。 | SaveStageResult 的還原 record、native_path、roundtrip_equal 與 cfg_issue。 |
| `probe.analysis_stage(experiment, record, options)` | 對明確來源呼叫公開 analyze。不執行 run 或存檔。 | AnalysisStageResult 的 analysis 與 pngs，analysis 保留實際回傳物件。 |

`run_save` 擁有 run／save 與回傳型別，`analysis` 擁有 analysis 與回傳型別；
package root 按選用名稱 lazy re-export 這些 API 與 `compare_roundtrip`。

Save 與 analysis 可直接接 caller 構造的 RunRecord，無須先呼叫 run。
分析 options 沿用 experiment.analyze 的簽名，caller 明填。各階段傳出原始例外。
Save 比較不符時回 `roundtrip_equal=False`；I/O 或 restore 失敗仍拋錯。
`cfg_issue` 是 native restore 的 cfg 診斷，cfg 無法還原時 record.cfg 為 None。

Run 與 analysis 的 `pngs` 是 `dict[str, bytes]`，階段不寫圖片或建立暫存目錄。
Key 是 `live-`／`analysis-` 加 URL-escaped 圖名與 `.png`。
兩者使用 Agg canvas、figure 目前尺寸與 100 dpi。`run_stage` 在 `plots.finish()` 後才編碼 PNG，
因此每張 Live 圖只回傳末格，不保留中途進度幀。
[`NonPresentingHost`](../plotting/README.md#操作與呈現) 不開視窗，但仍執行[原生 artist 更新](../plotting/README.md#原生-matplotlib-更新)。
Caller 自行保存 bytes 並逐張看圖。建立 Plots 前套用[共用樣式](../plotting/README.md#預設外觀)，
實驗的原生 Matplotlib 參數與 style context 可覆寫外觀。
Caller 負責環境 backend 與 devices 的清理，階段不更改 seed 或接線。
以 `with closing_environment(env) as env:` 借用已建好的環境。離開時先呼叫可選的
`close_backend`，再關閉所有 devices；正常返回與例外離開都清理，backend 清理失敗仍關閉 devices。
進入前須已完成 builder，離開前須 drain acquisition。清理錯誤傳出，不自動重試。
既有手寫關閉區塊可維持原樣，frozen `SimulationEnvironment` 不實作 `with env`。
Snapshot 檔案與比較由 [`tools/probe_snapshot.py`](../../../tools/README.md#probe-snapshots) 擁有，
不放進 stage 結果或 `experiment` 的檔案格式。

`probe` 按公開名稱載入 stage owner。單獨 import `probe.generators` 不載入 acquisition 或 simulation。
`probe.generators` 提供兩個資料生成機制，所有參數都由 caller 明填。
`synthesize(model, xs, params, *, noise_std, seed)` 只做一次 `np.asarray(model(xs, *params))`，
再對每個輸出元素加獨立高斯噪聲，complex 的實部與虛部分別抽樣。
Model 可回傳 array-like，兩個長度 N 陣列的 tuple 會轉成 `(2, N)` 陣列。
Caller 直接 import fitting 的公開模型，例如 `zcu_tools.analysis.fitting.expfunc`，
按該模型簽名填 params。Model 決定 shape，probe 只驗 xs 有限非空及 noise_std 有限非負。
`sample_iq_shots(population, *, g_center, e_center, width, shots, seed)` 按每列的 excited
population 選 g／e 中心，再以 width 作為每個 quadrature 的高斯 sigma。
它回傳 shape 為 `(len(population), shots)` 的 raw complex128 IQ，不回 histogram。
Population 是一維有限的 [0,1] 機率，可空。Width 有限且非負，兩個中心有限。
Shots 是非負整數，不接受 bool，零 shots 回零欄。GE 用 `[0,1]`，對稱錯置用 `[p,1-p]`，
population 曲線也用同一函式。兩個機制都只使用本地 RNG。
Caller 用實驗自己的 Result 型別包裝陣列，再組 RunRecord 交給 save 或 analysis。
框架測試的合成輸入與 lab 驗收邊界見 [tests](../../../tests/README.md#實驗定義)。

`probe.compare_roundtrip(original, restored, *, spec)` 也可比較 caller 已還原的 Result。
Shape 與 dtype 必須相同。`None` 只與 `None` 相等，不等於陣列。Run 階段的 exact dtype 檢查只略過缺席的 optional variable，其餘 field-backed arrays 照常驗證。AxesSpec 與 GroupedAxesSpec 的軸、資料通道與固定 Run 值中，scale≠1 且比例有限非零的浮點 Result 欄位，容許每個實數／虛數分量相對誤差 ≤2·eps，absolute tolerance 為0。
eps 取實際實數分量 dtype 的 machine epsilon，不隨 scale 大小改變。此上界涵蓋以同一 scale 各乘、除一次的正常有限值捨入，不放寬 underflow 或 overflow。
固定或自動產生的軸沒有 Result 欄位，不加入縮放欄位映射。
NaN 分量位置與 infinity 符號必須相同，其他欄位及整數陣列保持 exact 比較。
同一 Result 欄位在分組宣告使用不同 scale 時，各 slice 按自己的 scale 比較，回傳仍為 bool。
Slice 由 VariableZSpec 的 index 與 index_axis 選取。
每個不符 slice 由 `zcu_tools.experiment.probe` logger 記 WARNING，其餘可比 slice 繼續比較，相符 slice 不記錄。
Warning 指出欄位、index_axis、index 與 shape、dtype 或 value 差異。整欄 shape 不符時 index_axis 與 index 為 None。
重疊區域須符合每個宣告的比較規則，未宣告區域維持 exact。
逐欄比較涵蓋 run-only 欄位。原值在還原後變成 `None` 時仍記為差異，後續欄位照比。
既有測試見 [`test_save_stage.py`](../../../tests/experiment/probe/test_save_stage.py) 的
`test_scalar_field_restored_as_none_reports_dtype_and_keeps_comparing`。這個案例直接測 `compare_roundtrip`，不測 `save_stage`。

固定 Run 值的保存驗收見 [lab 的 T2Echo 保存範例](../../../zcu_lab/README.md#準備-python-檔)。

## 實驗介面與資料

`artifacts.AnalysisDocument` 擁有 analysis JSON 信封。`to_doc()` 回傳可放進通用容器 `docs/analysis` 的有限 JSON object，容器不解釋其鍵。既有 artifact encoder 仍產 `analysis/<pane>.json`，不改 SaveLayout 或 ledger。選用 AnalysisDocument 時不載入 artifact saver。

- `records.py` 的 `RunRecord` 配對 nullable cfg、純 Result 與中性的 `metadata: JsonObject`，metadata 預設為 `{}`。建立時 deepcopy cfg 與 metadata，Result 保留 caller 的陣列引用。Record 不解讀 metadata 的 key，也允許作者分批補入內容。`metadata.py` 的 frozen Pydantic `RunMetadata` 是 native 文件 schema。產生方用 `RunMetadata(...).model_dump(mode="json")` 填入 record，整份讀取用 `RunMetadata.model_validate(record.metadata)`。逐欄讀取用 `RunMetadataContent(record.metadata)`，property 只驗請求欄位，snapshot 或 provenance 則驗完整區塊。欄位解析失敗時拋 `MetadataFieldError`，繼承 `ValueError`，保留 `field`、`document_path` 與原始 cause。預覽只隔離這類錯誤，不隱藏其他規劃失敗。`has_native_metadata(document)` 只檢查 schema 必填 key 是否齊全，不驗值。前端用它判斷預覽、ledger 與 Save 是否有 native 證據，逐欄讀取不要求其他 key 齊全。輸出 Labber path 只在 SaveReport 與 ledger 中。
- `RunSnapshot` 記錄 entry_name、point 與 roles，不含 entry UUID。舊 metadata 的 entry_id 被忽略，不從它推導名稱。
- `metadata.ParameterSnapshot` 保存 resource-owned 參數內容、library Specs、authored aliases 與 fixed names。它不含持久 target 或 storage。還原時不預驗未使用的區塊，讀取 owner 在使用值、Spec 或 alias 時報錯。GUI Run 在提交 worker 前固定這份 snapshot，Save 使用 RunMetadata 中的內容，不重新捕捉 live point。
- `base.py` 的 `Experiment[Result, Cfg]` 只宣告 `AXES_SPEC` 與 `run`、`analyze`、`post_analyze` 簽名。未實作的操作 raise `NotImplementedError`，無持久化宣告時 `AXES_SPEC=None`。核心不保存上次結果，也不提供存讀方法。NotebookExperiment 管理 records，NotebookAdapter 只綁定可重用環境。`native_persistence` 的 `save_run(record, path, spec=...)`、`load_run(path, spec=...)`、`load_run_with_metadata(path, spec=...)` 與 `restore_run(container, spec=...)` 接明確宣告。`save_labber(record, path, spec=..., comment=..., tag=...)` 另作單檔 Labber 匯出，cfg 缺失時拒絕。路徑都是本機 `Path`，caller 選路徑與覆寫政策，不提供 server_ip／port 或格式猜測。只有 Labber 的舊檔須先用 `migrations/` 離線轉換。
- `native_persistence.py` 的 `prepare_run_data` 將明確 RunRecord/spec 映射為 `PreparedRunData`，持有 SI `Container`、`CfgSnapshot`、原始 `LabberMetadata`、Labber layout 與變數選集。準備先用 [datafile 公開的 `validate_variable`](../datafile/README.md#container) 驗證所有 present SI variables，包括不匯出的變數。失敗訊息帶 experiment tag 與 `/vars/<name>`；準備不做 I/O，也不要求 metadata 或 Labber common grid。`to_labber_container()` 投影匯出選集，不改寫 native 變數。`to_container(record.metadata)` 驗證 native schema、experiment tag 與 JSON，再加入 `docs/cfg={values,cfg_type,schema_version}` 與 `docs/metadata`。Metadata 的所有 key 原樣保存，包括作者自加與已廢棄的 key。Load 將檔內 metadata 原樣放入 record，不預驗未用欄位。非法文件的錯誤指出來源檔。`save_run` 只收 record，不另收 metadata；缺 metadata 即拒絕。`load_run_with_metadata` 回 record，`load_run` 保留 record／snapshot tuple。
- `native_persistence.read_run_metadata(path)` 用 datafile 的 `read_doc` 只讀歷史 metadata，不載 vars 或 cfg，也不回退到全檔 load。需要完整歷史證據的 caller 可取得 typed `RunMetadata`，不受壞 vars 阻礙。Saved-runs 清單另從 datafile.read_doc 投影顯示欄位，不要求 provenance 或完整 snapshot。缺文件 raise 指名來源的 `KeyError`，非法文件或 metadata raise 指名來源的 `ValueError`。已載 Container 的完整歷史讀取使用 `metadata_from_container(container)`，不重讀檔案。Fluxdep 用 `device_snapshot_from_container(container)` 只投影 device settings，不驗 cfg、provenance 或 entry snapshot；缺值回 None，已記錄空 mapping 保留為空。`metadata_from_container` 與 `read_run_metadata` 是明確完整投影，仍使用完整 RunMetadata 驗證。`metadata_content_from_container` 只固定文件，property 在使用欄位時驗證，錯誤指名 `/docs/metadata/<field>`。Container 缺 metadata 時 raise 指名 `/docs/metadata` 的 `ValueError`，caller 在轉譯錯誤時附來源路徑。
- 公開 `restore_run(container, spec=...)` 不重讀 Container。具體 cfg 的 validator 可能讀取引用的資產。它核對 metadata 的 experiment tag 與宣告的 variables、axes、units、dtype、shape，再重建 Result 與 typed cfg。未使用的 completion、timestamps、entry snapshot 與 provenance 不擋還原，實際讀取或完整投影才報錯。`VariableSpec.variable_from_result`／`loaded_from_variable` 負責 Result 與 `datafile.Variable` 的映射。Container axes 按 NumPy 維度順序，spec 與 loaded axes 為 inner-first，數值陣列不 transpose。GUI、Notebook 與 native load 共用 `restore_run`。合法 cfg envelope 的 type、schema major 或 concrete validation 不相容，或 cfg 驗證時資產讀取失敗，record.cfg=None，`RestoredRun.cfg_issue` 與 `CfgUnavailableWarning` 說明同一原因。缺 cfg 或非法 envelope 仍拒絕。Record 保留 metadata；unknown vars/docs/groups 與 raw cfg 由原 Container 保真，不塞進 typed record。
- `artifacts` 的 `save_artifacts(artifacts, *, record, ...)` 編排一次保存。它只取 `record.metadata`，缺失或非法時在寫檔前拒絕。`SaveLayout` 原樣使用 caller 的 stem，native 為 `runs/<stem>/data.h5`，Run 圖片與窗格 JSON 共用該目錄。Result 的 point／全域圖片副本為 `<stem>_<圖名>.png`。Writer 在首次 Save 建立 Database 目錄，entry create／open 不建立它。Labber 日期樹內初始名為 `<stem>.hdf5`，只有碰撞時才取 numeric suffix。Comment 在 cfg 旁保存歷史 snapshot.point 與 snapshot.roles。同 stem 重存覆寫 native、PNG 與窗格 JSON，不覆寫 Labber。
- `AxesSpec.save_stem` 與 `GroupedAxesSpec.save_stem` 接收 `SaveContext`，預設用 dotted frontend name、hyphen-joined roles 與完整 run_id 組名。GUI adapter 可在自己的 spec 覆寫；Notebook 沿 core spec 使用同一 hook。框架傳完整 name／run_id、point、roles、可用 cfg values 與 saved_at，不在 hook 的結果後方補字。

  固定 DataItem 共用同一 PreparedRunData，FigureItem 交原生 Figure，AnalysisItem 交 AnalysisDocument。框架每項編碼一次，對等路徑共用 bytes。DataItem.from_run 將 typed record 的準備錯誤保留為該項目的失敗，不假造 cfg；GUI producer hook 的準備錯誤也交給同一保存流程。輸出與編碼失敗各自隔離，每次呼叫回傳最新 SaveReport 並追加 saved 事件。Ledger 失敗直接傳播，已寫檔案保留，不重跑整筆保存或 rollback。原子替換只對 Windows 短暫 sharing／lock violation 重試約 0.5 秒。共用核心不依賴 GUI 或 Qt，由 artifacts-core-no-ui import contract 約束。Notebook 以 `Experiment[Result, Cfg]` 保留 cfg／Result 配對，並將 `AXES_SPEC` 交給外部存讀函式。
- `acquisition.py` 集中 adapter 的 `AcquisitionEvidence`、UTC run identity 與兩種 capture。
  `capture_software_provenance` 只讀 package／Git／host 與已有的 SoC cached config，不查儀器。
  `capture_device_snapshot(devices)` 由 Run owner 在下述 checkpoint 呼叫，讀取全部 connected drivers 的設定並轉成隔離 JSON。
  量測時間和 completion 由前端 adapter 在 acquire 邊界記錄，不由 core 或 datafile writer 擷取。Evidence 複製版本 mapping，獨立於可修改的 RunRecord cfg／Result。
- GUI experiment 與 Notebook 的 Run 建立路徑各捕捉一次 device snapshot。GUI 在 hardware lease 後、adapter.run 前讀取。Notebook 同步執行，資源由 caller 擁有，不新增 lease；它在建立 RunContext 後、core.run 前讀取。兩路對全部已連線 device 各讀一次 get_info，只讀不寫。任一讀取失敗拒絕 Run，不進 adapter/core，不以 cached info 補值；無 device 記 `{}`。Snapshot 隨當次 Run 保存，後續 sweep 或 Save 不重讀、不覆寫。
- Workflow 的 `await run_core(scope, core.run, cfg)` 由 `experiment.run_core` 轉接 core 簽名，透過 Scope.call 借用 soc、soccfg、devices 與 operation plots。Helper 複製 cfg，在 core 呼叫前捕捉裝置讀值，寫入 RunRecord.metadata["device_snapshot"]。Completed.facts 與 journal／commit 信封共用 OperationFacts，不含快照。Lab saver 明傳 completion、identity、spec.tag 與歷史 snapshot 給 record_with_metadata，合併 metadata 並保留裝置快照與作者欄位。Native 保存只傳 record，使用通用 Container。作者介面見 [workflows](workflows/README.md)。
- `context.py` 的 `RunContext` 提供單次 run 的 soc、soccfg、具名 devices、plots 與 scope。名稱到 driver 的對應在建立時固定，driver 仍由 caller 管理。RunContext 不提供儀器 setters；core 以 `context.devices[cfg.dev[role]]` 取得 driver，再使用實驗層 helper。每次 run 建立新 context、plots 與 Scope。GUI／Notebook 使用 run 根，workflow 使用 operation child；硬體 handle 可重用，不把上一輪停止或錯誤狀態帶入下一輪。核心不管理前端 last_result 或呈現資源生命週期。Workflow 的每次 Scope.call 由框架提供獨立 operation Plots，run_core 用其資源組 RunContext。Plots 與 workflow 趨勢圖使用相同 presentation host。Core 只呼叫一次，不自動重試。返回或失敗都先 finish，下一次 operation 釋放上一組呈現資源。Workflow 層 env.plots 跨 commit 保留，生命週期見 [workflows README](workflows/README.md#ask-與顯示)。
- `axes_spec.py` 用 `AxesSpec` 描述軸與資料 channel。zcu_lab 以 `AxesSpec.Axis`、`AxesSpec.Z` 宣告子規格；獨立的 `Axis`、`ZSpec` 名稱仍可使用。這些規格描述 Result 欄位如何對應檔案中的軸與資料 channel。

  `AxesSpec.Axis("frequency", label="Frequency", unit="Hz", scale=1e6)` 與 `AxesSpec.Z("signal", label="Signal", unit="V")` 接受關鍵字。既有位置參數仍可使用。
  `AxesSpec.Axis(values=(0, 1, 2), label="Population", unit="None", dtype=np.int64)` 宣告固定座標，不需要 Result 欄位。
  `field_name` 與 `values` 必須恰好給一個，否則宣告時 raise `ValueError`。
  固定軸與欄位軸使用相同保存格式與比例。z 的 shape 須符合所有軸長度，不符在保存時 raise `ValueError`。
  讀回固定軸不會把座標傳入 Result constructor。
  Grouped 的 `VariableAxisSpec` 全部使用關鍵字，`values` 與 `field_name`、`generated` 互斥。
  `generated_arange(label=..., unit=...)` 也使用關鍵字。
  `VariableZSpec` 可用位置參數指定 field_name，其餘選項使用關鍵字。
  `GroupedLoadData` 提供現有變數及其固定座標，由 Result builder 決定是否保留。`VariableSpec(required=False)` 只在 Result 的整個 z 欄為 `None` 時略寫該變數。讀檔缺席的 optional variable 不傳給 builder；存在但不合宣告仍拒絕。每個 grouped spec 至少有一個 required variable。

  `AxesSpec` 在宣告時核對 Result 的資料欄位，不要求 Result 包含 cfg。軸以 inner-first 排列；保存時套用宣告的單位比例，載入時還原成 Result 欄位。Native cfg snapshot 載入時由宣告的 cfg 型別驗證；Labber 匯出另以 comment envelope 保存 cfg。`save_labber` 使用 caller 指定的路徑，不替 caller 選檔名。對包含多個 Data Variable 的單一 Result，`GroupedAxesSpec`／`VariableSpec` 描述 variable 與欄位的映射，由 typed builder 重建純 Result；Grouped 與 single 都透過 `save_labber(record, path, spec=...)` 匯出，cfg 缺失時拒絕。`labber_layout` 預設 common，要求共同 grid；明確宣告 independent 時，各 variable 保留自己的 1D／2D axes。`labber_variables` 預設匯出所有現有變數，也可明列名稱選集；native required 與否不限制選集。單檔 save 與 artifact 保存共用投影，不自動切換 layout，也不改 native 格式。Grouped native load 由 `load_run_with_metadata` 與 single 共用 restore，不從 Labber reconstruction 讀回。通用檔案格式與讀寫由 [datafile](../datafile/README.md) 負責；保存權責另見 [ADR-0063](../../../docs/adr/0063-persistence-ownership.md)。

`AxesSpec.run_values`／`GroupedAxesSpec.run_values` 宣告只寫入 Native `docs/run_values` 的固定 Result 欄位。
`RunValueSpec` 分別指定 Result 欄名、盤上鍵、單位、scale、記憶體 dtype，及是否允許 unknown。
向量另用 `RunValueAxis` 綁到必有資料變數的具名軸，沿該軸原序存讀，不另存座標。
`run_values_version` 是獨立文件版本，現在只接受整數 1，不影響 cfg 或 Container 版本。
單變數還原將解好的欄位傳給 Result constructor；分組 builder 經 `GroupedLoadData.run_values` 讀取 `scalar`、`nullable_scalar` 或 `vector`。
缺文件與缺欄都按宣告還原為 unknown 或拒讀；存在但壞掉的宣告欄一律拒讀。
Typed 重存只寫宣告欄，保留未知欄需使用原始 Container。
`prepare_run_data` 在準備時編碼固定值或保留 Native 專有的錯誤；`PreparedRunData.to_container` 加入已編碼的文件或拋出該錯誤，Labber 不投影固定值，也不受該錯誤阻擋。

`metadata.validate_run_metadata(document)` 在實際 Save 前驗證完整 schema 與原文件的有限 JSON，不修改作者 key。
GUI 在修改 comment 或準備 ledger 前呼叫它，native 與 artifact saver 也使用同一入口。
Native 資料保存另比對 declaration tag；analysis-only Save 不比對 tag。
Eligibility 與 Load 仍使用 key presence 或逐欄讀取，不提前驗證未使用內容。

`RunMetadata` 與 workflow operation 只記各自邊界的事實，不要求作者使用特定 acquisition 寫法。
Native schema 不解讀舊文件的 `acquisitions` key。Load 不改原檔，record 保留該 key，重存時也保留。
Schedule acquisition 的 retry 與 data-driven early stop 改由日誌提供診斷。

## Cfg 與父層支援

- 實驗 cfg 從 `zcu_tools.cfg_model` import `ConfigBase`，直接繼承它宣告輸入。
  Cfg 自行宣告用到的 `reps`、`rounds`、`relax_delay` 與驗證，不繼承 program 設定。
  Core 將取數參數交給 program builder 與 acquire。Lab 不把首發等待放入 cfg，也不從 cfg 推導首發等待。Program 仍接受 `initial_delay`，預設 1.0 µs。見 [ADR-0069〈首發等待屬於 Program〉](../../../docs/adr/0069-experiment-core-and-frontends.md#首發等待屬於-program)。
- `ConfigBase` 不宣告 `dev`。
  需要 device 的實驗 cfg 自行宣告角色到 device 名稱的 mapping；只有確實可選的實驗才宣告 optional dev。Dev 不保存 DeviceInfo、設定 patch 或 snapshot。
  使用 flux 的實驗 cfg 必填 `flux_unit`，值為 A、V 或 native，core 不提供隱含 default。
  Run 不預查 cfg.dev 名稱是否存在。Core 實際取 `context.devices[cfg.dev[role]]` 時，缺名即報錯並指名 device，不設定未使用的 device。Cfg 格式與必填 unit 的驗證仍保留。
  `ConfigBase` 提供欄位驗證、`with_updates` 和 `to_dict`；native restore 集中處理歷史 cfg 不相容的 warning 與 cfg=None。
- `cfg_assembler.py` 提供 `ExperimentScalar` 與 `ExperimentCfgValue`，描述 Run 接縫的 mapping 值型別。GUI Form 完成 module materialization 與 sweep 轉換並驗證 adapter 輸入。Adapter.run 將輸入轉成實際實驗 cfg 並回傳 RunRecord，host 保留該 record。Notebook caller 直接提供 typed cfg。
- `config.py` 提供繪圖尺寸 `figsize`；cfg model 與組裝由各自 owner 負責。
- `utils/` 提供 cfg 到 datafile comment codec 的 mapping 與規則 sweep 建構。Comment envelope 的 JSON 編解碼與 Labber reader 的 labels／units／shape／numeric container 驗證由 datafile 擁有；experiment 保留 typed cfg validation、memory units 與 generated coordinate 語意。儀器角色與單位政策由使用者套件的 helpers 擁有。Sweep helper 使用 program/v2 的 `SweepCfg`。`experiment.utils.make_sweep` 是 core 與 Notebook 共用的 sweep 建構入口。它與 [v2/utils](v2/README.md#v2-工具與實驗輔助) 的硬體量化與 SNR 工具分開。

## Device 操作邊界

DeviceInfo 描述設定與讀回結果。Device driver 提供儀器本身的操作，flux 或 RF 角色由使用者套件定義。使用者套件選 driver、明示單位與操作用途；具體 helpers 位於 `zcu_lab/v2/support/device.py`，見 [lab v2 說明](../../../zcu_lab/v2/README.md#實驗角色與-device-操作)。

Workflow 的同步 `get_device_cfg(name)` 與完整 cfg `setup_device(name, cfg)` 由宿主提供。使用者工具組合讀取、單位檢查與欄位修改。Framework 轉交完整 cfg；部分欄位的合併與 value／unit 處理由使用者工具負責。Measure MCP 的 partial `device_setup` 是另一個有界工具，見 ADR-0068。

## 子模組入口

Package root 保留公開 exports，只有存取對應名稱時才載入其 owner module；直接使用 persistence exports 仍會載入其所需依賴。

GUI 的 Library、Inspect 與 module writeback 共用 `gui.form` 與 `gui.form_adapter`，直接提交持久 Spec，不經 experiment 的第二套編輯樹。ModuleWriteback 的 proposal 是 ModuleSpec；experiment 仍只接收執行用 typed cfg。跨宿主契約見 ADR-0065、ADR-0008。

- [v2](v2/README.md)：program/v2 的通用 runtime、量化與 SNR 工具。[runtime](v2/runtime/README.md) 說明 Schedule、buffer、run_acquire 與 executor 的執行機制。具體實驗與前端附件由使用者套件提供，組合根注入 catalog，不由框架反向載入。
- [GE 模型診斷](#ge-模型診斷)：`singleshot_ge_analysis` 的入口與 `fitting_ge_and_plot` 的診斷圖。

### GE 模型診斷

[`singleshot_ge_analysis`](utils/single_shot/ge/__init__.py) 將各種旋轉方式的擬合委派給 [`fitting_ge_and_plot`](utils/single_shot/ge/base.py)。共用 helper 回傳擬合品質；只有傳入 `Plots` 才畫圖。
Singleshot GE 與 mux GE 的 Analyze 傳入 `Plots` 並啟用 `GEFitOptions.raw_iq_diagnostic`，為每次成功的擬合畫一格原始 IQ 與三格投影 histogram。分類與 Post 版面仍由實驗 core 處理。

品質欄位的定義見 [fitting helpers 的 `FitQuality`](../analysis/fitting/README.md#fitting-helpers)。
`GEFitOptions.length_ratio_max_relative_error` 只用於模型診斷，決定自由擬合的 joint readout length／T1 能否以 `length_ratio` 回報。
圖上的估值與標準誤不套這個門檻。它也不是 writeback 初選門檻。初選與理由見 [Readout 分析與 writeback](../../../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)。
