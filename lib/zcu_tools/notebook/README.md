# `zcu_tools.notebook`

**讀者：** lab-author。Notebook 實驗入口、互動分析與支援模組導覽。

`zcu_tools.notebook` 提供 Notebook 逐步探索時使用的互動入口、顯示與 widgets，也保留工作流程專用的分析支援。Notebook 工作流程可組合計算與人工確認，不等於 GUI 的量測 session 或狀態管理。實際操作與結果解讀見 [Notebook 內容入口](../../../notebook_md/README.md)；這裡說明支援程式的位置。

## 共用實驗入口

`NotebookAdapter` 先綁定 soc、soccfg、DeviceManager 與 host 引用，再包裝 caller 建立的 experiment instance：

```python
nb_adapter = NotebookAdapter(
    soc=soc, soccfg=soccfg, device_manager=device_manager
)
exp = nb_adapter(T1Exp())
_ = exp.run(cfg)
_ = exp.analyze(T1Exp.Options(skip=3))
saved = exp.save(destination, unique=True)
```

核心的 `AXES_SPEC=None` 時，存讀入口 raise `NotImplementedError`。Analyze 與 post-analyze 的基底簽名只宣告參數，未實作時同樣拒絕。

Caller 從實驗類別建立 options，例如 `T1Exp.Options(...)` 或 `GE_Exp.PostOptions(...)`。Options 由核心實驗類別提供。

每次包裝產生獨立的 `NotebookExperiment[CoreT]` 與 records。建構只綁定呼叫端提供的環境；裝置操作在 Run 或明確命令時執行。Run 需要 soc、soccfg 與 manager，無裝置時明確提供空 DeviceManager。每次 run 從綁定的 manager 取得一次 driver mapping，該次執行固定使用；同一 manager 的 registry 更新在下一次 run 生效。重新賦值 Notebook 變數不會重綁入口，換用另一組環境時由 caller 重建。

在 main thread 執行 `core.run` 期間，Notebook 暫時接管 SIGINT。第一次中斷以帶 reason 的 StopSignal 請求停止，並啟動計時器。作者迴圈看到 stop 後可回傳已取得的資料。第二次中斷或計時器到期會拋出 KeyboardInterrupt。`NotebookAdapter(interrupt_timeout=10.0)` 的具名參數設定等待秒數，必須是正的有限值，否則建構時拋 ValueError。直接建立 NotebookExperiment 時也可提供同一參數。離開 core.run 時先取消並排空計時器，再還原先前的 SIGINT handler。非 main thread 執行不接管 signal。

Core 正常回傳就發布 RunRecord。StopSignal 只表達停止請求，不攜帶錯誤或資料完整度。Completion 只有在 adapter 於本次 run 送過停止請求時才記 stopped，否則記 complete。逃出 core.run 的例外原樣傳出，不發布當次 record，並保留上一筆 record 與 acquisition evidence。

`NotebookAdapter()(core)` 可離線 load／analyze。同步 analyze 的 options 仍必傳，只有 source 可以省略。`analyze(options, *, source=None)` 與 `save(destination, *, source=None, ...)` 預設最近成功 run／load 的 last_run，沒有 record 就拒絕。處理歷史資料時顯式傳 source；分析歷史來源不改 last_run，也不改下一次 save 的預設來源。Save 只處理本機路徑，unique=True 才選新檔名並回傳實際 Path；`Experiment[Result, Cfg]` 宣告核心契約。包裝層將 `core.AXES_SPEC` 交給外部 `save_labber`；cfg 要求與禁止覆寫由 persistence 函式守住。

`load(Path(...))` 透過 `load_run_with_metadata(path, spec=core.AXES_SPEC)` 讀取與 GUI 相同的 `data.h5`，回傳 `RunRecord`。Single 與 grouped 資料共用 restore；歷史 cfg 不相容時保留有效資料、回傳 cfg=None 並發出 `CfgUnavailableWarning`。成功載入會清除目前分析與 acquisition evidence，失敗保留舊成果。只有 Labber 的舊資料必須先用既有 `migrations/` 工具離線轉成 native，不提供執行期 fallback。本機單檔 `save` 仍是明示的 Labber 匯出，不與 `load` 構成格式對稱。

`entry.documents(point=label)` 開啟指定 point 下的 parameters、library 和 aliases。省略 `point` 開啟 global 文件。直接賦值更新手上的文件內容，呼叫各文件的 `save()` 才寫檔。用 `with document.edit() as draft` 批次編輯時，區塊正常結束才提交該份文件。

```python
point = entry.documents(point=point_label)
point.parameters.Q1.t1 = t1_us
point.parameters.save()

with point.library.edit() as library:
    library.modules["R1.readout.readout_rf"] = readout_spec

point.aliases["readout"] = "R1"
point.aliases.save()
```

`point.aliases.save()` 與 `point.aliases.edit()` 提交時都驗證整表語法。非法名稱或指向後列的引用會拋出 `AliasSyntaxError`，不改檔案 bytes。讀到無效表時，開啟文件組仍可讀參數與 library；使用 aliases 或保存 Run 時才拋出原錯。Notebook 和 GUI 共用 [alias 語法](../resources/entry/README.md#global-與-point-alias-表)。

`save_run(point, source=record, ...)` 用這組文件選定保存與接受的目的地。Source 必須是此 adapter 最近成功 Run 返回的同一 record。Native snapshot 捕捉目的地已提交的 parameters 和 library Specs，並在 `parameter_snapshot.aliases` 記實際使用的 alias 表。未傳 `aliases` 時用目的地的表，缺檔視為空表。

若用 `save_run(point, source=record, aliases={"qubit": "Q1"})`，`qubit` 原位換成 `Q1`，新名稱按 mapping 順序附加。覆寫不修改 alias 檔。快照保留 `$alias.field` 連結與清單順序。假如目的地有 `resonator: $qubit.resonator`，而 `Q1.resonator` 是 `R1`，解析結果就是 `qubit: Q1`、`resonator: R1`。Native 的 `snapshot.roles`、ledger 的 `acquired.roles`、Labber comment 和 `SaveContext.roles` 都用同一份結果。未綁定的列和連向空列的純量連結不列入 roles。Alias 檔格式、語法、覆寫或解析出錯時，不建立輸出，也不追加 ledger。

量測身分、時間、儀器快照與 provenance 沿用 Run 的 acquisition evidence。入口保存 `data.h5`、Labber 衍生輸出、具名 PNG／副本及窗格 JSON。`SavedRun.save()` 重用首次捕捉的文件與 roles，固定輸出覆寫，Labber 每次取新檔。

Run 命名沿 core.AXES_SPEC 的 `save_stem(SaveContext) -> str`。Caller 可在自己的 spec 指定 callback，框架不補任何名稱。Context 包含 tag、run_id、point、已解析的 roles、cfg values 與帶 timezone 的 saved_at。預設 stem 與 GUI 一樣，依序放 dotted tag、以 `-` 連接的已解析名稱及完整 run_id，例如 `twotone.time_domain.t1_Q1-R1_20261027T120000Z-a1b2c3`。沒有已解析的名稱時省略名稱段。
Global view 的 snapshot.point 為 None，圖副本寫 entry 層 `figures/`。Point view 的圖副本寫 `points/<point>/figures/`。保存契約見 ADR-0063。
Native 寫 `runs/<stem>/data.h5`，Labber 寫日期樹內的 `<stem>.hdf5`。只有 Labber 碰撞才加 numeric suffix；native 同名仍覆寫。
每次保存都呼叫 callback，自訂名若依保存時間改變，也會改變 native 目的地。Labber comment 同時保存歷史 snapshot.point 與 snapshot.roles。

`SavedRun.report` 與 `paths` 只表示最新一次保存結果。輸出或編碼失敗時，`PartialSaveError` 保留同一 SavedRun 及 report，caller 修正內容後可明確再存。Ledger 失敗直接傳播，不轉成 PartialSaveError，也不自動 retry。Figures／analysis 為 None 時保留上一組，空 mapping／tuple 清除該組。Run 身分、量測時間與 captured context 不因重存改變。

`SavedRun.accept(parameter=..., module=..., waveform=..., records=...)` 透過 `BoundDocumentWritebackTarget` 將結果寫回保存時綁定的 parameters 和 library。 傳入 `source=fit.source` 可先核對校準結果和保存 handle 是否屬於同一次 Run，來源不符在寫入前拋出。若要寫回的文件正在編輯，先完成該編輯才可接受校準。Global view 寫 entry 層 `parameters.yaml` 與 `library.yaml`，不改既有 point。Point view 只寫該 point 的文件。Target 建構時拒絕不同 source、entry 或 Result／Database root 的 storage。Parameter 接受具體點分路徑（如 `Q1.t1`）的工作單位 JSON／complex 值，可用 `(value, metadata)` 以 mapping 整份替換該路徑的 opaque metadata，例如 `{"stderr": 0.8}`。只給 value 時保留既有 metadata；舊 `(value, float)` 形狀報錯。Module 與 waveform 接受具體 library key 到具名持久 Spec 的 mapping，不接受 raw dict。各類至少一個非空。Records 是具體元件名到 JSON 欄位 dict 的 mapping。流程補上 run_id、point、at、accepted source 與 component。Component 取自 records mapping 中該筆資料綁定的具體元件名，不由 Notebook 推測或計算。Caller 提供的 dev 或其他儀器欄位原樣保留，缺 dev 也成功，資料一致性由 caller 保證。Accepted 事件保留 run_id 與寫入值供稽核。Module 與 waveform 只保存 Spec，不保存 leaf 來源。

Record 的校準欄位由 caller 在量測前捕捉。接受時明傳當時的副本，不重新讀目前 point。
以下例子的 `parameters` 是作者建立本次 cfg 時使用的固定 DocumentSetCapture，`point` 來自 `entry.documents(point=point_label)`。
`qubit` 使用具體元件名，不傳角色名稱。

```python
from copy import deepcopy

from zcu_lab.v2.support.flux import record_flux_frame
from zcu_lab.v2.support.measure.record_frame import captured_qubit_flux

qubit = "Q1"
captured_flux = captured_qubit_flux(parameters, qubit)
source = exp.run(cfg)
saved = exp.save_run(point, source=source)
# Analyze source and obtain t1_us. Later point edits do not change captured_flux.
acquisition = exp.acquisition_for(source)
if acquisition.device_snapshot is not None:
    devices = deepcopy(dict(acquisition.device_snapshot))
    frame = record_flux_frame(captured_flux, devices)
    saved.accept(records={qubit: {
        "t1_us": t1_us, "flux_frame": frame, "devices": devices,
        "experiment": T1Exp.AXES_SPEC.tag,
    }})
```

上例保存完整 `devices` 快照與頂層 `experiment`，不組巢狀 `run`。
`SavedRun.accept` 的信封 `run_id` 來自同一份 acquisition，record 不另存一份。舊 record 不轉換。
這兩個 helper 是 lab 的選用慣例，框架不 import lab，也不解讀 `flux_frame`。
`record_flux_frame` 複製 `{offset, period}`。Offset 以 Φ0 表示，各 signed period 使用該儀器原生單位／Φ0。
有 period 但同次 snapshot 缺值的儀器不貢獻，period 保留；明寫無效或 bool 值以 `ValueError` 指名 device。
`{offset: null, period: {}}` 表示未校準。缺整份 snapshot 時，上例保留 raw Save 而不組 record；不讀 global、live 值或目前 point。
作者有自己的 flux 定義時，直接傳入自己捕捉的 JSON 欄位。Mux 逐 participant 捕捉各自 qubit 的 frame。
`SavedRun.accept` 不從 live point、alias、cfg 或 devices 推測校準。

流程先追加一筆 typed accepted 事件，再依目的地文件分組提交。Parameter 為綁定參數文件一組，module 與 waveform 共用 library 一組，records 逐筆提交。提交順序為 parameters、library、records，組內保留各 mapping 的迭代順序。Parameters 與 library 各使用一次 edit，任一項無效整組不寫，並停止後組。`WritebackApplyError` 保留 accepted `event_id`、已成功組的項目數 `applied`、逐項實際值的 `result.committed` 與原始 `__cause__`。已成功組及事件保留，不提供跨文件回復、retry 或恢復流程。單項 parameter／library setter 仍可獨立使用，accept 的整組提交不逐項呼叫它們。Ledger append 失敗在寫入值之前，錯誤原樣傳播。成功回傳 event ID。後續 adapter run 或保存其他 point 時，這個 handle 仍綁定原來的 point 與 run_id。GUI 使用同一 executor，proposal 與 applied 狀態仍由 GUI 管理。

Notebook 組 cfg 和接受校準都用具體路徑，例如 `point.parameters.Q1.freq` 或 `saved.accept(parameter={"Q1.freq": freq})`。不用 `$alias` 或 role 前綴。`save_run` 解析 alias 表是為了保存紀錄，不用它選量測或寫回的元件。

## 圖的預設外觀

`NotebookPlotHost()` 建構時以 `matplotlib.style.use` 套用
[共用樣式](../plotting/README.md#預設外觀)，後續新圖使用相同字級、格線與 tight layout。
建構不切換 backend，也不登記 pyplot figure。
作者可用 `ax.set_xlabel("Frequency (MHz)", fontsize=16)` 覆寫單一標籤。
整組圖的 `plt.style.context(...)` 應放在 host 建構之後，避免入口再次套用預設樣式。

## 工作家族

- [`adapter.py`](adapter.py)：共用環境綁定、每實驗 records 與操作收尾。每次 run 新建 RunContext、Plots 與 run 根 Scope，同步分析另建 Plots。入口借用 drivers，不管理其連線生命週期。
- [fluxdep](analysis/fluxdep/README.md)：通量依賴光譜的資料處理、擬合、圖表與互動選點。`fitting.py` 保留 `fit_spectrum` 與組合搜尋、診斷圖的 `search_in_database` 入口；數值搜尋由 analysis 擁有。
- [t1_curve](analysis/t1_curve/README.md) 與 [t2_curve](analysis/t2_curve/README.md)：各自保留 Notebook 的曲線分析、擬合與分階段工作流程。模型選擇與保存條件見各自的 README。
- [fit_tools](analysis/fit_tools/README.md)：提供 Notebook 分析專用的校正、資料接合、loss、weights 與溫度模型。多 device 儀器值第二軸重用 `analysis.flux` 的純數學，作者明示其他 device 的當下值。
- [design](analysis/design/README.md)：評估模型參數、設計需求與候選組合，並分析 HFSS sweep 資料。
- [mist](analysis/mist/tool.py)：提供能量摺疊、不連續處理與碰撞遮罩的計算工具。
- [circuit_design](circuit_design/README.md)：提供 Qiskit Metal 電路幾何元件；相關 Notebook 展示電路建構及設計檔輸出。
一般 T1 使用 `nb_adapter(T1Exp())` 與核心的 typed config／options，不另提供扁平參數 wrapper。T1Result 只有資料；RunRecord 是保存與分析的 explicit 來源。Canonical load 可保留 cfg=None 的有效資料，T1 可離線分析，預設 saver 則拒絕缺 cfg 的來源。
- GE 的 Run、FIT、Post、Save 與 Load 使用 `nb_adapter(GE_Exp())`。`exp.post_analyze(primary, options)` 明確接收 `exp.analyze(...)` 回傳的 primary record 與 `GE_Exp.PostOptions(...)`。Post record 保留這份 primary、同一個 Run、實際 options 與具名圖。Post 成功才更新 `exp.post_analysis` 與 `exp.post_analysis_presentation`。成功 Run、Load 或主要擬合會清除目前 Post 引用。呼叫端已持有的圖仍可保存。核心如未實作 Post，呼叫會拋出 `NotImplementedError`。
- Caller-owned `flux_dep.FluxDepAnalyzer.start(source, inputs, options)` 明確接收 opaque RunRecord 與獨立 FluxPickInputs，不從具體實驗結果抽取 spectra。Done 保存捕捉的 source、實際終態 FluxPickState、數值與純具名 `pick` Figure。工具另持有 Plots presentation handle。Cancel 或失敗保留舊成果；Adapter 的 run／load 不清除此工具的分析。Notebook 拖曳預覽與 measure click-follow frontend 各自保留 gesture／lifecycle。
- [`utils.py`](utils.py)：提供圖檔保存與設備資訊等 Notebook 輔助函式。Sweep 建構使用 `experiment.utils.make_sweep`，與核心實驗共用框架入口。`dump_device_info` 與 `reconnect_devices` 接收 caller 的 DeviceManager，不查全域 registry。
- [`plotting.py`](plotting.py)：`NotebookPlotHost` 實作共用 `PlotHost`，直接以 ipympl widget 呈現原生 Figure，不登記 pyplot manager。Import 模組與建構 host 不載入 ipympl。第一次呈現才載入，ipympl 會把 pyplot backend 切為 widget，框架不還原。既有 pyplot figure 保留編號與物件，未選 backend 也能直接呈現。普通圖與 liveplot 的呈現時機由 `Plots` 控制，host 不偵測 browser 是否可用，不降級 widget 錯誤。每次 refresh 都送完整 frame：cell 執行中前端要求底圖的訊息要等 cell 結束才處理，只送差異像素會疊在空白畫布上，格線與 tick 留下殘影。

## 共用責任與目前邊界

Caller 直接建立實驗的 typed cfg，再傳給 `NotebookExperiment.run(cfg)`。`experiment.cfg_assembler` 只提供 Run mapping 的共用值型別 `ExperimentScalar` 與 `ExperimentCfgValue`。需要 library 成品時，caller 可從固定 `LibrarySnapshot` 查詢；切換參數或 library 來源後，由 caller 重新捕捉所需 snapshot 並重建 cfg。GUI 的 schema／expression lowering 由 GUI 表單處理，Notebook 入口直接使用 caller 提供的 cfg。

Cfg.dev 只保存角色到 device 名稱的對應，使用 flux 的 cfg 必填 flux_unit，值為 A、V 或 native。Caller 必須明示 unit，不提供隱含 default。Run 不預查 cfg.dev 名稱是否存在，cfg 格式與必填 unit 的驗證仍保留。Core 實際以 `context.devices[cfg.dev[role]]` 選 driver 時，缺名即報錯並指名 device。Core 透過實驗自己的 helpers 設 flux／RF／output，不把 DeviceInfo 當設定命令，也不對未使用的 device 套 setup patch。單位換算由 caller 負責，RF helpers 接 Hz／dBm。RunContext 不提供 setters。

Caller 負責明確的 setup 與資源關閉。Run 不重新組裝或刷新 cfg、不重連或自動補裝置。建立 cfg 時的裝置讀取不能當成 Run snapshot。

Notebook Run 在使用者的程序內同步執行，資源由 caller 擁有。入口只借用 drivers，不新增 lease、lock 或 registry。Driver mapping 只固定名稱到 instance，不是資源 lease。Hardware lease 後的 snapshot 時機只適用 GUI。

Notebook 在建立 RunContext 後、core.run 前，對全部已連線 device 各讀一次 get_info 作為 snapshot。這一步只讀不寫。任一台失敗拒絕 Run，不進 core、不以 cache 補值；無 device 記 `{}`。Snapshot 表示實驗前狀態，後續 sweep 不覆寫。SavedRun 將 RunMetadata 的 JSON dump 放入 record.metadata，保存到 data.h5 的 `docs/metadata.device_snapshot`，Save 不重讀硬體或取下一輪值。

`acquisition_for(source)` 只接受此 NotebookExperiment 最近成功 run 的同一 RunRecord，回傳隔離的 run identity、UTC 開始／結束時間、complete／stopped 與 software provenance。Run 在 core acquire 前捕捉 software evidence，core 正常回傳後結束計時，不包含 plots.finish、analyze 或 save。Presentation 成功後才成組發布 record 與 evidence。Analyze 與所有失敗保留 evidence，下一次成功 run 取代它，成功 load 清除它。Loaded、手組、另一 adapter 或過期 record 不能取得此 acquisition evidence。Completion 依 adapter 本次是否送過停止請求記為 stopped 或 complete，不讀 core 或子 scope 的完成事實。子 scope 取消不會自動將 Notebook record 標為 stopped。

NotebookExperiment 隔離 caller cfg／options 與核心工作輸入，不深拷貝大型 Result 或 Figure。Record-owned cfg／options 可由使用者修改。原生 `save_run` 保存 adapter 在 Run 前保留的 cfg，沿用該 cfg 產生檔名。成功分析才成組提交 record 與 presentation handle。Run 的發布只看 core 正常回傳或拋錯，不判斷資料完整度，也不讀作者工具的 outcome。逃出 core 的 KeyboardInterrupt 也原樣傳播，不發布當次 record。SIGINT handler、首次中斷的停止請求與逾時契約見[共用實驗入口](#共用實驗入口)。Run／load 成功清目前分析引用，失敗保留前次成功組；分析舊 source 不替換 last_run。Notebook 的 run、同步分析與 GE post 共用失敗呈現的收尾，保留 producer 與 cleanup 錯誤，只釋放本次呈現，不關閉使用者持有的舊圖。Record 的 figures 只有具名 Mapping 與原生 Matplotlib 操作；presentation handle 另持有 Plots.release 責任。

明確 Notebook host 同步執行 caller 的操作，caller 負責順序。Host 在發布前完成
widget 初始化，普通更新與最後刷新都同步繪製，不等待 cell 結束才處理前端請求。
已有其他 presentation manager 的 Figure 不能由另一 host 接管。
`Plots.subplots(2, 2, num="fit")` 不發布 widget，`fig.show()` 才首次呈現。
圖顯示後的原生修改一律經 `@plots.on_plot_thread`。本體在 caller thread 同步執行，
回傳 changed artists 後由框架去重 refresh 已呈現的根圖，每次送完整 frame。
Show 前可先更新，只保留 artist 修改，不 refresh、不載入 ipympl。之後 show 或
finish(present=True) 顯示最新內容。
Host 接受框架 manager，換成 ipympl manager 後仍將 show 交回同一 operation。
重複 show 不重複發布。Finish 後 show 一律 raise RuntimeError，release 後也相同。
Release 還原帶框架 manager 的 Agg canvas，並解除它對舊 Plots 的參照。
另一 host 可經自己的 `present(figure)` 呈現保留的圖。完成操作不自動關閉圖，建立新操作也不關閉舊圖；caller 明確
呼叫 `Plots.release()` 才釋放 canvas／toolbar，原 Figure 仍可 `savefig`。直接建立
widget 而不登記 pyplot manager，避免 cell 結束時額外自動呈現。共用 NotebookAdapter 與 FluxDepAnalyzer 使用此 host。Host 不取代
這些入口的狀態與分析契約。

共用原始頻譜型別與座標整理位於 [`analysis/spectrum.py`](../analysis/spectrum.py)。Fluxdep 的共用 transition 型別、轉換及頻譜集合 I/O 位於 [`analysis/fluxdep`](../analysis/fluxdep/README.md) 的 `models.py`、`io.py`。共用 database search 位於 [`analysis/fluxdep/search.py`](../analysis/fluxdep/search.py)；Notebook 保留 `search_in_database` 組合入口與 `fit_spectrum` 微調。診斷圖由 [`plotting/fluxdep`](../plotting/fluxdep/README.md) 建立。

物理能譜等計算由 [`simulate/fluxonium`](../simulate/fluxonium/README.md) 提供，參數資料的 typed owner 見 [`resources`](../resources/README.md)。Notebook 可使用這些能力，也保留工作流程所需的專用計算。`TwoLinePicker` 的 Matplotlib rendering 目前仍在 [`analysis/fluxdep/line_picker.py`](../analysis/fluxdep/line_picker.py)，Notebook 的選點介面在 `analysis/fluxdep/interactive/`；此處只描述現有位置，不指定後續搬移。
