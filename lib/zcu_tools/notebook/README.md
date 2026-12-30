**讀者：** lab-author、framework-dev。從 Notebook 執行實驗、分析固定來源，並選擇如何保存結果。

# `zcu_tools.notebook`

操作範例按題目收在 [Notebook 入口](../../../notebook_md/README.md)。本頁說明框架的 Python 接縫。共用核心和前端的分工見 [ADR-0069〈核心與前端〉](../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)。

## 共用實驗入口

用 [`NotebookAdapter`](adapter.py) 包裝實驗 instance。以下執行量測，需要事先備妥 `soc`、`soccfg`、`device_manager` 以及 `T1Exp` 的 typed `cfg`；[單 qubit Notebook 的組裝示例](../../../notebook_md/single_qubit.md#open-the-working-point)示範工作點、連線和 manager；不要照抄裝置位址。`destination` 是要輸出 Labber 檔的本機路徑。

```python fragment
from zcu_lab.v2.twotone.time_domain.t1.core import T1Exp
from zcu_tools.notebook import NotebookAdapter

nb_adapter = NotebookAdapter(soc=soc, soccfg=soccfg, device_manager=device_manager)
exp = nb_adapter(T1Exp())
source = exp.run(cfg)
fit = exp.analyze(T1Exp.Options(skip=3), source=source)  # 範例：略過開頭三點。
path = exp.save(destination, source=source, unique=True)
```

`run` 回傳 `RunRecord`；分析用實驗的 Options，如 `T1Exp.Options`，不能省略。`analyze` 和單檔 `save` 省略 `source` 時使用最近一次成功 Run／Load；沒有 record 就拒絕。分析歷史資料不替換 `last_run`，也不換掉下次 save 的預設來源。`save` 是 Labber 匯出，`unique=True` 才選用不碰撞的檔名，回傳實際 `Path`。未實作 Analyze／Post 或核心未宣告 `RUN_SPEC` 時，相應入口不支援該操作。

沒有硬體也可用 `NotebookAdapter()(core)` 對 Native 4 的 `data.h5` 執行 `load(Path(...))` 再分析。[Experiment 的讀寫規格](../experiment/README.md#讀寫明確路徑)說明單一與多變數結果如何還原、何時發出 `CfgUnavailableWarning` 而保留 `cfg=None` 的 record。一般 T1 的 Analyze 只需要資料，仍可分析；單檔 Labber `save` 則要有 cfg。`load` 不解讀 Labber，也不接受 [Native 3 舊檔](../../../migrations/README.md#convert-native-major-3-to-major-4)。

主執行緒的 `core.run` 暫時接管 SIGINT。第一次請求合作式停止，作者可回傳已收的資料；第二次或逾時拋 `KeyboardInterrupt`。`NotebookAdapter(interrupt_timeout=10.0)` 設等待秒數，必須正且有限。離開 core 後撤銷 timer 並還原 handler；其他執行緒不接管。

## 共用責任與目前邊界

Notebook 依 [ADR-0069〈顯式 cfg 與裝置環境〉](../../../docs/adr/0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境) 使用 caller 建好的 typed cfg 與環境。要換環境就重新包裝，不靠變數重新賦值；無裝置也要明傳空 `DeviceManager` 才能 Run。同一 manager 的 registry 變更於下次 Run 生效。Run 開始後的 driver mapping 固定，不是 lease。Cfg 需要指定裝置角色或 flux 單位時，依 [Experiment 的 Device 操作邊界](../experiment/README.md#device-操作邊界)填具名 driver、選 A、V 或 native，並由實驗 helper 設定。

[Run 證據的擷取規則](../experiment/README.md#擷取-run-證據)說明快照從哪些裝置讀、何時因讀取失敗拒絕進 core，以及為何 Save 不再讀硬體。`acquisition_for(source)` 只接受同一包裝入口最新成功 Run 回傳的**同一物件**，讀到的是 Run 身分、時間、completion、provenance 與起始快照，不是後續裝置狀態；不是由 load 或手組 record 還原。計時不含 `plots.finish`、Analyze 或 Save。

Core 正常回傳且呈現成功，才一起發布新 RunRecord 與 evidence。`stopped` 表示本次 adapter 發過停止請求，不表示資料完整；子 scope 的停止不自動改標記。例外（含 `KeyboardInterrupt`）原樣傳出。Run 或呈現失敗時保留前次成功狀態；成功 Run／Load 清除目前分析，Load 也清除 acquisition evidence。分析與 Post 同樣在呈現完成後發布，不因新操作關閉呼叫端仍持有的舊圖。Record 裡的 figures 是具名原生 Figure；釋放顯示由 presentation handle 負責。

### 顯示與重用圖形

[`NotebookPlotHost`](plotting.py) 在 caller 執行緒同步呈現。建構套用 [plotting 預設外觀](../plotting/README.md#預設外觀)，所以整組圖要用的 `plt.style.context(...)` 放在建構之後。首次呈現才載入 ipympl，不另登記 pyplot figure。ipympl 的 backend 切換不由框架還原。Widget 無法呈現時不自動降級；刷新送完整 frame，避免 cell 忙時將差異疊到空白畫布。`show`、更新、完成與釋放用 [Plots 契約](../plotting/README.md#操作與呈現)，不是 Notebook 自訂一套呈現時機。[ADR-0092〈繪圖與限制〉](../../../docs/adr/0092-experiment-figure-presentation.md#繪圖與限制) 說明圖形及前端責任。

## Save 與接受校準

1. 用 [`entry.documents(point=label)`](../resources/entry/README.md#notebook-文件組) 選目的地。global／point 的選法與文件如何提交見該連結。[Alias 表](../resources/entry/README.md#global-與-point-alias-表) 說明語法、文件驗證失敗與提交行為。
2. 用 [`exp.save_run(point, source=source)`](adapter.py) 保存正式 Run。`source` 必須是該 adapter 最近成功 Run 的同一筆 record。它用 [ADR-0063 的保存契約](../../../docs/adr/0063-persistence-ownership.md#保存目的與-owner) 捕捉已提交文件與量測 evidence。`aliases={...}` 是本次覆寫，不改 alias 檔；解析後的 roles 用於保存的快照、ledger、Labber comment 和命名，不用來組 cfg 或挑寫回元件。輸出主檔的位置、命名 callback 和圖形見[一組產物的保存](../experiment/README.md#保存一組產物)。
3. 用 [`SavedRun.accept`](saving.py) 明確提交校準。用具體 path、library key 或元件名，不用 `$alias` 或 role。帶 `source=fit.source` 可在寫入前核對 Run。此 handle 固定綁定保存時的文件，即使後來執行另一 Run 或切 point 也不改。Record 的校準內容由 caller 提供；要保存同次 flux frame 和 device snapshot，依 [lab 的 Notebook record policy](../../../zcu_lab/v2/measure-authoring.md#record-policy) 捕捉，不讀取接受時的 live 值。[ADR-0082〈Record 與分析〉](../../../docs/adr/0082-component-flux-frame.md#record-與分析) 說明這個來源限制。

`SavedRun.save()` 重用首次捕捉的文件及 roles，每次覆寫同一組檔。檔名、cfg 和要寫哪些陣列在第一次存時固定；陣列沒有複製，不要在兩次保存之間就地修改。若某項輸出失敗，`PartialSaveError` 帶原 handle 和 report，可修正後再明確保存。Ledger 失敗原樣傳播，不自動 retry。`accept` 的參數可用 `(value, metadata)` 整份替換該 path 的 metadata，光傳值會保留舊 metadata。Module／waveform 要傳具名的持久 Spec，不用 raw dict。

接受前先結束目的文件的 open edit。[ADR-0008〈Writeback proposal 與提交〉](../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)說明事件如何界定提交；[共用 `apply_writeback`](../resources/entry/README.md#apply_writeback)列出分組順序與部分失敗收據。

## 工作家族

| 要做什麼 | 入口 |
| --- | --- |
| 分階段分析 GE IQ | 同一 adapter 包裝 `GE_Exp()`；`post_analyze(primary, GE_Exp.PostOptions(...))` 採用明傳的 primary record 和同一 Run。Post 成功才更新 Post 引用；成功的 Run／Load／主要分析清除目前 Post。 |
| 對來源獨立做 flux 對齊 | [`FluxDepAnalyzer.start`](flux_dep.py) 要明傳 RunRecord 與 `FluxPickInputs`；One-tone 譜在 `FluxDepPickerOptions` 設 `onetone=True`。Done 捕捉終態與具名 `pick` 圖。Cancel 或失敗保留舊結果。呼叫端獨立管理此工具，adapter 的 Run／Load 不會清除它。 |
| 擬合已有資料、做光譜微調或 HFSS 分析 | [Notebook 分析工具](analysis/README.md)按工作選入口。 |
| 做版圖、輸出設計檔 | [電路設計工具](circuit_design/README.md) |
| 建立掃描軸 | [`experiment.utils.make_sweep` 的掃描接縫](../experiment/README.md#cfg-與父層支援)，不用 Notebook 自訂 lowering。 |
| 查裝置或保存圖 | [`notebook.utils`](utils.py)；裝置命令用 caller 傳的 manager，不查全域 registry。 |
