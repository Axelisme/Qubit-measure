**讀者：** framework-dev、lab-author。查實驗介面、固定的 Run 證據、存讀資料與離線驗收。

# `zcu_tools.experiment`

[`Experiment`](base.py) 宣告 `run`、`analyze`、`post_analyze` 和保存規格，不持有上次結果。實驗用 `RUN_SPEC` 讀寫 Native major 4。核心與 GUI、Notebook、Workflow 的分工見 [ADR-0069](../../../docs/adr/0069-experiment-core-and-frontends.md)，保存與歷史資料的分工見 [ADR-0063](../../../docs/adr/0063-persistence-ownership.md)。

- 編排 host 迴圈或選取數入口，從 [v2](v2/README.md) 進入 Runtime。建構硬體 program 才看 [program/v2](../program/v2/README.md)。
- 查保存時的值從哪裡來，先看[擷取 Run 證據](#擷取-run-證據)和[宣告 Result 的映射](#宣告-result-的映射)。寫檔時按需求選[明確路徑](#讀寫明確路徑)或[一組產物](#保存一組產物)。
- 編排多次 operation 或讀已提交的 records，查 [Workflow Engine](workflows/README.md)。
- 離線驗收實驗定義，按階段選 [probe](#offline-experiment-probe)。

## 實驗介面與資料

[`RunContext`](context.py) 提供單次 run 的 `soc`、`soccfg`、`devices`、`plots` 和 `scope`。每次 Run 建新 context 及圖、停止作用域；具名 driver 綁定固定，driver 仍由 caller 擁有。GUI 和 Notebook 給 run 根，Workflow 給 operation child。核心不從登記或前端找目前的裝置與圖。

[`RunRecord`](records.py) 配對 nullable cfg 和純 Result。它複製 cfg 與中性的 `metadata: JsonObject`，預設 metadata 為 `{}`，不複製 Result 陣列、不解讀 metadata keys。[`RunMetadata`](metadata.py) 才定義 Native 文件的欄位。`RunMetadataContent` 只驗請求欄位，需完整證據時再投影。失敗用 `MetadataFieldError` 帶 field、document path 和 cause；`has_native_metadata` 只檢查必填 keys 是否齊全，不保證值合法。`RunSnapshot` 記 entry_name、point、roles，不靠 entry UUID；`ParameterSnapshot` 保存當時的 parameters、Library Specs 與實際 alias 表，不帶持久 storage，不在 Load 或 Save 回頭取 live point。舊 `entry_id`／`names` 不用來推導身分。

### 擷取 Run 證據

[`capture_software_provenance` 和 `capture_device_snapshot`](acquisition.py) 分別取軟體／host 證據及裝置設定。前者只用已有 SoC config，不查儀器。後者由 Run owner 在 core 前讀全部已連線裝置各一次。GUI 在 hardware lease 後、adapter.run 前讀，Notebook 在 caller-owned context 組好後、core.run 前讀，不另取 lease。讀取失敗拒絕 Run，不用 cache 補；無裝置記 `{}`。快照隨 Run，掃描及保存不重讀。[Workflow 的 `run_core`](workflows/README.md#operation-與控制)使用同一 capture；Workflow 的 operation facts 不是裝置快照。`AcquisitionEvidence` 放 adapter 在採集邊界記下的時間與 completion，writer 不在保存時生成量測時間。

### 宣告具名陣列的 Result

Native major 4 由 [`RunSpec`](run_spec.py) 宣告 `tag`、`result_type`、`cfg_type`、`cfg_schema_version` 和輸出選項。`tag` 是 Run 的持久身分；`DataMeta` 不宣告身分。每個欄位只在 Result 宣告保存方式。前端拿到 core 類別時，[`persistence_spec`](base.py) 回傳它的有效宣告。以下範例不開檔：

```python
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from zcu_tools.experiment import BaseResult, DataMeta, Dim


@dataclass
class SweepResult(BaseResult):
    frequencies: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    signal: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Frequency", Dim("Projection", labels=("X", "Y")))),
    ]


result = SweepResult(np.array([4700.0]), np.array([[1.0 + 2.0j, 3.0 + 4.0j]]))
result.validate()
data = result.save()  # Frequency is a DataArray in Hz.
assert data["Signal"].attrs["labels.Projection"] == ("X", "Y")
restored = SweepResult.load(data)  # frequencies is again in MHz.
```

[`DataMeta`](data_meta.py) 的 `name` 是 `DataArray` 的 key。存檔只認這個 `name`。只改 Result 的 Python 屬性名時，舊檔照常讀取，不用留別名；使用者 2026-12-26 裁定屬性名不屬於保存契約。純量和以自己為軸的一維陣列都省略 `dims`。`BaseResult` 按宣告型別把純量存成零維，陣列和序列的預設維度是 `(name,)`。共用別的軸或有多個維度時，按 NumPy 順序列出 `dims`。`unit` 是記憶體單位；預設 `MHz` 存 `Hz`，`us` 存 `s`，其他單位不換算。用 `storage_unit` 明示保留原單位；白名單外的換算不接受。數值 ndarray 保留 dtype。單位換算發生溢位或下溢時拋出 `ValueError`。Python `bool`、`int`、`float`、`complex`、`str` 與其同質一維 list 或 tuple 依註記還原。`None` 省略選填陣列，`NaN` 保留陣列內的缺測位置。缺少必填陣列或存在不相容的陣列都會報錯。

**固定維度。** 在 `dims` 裡用 `Dim("Branch", size=8)` 指定長度，或像上例用 `labels` 指定索引順序，長度由標籤數決定。同名維度共用長度與順序。即使其他欄位只寫 `"Projection"`，每份使用該維度的陣列都會帶上 `attrs["labels.Projection"]`。只指定 `size` 不加標籤。標籤不另存座標陣列，Labber 仍可用數字索引。

Load 一律核對長度。宣告和檔案都有固定標籤時，內容或順序不符就拒讀。沒有固定標籤的 [Native 4 舊檔](../../../docs/storage-format-history/2026-12-30-native-fixed-dimensions.md)仍可讀，但無法證明原來的順序。補標籤前先確認索引意義沒變。

具體的 [`ProductSums`](../program/README.md#具名統計) 子類別可直接作為欄位型別。`DataMeta.dims` 列掃描、批次和分類維度，不含 IQ 特徵。分類由當次讀出決定，維度用字串，不用 `Dim`。基類用 [`encode_product_sums` 和 `decode_product_sums`](stats_data.py) 轉換統計欄位。

`<name>.Moment` 保存 IQ 欄序；只有相同欄序才能共用維度。同欄位若有另一種 IQ 階數，使用 `<name>.Moment.<order>`。`<name>.<class dim>` 保存當次類別順序；其 `.Confusion matrix` 若存在，以真實類別為列，以判讀類別為欄。Load 核對陣列契約，不用 `readouts`、`reduction` 或 `axis_roles` 說明重排資料。

**驗證。** 直接呼叫 [`result.validate()`](result_data.py) 會核對型別、形狀、同名維度長度、固定維度和統計欄位。它不換算單位、不開檔，成功回傳 `None`，違規拋出 `ValueError`。建構 Result 時不檢查。`save()` 在轉換前呼叫一次 `validate()`。`load()` 先核對檔案的維度順序、dtype、單位和欄序，還原後再呼叫一次。

實驗直接繼承存讀方法。只有宣告無法表達的規則才覆寫 `validate(self) -> None`。先呼叫 `super().validate()`，再檢查實驗規則，例如[讀出鏈 Auto 的確認點和補量](../../../zcu_lab/v2/chain/README.md#讀出調參的保存)必須一起出現。

**依據。** 使用者 2026-12-30 裁定。固定索引由實驗宣告，框架按宣告驗證。[通用容器](../datafile/README.md#陣列維度與單位)不推斷實驗步數。

### 宣告 Result 的映射

[`RunSpec`](run_spec.py) 宣告持久 tag、Result 與 cfg 型別、cfg 版號、檔名和 Labber 匯出選項。座標、量測值和固定值都由 [Result 欄位](#宣告具名陣列的-result)宣告。歷史格式只由[離線遷移工具](../../../migrations/README.md)處理，不向實驗查詢舊宣告。

### 讀寫明確路徑

| 要做的事 | 入口與限制 |
| --- | --- |
| Native 保存 | [`save_run(record, path, spec=...)`](native_persistence.py) 用 record 自帶的 cfg、metadata 與明確 spec。Native 固定寫 major 4。寫前驗完整 metadata、有限 JSON 和 tag，保留作者 keys。覆寫須明示 `replace=True`。 |
| Native 讀回 | [`load_run_with_metadata`、`load_run`、`restore_run`](native_persistence.py) 只收 Native major 4，按檔頭判版。前者回 record，`load_run` 另回歷史 snapshot。`restore_run` 接已讀回的 `Container`，不重讀資料檔。 |
| 只讀證據 | [`read_run_metadata`](native_persistence.py) 不載 vars 或 cfg。此入口只接受 major 4。`metadata_from_container` 投影完整 metadata，`metadata_content_from_container` 延遲驗欄，`device_snapshot_from_container` 只投影裝置設定，區分缺值和空 mapping。 |
| 單檔 Labber 匯出 | [`save_labber`](native_persistence.py) 接 caller 指定的本機路徑及非空 cfg，會正規化 Labber 副檔名。不讀 Labber 當 Native。安置舊檔見 [離線遷移](../../../migrations/README.md)。 |

還原按 spec 驗 tag、軸、單位、dtype、shape 和變數，重建純 Result。缺 cfg 文件或 envelope 壞掉會拒讀；envelope 合法但 type、major 或 concrete validation 不相容時保留資料和 metadata，`cfg=None`，用 `CfgUnavailableWarning` 與 `RestoredRun.cfg_issue` 報原因。Cfg validator 若讀資產失敗也走此診斷，不補設定。未用的 metadata 欄位不擋還原。要保留未知 vars、docs、groups 或 raw cfg 必須保留原 Container。

[`prepare_run_data`](native_persistence.py) 不做 I/O，先驗所有要保存的具名陣列，匯出時才投影 Labber 選集。選集不能略過 Native 檢查。Labber 預設 common grid，需異質 grid 明示 `labber_layout="independent"`，與選集無關。Native、Labber writer 邊界見 [datafile](../datafile/README.md)。

`RunSpec` 可指定 `labber_variables` 匯出部分變數，或指定 `labber_builder(result)` 產生衍生通道。不指定就匯出所有存在的變數。對具名陣列，`labber_variables` 只篩選名稱，匯出順序依 `Result.save()` 的鍵序。預設略過純量與以自己為唯一維度的座標。訊號按 `dims` 附上同名一維座標，未保存座標的維度用從零開始的索引。文字座標、多維座標或重複的軸名不符合 Labber 網格時，用 builder 明示要看的曲線。同時指定，或選了 Result 沒宣告的名稱，會在建立宣告時報錯。Builder 接收記憶體單位的 Result，回傳非空的名稱到 [Variable](../datafile/README.md#container) 映射，軸與值已換成匯出單位。保存期間不可修改 Result。單檔與整組保存只在匯出時呼叫 builder，名稱、軸、形狀或 grid 不符只影響 Labber。見 [ADR-0063](../../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

### 保存一組產物

[`save_artifacts`](artifacts/artifact.py) 依序重寫一組 `Artifact`，逐檔回報成敗。`Artifact(name, files)` 是一起保存的一組檔；`ArtifactFile(path, write)` 是其中一個檔。`write` 收到暫存路徑，寫完才換掉正式檔，所以寫失敗時舊檔還在，其他檔也照寫。路徑經過 symlink 時，該檔算失敗。這一層只認得名字、路徑和寫檔函式。Windows 檔案暫鎖的重試見 [Atomic replacement](../utils/README.md#atomic-replacement)。

**規則。** 能存哪些種類的檔由框架固定，實驗作者只交內容，不碰路徑和寫檔。[`files.py`](artifacts/files.py) 的函式各寫一種檔：`data_files` 寫 `data.h5` 和 Labber，`png_file` 寫圖，`json_file` 寫 [`AnalysisDocument`](artifacts/analysis_document.py)。GUI 在 [`pane_commit`](../gui/app/measure/services/pane_commit.py)、Notebook 在 [`saving.py`](../notebook/saving.py) 決定一個階段用哪幾種。要新增種類，在 `files.py` 加一個函式，並一起補上顯示。

**依據。** 使用者 2026-12-30 裁定，讓保存、讀回和顯示的寫法只有一份，存檔層本身不必認得種類。脈絡見[量測成果的討論](../../../docs/discussions/2026-10-14-artifact-persistence.md#後記2026-12-30)。

[`record_save`](artifacts/saving.py) 由 caller 在寫完檔後呼叫，追加一筆 `saved` 事件；追加失敗時例外往外傳，已寫的檔留著。`artifacts-core-no-ui` contract 禁止共用保存邏輯依賴 GUI 或 Qt。

[Entry〈SaveLayout〉](../resources/entry/README.md#savelayout)列各檔的路徑；[`SaveContext` 與預設 stem](../resources/entry/README.md#default_save_stem)列 hook 可用的固定資料。保存宣告提供 `save_stem`，GUI 可用自己的 adapter callback，Notebook 可用 core spec。位置何時決定、為何覆寫，見 [ADR-0063〈Run 輸出位置與 writer 權責〉](../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。

## Cfg 與父層支援

實驗 cfg 繼承 [`cfg_model.ConfigBase`](../cfg_model/base.py)，`with_updates` 和 `to_dict` 沿用該 model。Cfg 自行宣告所需的 `reps`、`rounds`、`relax_delay` 和驗證，不繼承 program 設定。首發等待由 [ADR-0083〈首發等待屬於 Program〉](../../../docs/adr/0083-program-macros-and-timelines.md#首發等待屬於-program) 說明。[`ExperimentScalar` 與 `ExperimentCfgValue`](cfg_assembler.py) 是 Run mapping 值型別。GUI 表單投影由 [Form adapter](../gui/form_adapter/README.md) 負責，Notebook 直接傳 typed cfg。Core 不接 form tree 或持久 ModuleSpec。

[`utils.make_sweep`](utils/sweep.py) 提供規則 sweep 的端點與步長接縫；硬體量化用 [v2 工具](v2/README.md#v2-工具與實驗輔助)。[`prepare_run_data`](native_persistence.py) 準備 typed cfg 的值，Labber 的 comment envelope 則由 [datafile](../datafile/README.md) 編解碼。畫圖尺寸見 [`config.py`](config.py)。Package root 的公開名稱按需載入各 owner。

## Device 操作邊界

`ConfigBase` 不提供 `dev`。需要裝置的 cfg 自行宣告 role 到具名 driver 的 mapping，只有實驗確實可不使用裝置時才選填。不把 Info、patch 或硬體快照塞進 cfg。Core 取 `context.devices[cfg.dev[role]]`；缺名在使用時報錯。若作者做批次 setup helper，先從 Run 的固定綁定查齊該批名稱，才開始設定。用 flux 的 cfg 明填 A、V 或 native，core 不暗補預設。Flux／RF helper 和單位約束見 [Lab〈實驗角色與 Device 操作〉](../../../zcu_lab/v2/support/README.md#實驗角色與-device-操作)。

Workflow 的讀回與完整 cfg 提交見 [Workflow〈Operation 與控制〉](workflows/README.md#operation-與控制)。要改部分欄位，由作者工具組成完整設定，再交框架；partial `device_setup` 則是 [ADR-0068](../../../docs/adr/0068-remote-transport.md) 的有界 MCP 入口。量測前 capture 見[擷取 Run 證據](#擷取-run-證據)。

## Shared async script host

Recipe 與 Workflow 各有自己的上層環境，共用 [`ScriptHost`](script_host.py) 的 native async 協作。共用規則及終局時機見 [ADR-0095](../../../docs/adr/0095-workflow-recipe-cooperation.md)。建構 Host 不開 thread 或 loop；caller 在 worker 上 `run(coroutine)` 一次，framework 不 cancel 作者 Task。`call(fn, scope=..., name=...)` 建 operation child，再由 executor 跑 `fn(CallContext)`，回 `CallResult`；只取消 child 時仍交付返回值。根 Stop 先讓 in-flight call 收尾並發布成功 completion，再 raise `ScriptCancelled`；真正的 fn 或 hook 錯誤優先。`ask` 的 answer 以 request ID 配對，不合的答案不消耗 pending question。`control` 只允許短的同步 memory callback，不可阻塞、做 I/O 或重入作者；`cancel` 的 ack 不是 drain。完整的回呼時序、lock 和關閉契約見 [`ScriptHost` 的 docstring](script_host.py)。

[`Scope`](scope.py) 是具名的顯式父子邊界。用 `child(label)` 或 `branch(kind, name=...)` 建子 scope，用 `with` 或 `release()` 收尾；解除只改父子關係。`live_paths` 回全部存活葉的完整路徑；沒有子 scope 時只有自己。Selector 唯一才取消，不任選最新；[`StopSignal`](stop_signal.py) 向下傳遞，不上交錯誤或完整度。Scope 不依賴 WorkflowEnv；共用 operation 型別見 [`operations.py`](operations.py)。Notebook／Workflow 的外部取消與單次 acquire 的分界見 [Runtime〈Stop 與 Retry〉](v2/runtime/README.md#stop-與-retry)。Workflow 的目錄與 commit 見 [Workflow〈Record 與目錄〉](workflows/README.md#record-與目錄)。

## Offline experiment probe

從 [`zcu_tools.experiment.probe`](probe/__init__.py) 取單獨 stage。沒有全流程 wrapper 或 CLI。驗收方式見 [tests〈實驗定義〉](../../../tests/gui-validation.md#實驗定義)，圖形與腳本範例見 [Lab 離線驗收](../../../zcu_lab/README.md#實驗定義的離線驗收)。

| Stage | 輸入與結果 |
| --- | --- |
| [`run_stage`](probe/run_save.py) | 借用 caller 的環境執行 `run`，驗 Result shape 和 exact dtype，回 record、時間和最後的 Live PNG，不寫檔。 |
| [`save_stage`](probe/run_save.py) | 用明示 record 與 spec 寫 `directory/data.h5` 並還原，回還原 record、路徑、比較結果與 `cfg_issue`。可用 caller 自建 record。 |
| [`analysis_stage`](probe/analysis.py) | 用明示 record 和 `analyze` options 分析，回原物件及 Analysis PNG，不取得硬體或寫檔。 |

Run 和 analysis 回傳 `dict[str, bytes]`，以 `live-`／`analysis-` 加 URL-escaped 圖名和 `.png`，按 Figure 目前尺寸、100 dpi 編碼。Stage 釋放自己的呈現，不重設環境 seed、不改接線或關閉 caller 的環境；[模擬環境](../simulators/README.md#environment-ownership)定義何時明確 close。Caller 自存 bytes，[probe snapshot 工具](../../../tools/snapshots.md#probe-snapshots)另管 snapshot 格式及比較。

[`probe.generators`](probe/generators.py) 的 `synthesize` 對公開 model 的輸出加高斯噪聲，`sample_iq_shots` 依 excited population 取 raw complex IQ；兩者各用本地 RNG，shape 與參數見 docstring。由 caller 組 Result，再單獨驗 save 或 analysis。`compare_roundtrip` 可直接比較兩份 Result，規則見 [比較函式的 docstring](probe/_comparison.py)：一般欄位 exact。`ProductSums` 比對型別、類別順序、校準與總和。直接用 `DataMeta` 宣告換算的浮點欄位容許 `2 * eps` 相對誤差。手寫轉換的欄位仍逐值精確比較。只標單位、不換算的欄位也精確比較，例如[讀出鏈 Auto 的搜尋座標和確認點](../../../zcu_lab/v2/chain/README.md#讀出調參的保存)。輸出 `False` 不等同 I/O 或 restore 失敗；後兩者會拋例外。固定 Run 值的範例見 [Lab 的 T2Echo 保存驗收](../../../zcu_lab/README.md#準備-python-檔)。

## GE 模型診斷

[`singleshot_ge_analysis`](utils/single_shot/ge/__init__.py) 只擬合，不畫圖。它回傳 [`GEFit`](utils/single_shot/ge/base.py)，包含校準值、SNR、標準誤、擬合品質和投影後的 histogram。實驗用它畫診斷圖，畫圖工具見 [Lab〈GE 診斷圖〉](../../../zcu_lab/v2/support/README.md#ge-診斷圖)。`GEFitOptions.length_ratio_max_relative_error` 只決定自由擬合的 joint readout length／T1 能否報成 `length_ratio`，不影響 `joint_length_ratio` 的估值與標準誤，也不拿來濾 writeback 候選。品質欄位見 [FitQuality](../analysis/fitting/README.md#fitting-helpers)，初選規則見 [Lab〈Readout 分析與 writeback〉](../../../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)。
