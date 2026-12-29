**讀者：** framework-dev。為工作文件、樣本或分析資產找讀寫入口，也可查單檔交易與鎖的邊界。

# `zcu_tools.resources`

用各 owner 的公開入口；`DocumentRevision` 也可從 `zcu_tools.resources` 匯入。工作資源有自己的 scope；量測檔的容器與 I/O 另由 [datafile](../datafile/README.md) 管理。

| 要做的事 | 入口 |
| --- | --- |
| 開 entry 或 point、取工作文件、定位 Run 輸出 | [Entry README](entry/README.md) |
| 處理舊檔名、舊版參數或跨格式轉換 | 先按[資料狀態選工具](../../../migrations/README.md#choose-a-migration)。維護版本鏈時看[明確升級](#明確升級)。 |
| 讀寫 `library.yaml`，從固定 Spec 組 cfg | [Context README](context/README.md) |
| 在 Result scope 共用 `params.json` | [QubitParams](qubit_params.md) |
| 追加元件樣本、匯出 CSV 或解析 flux | [Record table README](record_table/README.md) |
| 在明確的 Database 目錄註冊或讀取 waveform | [Arb waveform 資產](waveform_assets.md) |
| 讀取模擬用中立資料及 YAML | [`simulation_schema.py`](simulation_schema.py)、[`yaml.py`](yaml.py)；model 專有驗證見 [simulators](../simulators/README.md) |

模組定位見 [ADR-0072](../../../docs/adr/0072-module-boundaries.md)，文件的來源與驗證分界見 [ADR-0090](../../../docs/adr/0090-working-document-validation.md)。

## 單檔交易

[`DocumentStore`](document_store.py) 擁有一份 typed YAML 的記憶體快照。Caller 提供 model 與 validation；沒有背景 watcher。`DocumentRevision` 是已安裝 bytes 的 SHA-256 和絕對路徑，不是再次讀檔的結果。缺席的選填文件沒有 revision；alias 可以觀察到無效 bytes，是否可用另有錯誤欄位。

提交時以最新的 normalized tree 比較：不同 leaf 可合併，同 leaf 競爭拒絕整筆。List 整欄參與衝突與通知，不猜元素身分。等長編輯保留未改位置的資料；resize 只保留 typed base／draft 的等值前綴，不把舊後綴的未知欄位裝回新位置。非空提交先驗證，再把序列化差異套回 raw YAML，保留未改節點。讀取與空 edit 不改 bytes。不提供多檔 prepare、rollback 或掉電保證。

Commit 或 refresh 成功才安裝新快照。Observer 在釋放鎖後收到變更，通知失敗不撤銷寫入。`read_validate` 是結構讀取的 opt-in，完整 `snapshot`、edit 和 strict refresh 仍驗 model。Strict refresh 不使用或更新普通讀取的驗證快取。入口與錯誤見 [`DocumentStore` 的 docstring](document_store.py)，跨程序編輯和 GUI 重讀見 [ADR-0081](../../../docs/adr/0081-point-data-disk-sync.md)。

## 檔案鎖

[`file_lock.lock_path_for`](file_lock.py) 說明從 resolved path 算 `.lock`、選 `$XDG_RUNTIME_DIR` 或系統暫存根的方式。`DocumentStore` 可顯式指定另一個 `lock_path`。鎖檔不放進 Result 或 Database，使用後保留；不能協調不同機器、不同使用者或不同 runtime root。資料旁的舊 sidecar 或其他機器留下的 `*.lock` 不自動刪除，掃描和傳輸仍忽略。用 sidecar 的 writer 不能和用 runtime lock 的 writer 並寫。

## 分析工作檔

[`load_fluxdep_session`／`save_fluxdep_session`](fluxdep_session_file.py) 讀寫 spectrums v3 HDF5。`FluxdepSession` 可由陣列與已發布的分析結果建構。Loader 不開檔內記錄的來源；saver 預設不覆寫。版面見 [Fluxdep spectrums v3](../../../docs/storage-format-history/fluxdep-spectrums-v3.md)。共用數值型別歸 `analysis`，reader 不做偵測或搜尋。

### Entry 分析格式檔

- [`predictor_file.py`](predictor_file.py) 管 `zcu.predictor` v2。檔案 reader 和 `PredictorFlux.from_mapping` 共用 flux 解碼與 `FluxFrame` 驗證；檔案讀取可容許未知 flux 欄位，mapping 入口會拒絕。完整性與物理模型約束由 `params.build_predictor()` 驗證。Reader 容許來源缺失，writer 要合法 `source`。版面、嚴格驗證與明確 v1 升級見 [Predictor v2](../../../docs/storage-format-history/predictor-v2.md)。
- [`dispersive_file.py`](dispersive_file.py) 管 `zcu.dispersive` v1。Load 傳 exact path，取 `DispersiveFileView`；只在 `require_g()` 時才驗 `g`。Writer 用嚴格 model；無合法來源或 `g` 無效不能重存。檔頭、GHz 欄位、原樣保留的 transition keys 及 atomic replace 的界線見 `DispersiveFile`、`DispersiveFileView` 和 `save_dispersive_file` 的 docstring。由 caller 選檔名並先建好 parent。
- [`fast_drag_design_file.py`](fast_drag_design_file.py) 管設計輸入、係數、建立時間與共用選名，不呼叫求解器。選名不保留檔名，writer 拒絕覆寫。見 [FAST-DRAG 設計檔 v1](../../../docs/storage-format-history/fast-drag-design-v1.md)。

<a id="scope-差別"></a>

## Point 欄位視圖

[`parameter_fields.py`](parameter_fields.py) 組 detached candidate，交 caller 的 model 驗證。`set_model_value` 可寫 model 欄位或既有 mapping 的末端 key，也可用 canonical 非負 ASCII index 改既有 list 元素，不建容器、不插入，也不寫 tuple 或 ndarray。Mapping 的數字字串仍是 key。Snapshot 可用整數投影 tuple 與 ndarray。值與 metadata 一律用工作單位，不做 SI 投影。`parameter_metadata.py` 不解釋 metadata 的科學意義；參數文件格式見 [Entry〈保存與版本〉](entry/README.md#保存與版本)。

## 明確升級

[`parameter_upgrade.py`](parameter_upgrade.py) 只管版本鏈、逐檔 dry-run、備份和替換。Caller 用 [`ParameterSchemaPolicy`](parameter_schema.py) 指定目前版本與命令，另以 `UpgradePlan` 提供分類、逐版驗證和純函式步驟。未標版只在明確升級流程辨識；runtime 不寫入升級。轉換的 notes 隨結果呈現，不寫入 YAML。Predictor 與 record 的升級有各自 owner，不走 component schema plan。

[`upgrade_backup.py`](upgrade_backup.py) 提供共用備份定位，規則見 [備份位置](../../../docs/parameter-upgrades.md#備份位置)。[升級指南](../../../docs/parameter-upgrades.md#先改檔名再升級內容)區分不改 bytes 的改檔名與內容升級。Legacy CSV 和歷史匯入工具所在版本見 [migrations](../../../migrations/README.md)，`lib` 不反向 import。
