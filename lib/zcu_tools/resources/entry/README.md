**讀者：** framework-dev、lab-author。開啟 entry 或 point，編輯工作文件，或定位歷史及量測產物。

# `zcu_tools.resources.entry`

| 工作 | 從哪裡開始 |
| --- | --- |
| 查一個檔該放哪裡，或要新增資料夾 | [目錄結構](#目錄結構) |
| 開啟條目或建立 point | [條目身分](#result-entry-的身分)、[文件與 seed](#文件與-seed) |
| 修改工作文件 | [Notebook 文件組](#notebook-文件組)、[單一 scope 的 library](#resultentrylibrary)、[alias 表](#global-與-point-alias-表) |
| 查參數為何不能保存 | [視圖與 metadata](#視圖與-metadata)、[保存與版本](#保存與版本)。需要離線轉換時，先[按資料狀態選工具](../../../../migrations/README.md#choose-a-migration)。 |
| 追查一次寫回 | 看[寫回流程](#apply_writeback)與[事件紀錄](#records-ledger)。要查元件的歷次數值，改看[樣本歷史](#樣本歷史)。 |
| 定位 Run 產物 | [輸出位置](#輸出位置) |

## 目錄結構

**規則。** 每個 entry 在兩側的目錄只有下表的內容。一個資料夾只有一種用途。要在最上層新增項目，先問使用者，再改本表。

```text
result/<entry>/
├── parameters.yaml  library.yaml  aliases.yaml
├── points/<工作點>/
├── samples/<元件>.jsonl
├── analysis/<種類>/
├── workflows/<名稱>_<run id>/
└── records/

Database/<entry>/
├── runs/<檔名前段>_<run id>/
├── Labber/<年>/<月>/Data_<月日>/
├── workflows/<名稱>_<run id>/
└── arb_waveforms/
```

| 位置 | 內容 |
| --- | --- |
| 最上層的三個 YAML | 目前的參數、module library 和 alias 表，見[文件與 seed](#文件與-seed) |
| `points/<工作點>/` | 該工作點的同樣三個檔 |
| `samples/<元件>.jsonl` | 樣本表：每接受一次結果追加一列，見[樣本歷史](#樣本歷史) |
| `analysis/<種類>/<元件>.json` | 分析結果。種類有 `predictors`、`dispersive`、`t1_curve`；`fast_drag_designs/` 的檔名是設計名稱。 |
| `analysis/<種類>/<元件>/` | 這種分析的圖和匯出檔。沒有結果檔的 Notebook 也用自己的種類名，例如 `reset`、`plot`。 |
| `records/` | 只供查閱：`ledger.jsonl`、它的附件 `<事件 id>.json`，以及 `import/` 裡的舊資料匯入報告，見 [Records ledger](#records-ledger) |
| `workflows/` | Result 側放執行紀錄，Database 側放原始檔，見[輸出位置](#輸出位置) |
| `runs/`、`Labber/` | 單次 Run 的數據、圖和 Labber 副本，見 [SaveLayout](#savelayout) |
| `arb_waveforms/` | [Arb waveform 資產](../waveform_assets.md) |

資料夾在第一次寫入時才建立，`points/` 和 `records/` 例外，建立 entry 時就有。舊 entry 的 `figures/` 是以前的圖副本，留在原地，程式不再寫入。程式不讀舊位置，用[搬移工具](../../../../migrations/README.md#move-old-entries-to-the-current-layout)整理。

**依據。** 使用者 2026-12-31 裁定。[ADR-0063〈Entry 的目錄〉](../../../../docs/adr/0063-persistence-ownership.md#entry-的目錄)說明為什麼這樣分。

## Result entry 的身分

`ResultEntry` 以 `<result_root>/<name>/` 為條目，不用 UUID。Entry 名和 point label 都是安全單一路徑段。`result_path` 和 `database_path` 是**條目**路徑，兩側的 roots 由 caller 提供。Open、create 和 rename 不檢查或建立 Database；寫入 owner 按需建輸出。[ADR-0063](../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)說明 Save 為什麼不以作用中 point 選目的地。

### ResultEntry

從 `zcu_tools.resources.entry` 匯入 `ResultEntry`。先註冊[元件與版本政策](#元件與定義)，再用 `ResultEntry.open(name, result_root=..., database_root=...)` 讀既有條目。入口和錯誤見 [`ResultEntry` 的 docstring](result_entry.py)：

| 需要的資料或動作 | 入口 |
| --- | --- |
| 開或建 entry | `open` 讀合法 global；`create` 不覆寫既有目錄，可傳 UTC `EntryIdentity`。 |
| 只列名稱或讀建立時間 | `list_names` 查 `parameters.yaml` 是否存在；`read_identity` 不解析 component schema。 |
| 列 point 或只讀描述 | `list_points`、`point_description`。 |
| 檢查 point 參數容器 | `validate_point_parameters` 不預驗所有元件和 leaf。 |
| 取得單一參數視圖 | `parameters(point=None)` 不開其他兩檔。缺 point 參數檔才用 `MissingPointError`，不以此掩蓋壞 schema 或 I/O。 |

[`rename_entry`](result_entry.py) 只改 Result 資料夾名。不改內容、不搬既有 Database 產物；已有 handle 須重開。既有 Run 重存仍用歷史名稱。

## 文件與 seed

工作文件是 `parameters.yaml`、`library.yaml`、`aliases.yaml`，global 和每個 point 各有一組。整組選擇及不逐名回退的規則見 [ADR-0081〈同一種資料不因 global 或 point 分兩套〉](../../../../docs/adr/0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)。舊檔名在離線模式明確升級，runtime 不雙讀；先依[升級指南](../../../../docs/parameter-upgrades.md#先改檔名再升級內容)改名，再升內容。

`ParameterDocument` 無 scope 欄位，`general` 固定欄位為 `created_at`、`description`、`ext`。`general.ext.flux_value` 或 `flux_unit` 是 caller 自有 YAML 值，文件不驗物理量也不換算。完整驗證將 `general.entry_id` 視為未知欄位。舊文件先依[基準變更](../../../../docs/storage-format-history/2026-12-30-migration-baseline.md)處理。`read_identity` 只驗檔頭和 UTC 建立時間。歷史快照投影 `general` 或完整文件時忽略 `general.entry_id`，不改動原始快照。

### ResultEntry.new_point

`entry.new_point(label, mode=..., clone_from=..., description=...)` 選下表。Clone 的來源可以是同 entry label、`<entry>/<point>` 或同 Result root 的 point view，不收 global view。從來源路徑讀當下已發布的內容，不用傳入 view 的舊快照。`description=None` 保留來源描述；明傳空字串會清為空字串。

| Mode | 參數與附件文件 |
| --- | --- |
| `inherit`（預設） | 複製當下 global；library、aliases 缺檔就不建。 |
| `clone` | 只複製明示來源 point；不讀目的 global。 |
| `empty` | 用目前 schema 版本和新的 general 建最小參數文件，不建 library 或 aliases。 |

Seed 保留值、metadata、生成的 defaults 和可接受的未知欄位，更新建立時間，不附來源標記。Library 複製的細節見 [`copy_library`](../context/library_store.py)。不複製 ledger、樣本、量測檔或圖。建點失敗只清本次建立的 point；建立後不隨 global 更新，也沒有跨檔一致快照。離線 caller 只想在自有未發布 empty point 重設參數時，用 [`initialize_point_parameters`](result_entry.py)，它不複製 library 或 aliases。

## Notebook 文件組

`entry.documents(point=None)` 回 [`DocumentSet`](documents.py)；省略 point 選 global。Global 的 `parameters` 沿用 `entry` 已載入的內容，別處存檔後不會自動更新，讀取前先呼叫 `parameters.refresh()`；point 的 `parameters` 在每次呼叫 `documents()` 時重新讀檔。三份 handle 獨立驗證、獨立提交。直接賦值或刪除後，同一 handle 可讀暫存值；`save()` 才提交。已有暫存值先保存再進 `with document.edit()`，區塊正常結束才提交。Notebook 的量測快照何時取已提交內容，見 [Notebook〈共用實驗入口〉](../../notebook/README.md#共用實驗入口)。

### ResultEntry.library

`entry.library(point=None, *, assets=None)` 只開該 scope 的 library。不開參數、不查 ledger；`assets` 只用於 materialization。缺檔、非空提交建檔與外部建立的衝突，見 [Context〈Module library〉](../context/README.md#module-library)。

## Global 與 point alias 表

`aliases.yaml` 和其他文件並列。`AliasFile` 讀寫 `zcu.aliases` 1.x，writer 寫 1.0。`AliasValue` 是 `str | list[str]`，保留 mapping 順序、原始 link 和空列。以下是 `aliases` 區塊：

```yaml
qubit: Q1
resonator: $qubit.resonator
participants: [$qubit.resonator, Q3]
spare: ""
```

`$alias.field` 只能指向前列；名稱與 link segments 須為 public identifiers。空字串、空 list 表示未綁；非空 list 的元素不能為空。一般元件路徑只接受單名。`participants` 是有序名稱的慣例列，不轉成 tone index。用途與工作焦點分界見 [ADR-0081〈Global 與 point alias 表〉](../../../../docs/adr/0081-point-data-disk-sync.md#global-與-point-alias-表)。

### AliasFile

[`entry.aliases`／`AliasFile`](aliases.py) 只觀察選定的 alias 檔。缺檔為有效空表，revision 為 None，不建檔。格式錯誤或語法錯誤保存在 `AliasReadResult.error`；`require_valid`、`require_table` 或 `.table` 使用時拋原錯。無效 bytes 仍有 revision，不阻擋參數或 library 單獨使用。Permission 等其他 I/O 錯誤直接傳出。

文件組 handle 以已觀察 revision 防止覆寫並行修改，不合併多 writer 的 alias 列。Write 前驗整表，成功以 atomic replace 更新觀察；失敗不改舊檔。`refresh(strict=True)` 拒絕安裝有格式或語法錯誤的觀察；寬鬆 refresh 可以安裝它。純註解、排版或合法 minor 的變化會更新 revision，但不算表內容變動。完整比較及 `save` 規則見 [`AliasFile` 的 docstring](aliases.py)。

### AliasTable

[`AliasTable`](alias_table.py) 建表或替換時驗整表，不做 I/O、不預查元件、kind 或裝置。`with_override` 回獨立表，既有列留原位，新列加尾端。`resolve_value(alias, point)` 依固定參數解析單名或清單；`resolve` 只收單名，不取 list 首項。Link 只解析使用的前列，不展開巢狀清單。清單任一元素錯就拒讀，保留元素位置與原因；缺列時不回退同名元件。

### AliasReference

[`AliasReference.parse`](alias_reference.py) 解析 `$qubit.resonator.freq` 的 alias 根與點路徑。裸 `$qubit` 的 `path` 為空；AliasTable 的 authored link 另要求欄位。Parser 不查實際 binding。

### AliasSyntaxError

[`AliasSyntaxError`](errors.py) 表示 alias 文字或整表語法、順序錯；不是 YAML 格式錯或查值失敗。GUI reason code 見 [Session 的 alias 轉譯](../../gui/session/README.md#alias-的工作焦點)。

## 元件與定義

組合根向 [`ComponentRegistry`](registry.py) 登記 `ComponentSchema` 子類、`RoleSpec` 和 schema policy；重複 kind 拒絕，未知 kind 報 `UnknownKindError`。模組不預載 lab 定義，見 [ADR-0072](../../../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

`ComponentSchema` 只要求字串 `kind`，不特判 `ext`、`wiring` 或 `module`。完整元件讀取會驗 model 與跨欄位規則；leaf 只驗所需祖先、欄位 annotation 和 field validators，並使用穩定的 default 或 factory。未用兄弟欄位不驗。只在 model validator 內處理的舊欄位，須做 edit 或 upgrade。分界見 [ADR-0090〈資料表示與完整性〉](../../../../docs/adr/0090-working-document-validation.md#資料表示與完整性)。

[`component_field_specs`](schema_fields.py) 由 schema 列出欄位路徑、類別、必填、選項、單位和描述，不讀值、不執行 validator。巢狀欄位以深度優先排列，不列 `kind`。頂層文字欄若與角色同名則帶 `reference_role`。

### 角色與失敗

[`RoleRegistry`](registry.py) 和 [`role_candidates`](schema_fields.py) 依 `RoleSpec(kind)` pattern 列出元件候選，不預驗引用。實際 alias 查值用自己的表，不能用候選替代。`RoleResolutionError` 指名 alias 或路徑及原因，不等同於 attribute 不存在。領域預設只可對缺列或空 binding 回退，不把 list 壞元素當作未綁。

## 視圖與 metadata

[`ParameterView`](parameter_view.py) 綁單一來源、Result root 和 Database root。用屬性或 item access 讀快取；item 是 literal key。巢狀 mapping 或 model 產生子 view，scalar、null、list 回隔離值；list 不是逐 index 的子 view。`set` 與 `meta` 用點路徑，不提供 literal dot 的 escaping。複數 leaf 經 `core.complex_codec` 還原或編碼；document projection 則保留 raw tag。

`EditView` 共用一份 draft。`add_component` 用已註冊 kind 及其 defaults。元件名須為公開識別字，不能遮蔽 view 成員；這不限制元件欄位。`set_meta(path, mapping)` 替換整份 opaque mapping，`{}` 清空，不解讀來源或做 deep merge。值和 metadata 在同一文件提交。完整驗證失敗不提交草稿；讀取及各種 staging API 見 [`views.py` 的 docstring](views.py)。

`ParameterContent` 可來自即時文件或歷史量測，沒有持久身分。完整 `component(name)` 或 `project()` 才全驗該 model；`projection` 驗選定 subtree，`summary(describe)` 不驗沒有輸出的序列元素。非 view 入口如 `document_value`、`document_meta`、`document_unit`、`document_fields` 不重新讀檔；各自的值、缺值和路徑契約見 [`field_views.py`](field_views.py)。`document_revision` 取三類 handle 已安裝 revision，見 [DocumentStore](../README.md#單檔交易)。

## 可攜 entry 範本

[`load_entry_template`](template.py) 在[完成註冊](#元件與定義)後讀 `zcu.entry-template` 1.x。範本有目前 `schema_version`、具名 `components` 和嵌套的完整 `zcu.aliases` 文件。Reader 驗證 alias 語法但不解析連結、不建 entry，也不選時間、roots 或 library。怎麼套用見 [Startup 教學](../../../../zcu_lab/tutorial/02-startup-and-entry.md)。

## 保存與版本

`zcu.parameter-container` 現行寫 `format_version: '2.0'`。參數在 `components`；`metadata` 以 dotted path 保存 opaque YAML mapping。Global 和 point 拒絕舊 major、錯 header 和頂層 `provenance` 旁表，不轉換、不雙讀。Forward 2.x minor 保留未知容器欄位，元件未知欄仍依原 model 的 extra 規則。

Global、point 與 template 另須使用 caller 提供的目前 `schema_version`。用 `component_registry.configure_schema(ParameterSchemaPolicy(current_version, upgrade_command))` 設定，框架無預設。錯版給來源及 Preview／Apply 命令，不改 bytes。Create 寫目前版，seed 複製已驗來源版。優先新增帶預設的 optional 欄位；結構變更的明確升級見[參數升級指南](../../../../docs/parameter-upgrades.md)。

單檔 edit 保留未改 raw YAML 的引號、註解和順序。不同 leaf 的合併、同 leaf 衝突與 list 行為見 [DocumentStore〈單檔交易〉](../README.md#單檔交易)。Entry 不設跨檔交易。普通 read／refresh 按需驗證，strict refresh 完整驗證，失敗保留舊內容和 revision。GUI 如何判斷 watcher 重讀與安裝，見 [Session〈檔案重讀與 revision〉](../../gui/session/README.md#檔案重讀與-revision)。

## 樣本歷史

[`entry.records(component)`](result_entry.py) 綁 Result 的 `samples/<component>.jsonl`。元件名是安全單段，不是角色；不讀 schema、不建檔。Append 用綁定元件蓋過 producer 的 `component`，另帶 `run_id`、`point`、`at`、`source` 和 producer 欄位。寫回使用 accepted 的時間與事件 ID；global 可為 null point。最新整列的讀取和信封細節見 [Record table 的條目樣本](../record_table/README.md#條目樣本)及 [`JsonlRecordTable.append`](../record_table/jsonl.py)。這不是 ledger。

## Records ledger

`entry.ledger` 綁 `records/ledger.jsonl`。新事件寫 1.0，帶 producer 提供的 ID、UTC 時間與 `gui`、`notebook` 或 `mcp` origin，不寫 `entry_id`。Acquired 記 run、experiment、point、roles 和時間，不另存 cfg 摘要；accepted 是寫回意圖，不代表所有項目已寫成，見 [apply_writeback](#apply_writeback)。各型別見 [ledger models](ledger_models.py)，可讀 ledger 的用途和正本邊界見 [ADR-0091](../../../../docs/adr/0091-records-ledger.md#ledger-只作紀錄)。

[`RecordsLedger`](ledger.py) 以 [per-user runtime lock](../README.md#檔案鎖)保護增量讀寫；外部改寫後用 `reload()` 重驗。兩個 `read_*_snapshot()` 從頭讀、不取鎖、不讀附檔、不更新索引，遇並行追加的不完整尾行可能須重讀。讀取 methods 的 docstring 區分完整事件與延遲驗證的 `LedgerEventContent`。無效新事件不改 bytes；安全追加只驗已存事件的結構、版本及 ID，不驗未用 payload。選填附檔為 `records/<event-id>.json`，先發布附檔再追加事件；失敗可留下孤兒附檔或不完整尾行，不修復或回滾。既有 `analyzed` 事件及選填 JSON 附檔仍可讀取。分析匯出是否寫 ledger 見 [ADR-0072〈分析 app 的輸出與寫回〉](../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回)。

## apply_writeback

[`apply_writeback`](writeback.py) 使用 caller 固定的 `WritebackTarget`、具體路徑、`WritebackEvidence` 和項目，不重找工作焦點。`BoundDocumentWritebackTarget(view, storage)` 要求 scope 與兩側 exact entry path 一致。套用前可用 `validate_writeback` 檢查提案和 Run 證據，不能取代 owner 的目的地、schema 或 I/O 驗證。[ADR-0008](../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)說明 Apply 誰負責選目的地；GUI 的 Primary 與 Post 是兩次 acceptance，不合成同一筆交易。

先追加 accepted，才依資產、參數、library、逐筆 records 提交。每組內按供應順序。參數及 library 各用一次 edit，任一項出錯則該組不寫；library 到需要時才開。`RecordWriteback` 收元件名與 producer JSON，executor 補 `run_id`、目的 point、accepted 時間與事件來源。其 docstring 說明 NumPy 值的轉換及拒絕非有限 JSON 的時機。資產使用 [waveform owner](../waveform_assets.md) 驗整組，無差異時不覆寫；批內重複 key 在 accepted 前拒絕。

`WritebackResult(event_id, committed)` 依提交順序回各 owner 當時確認的 detached 值，後項覆寫不會改前項的收據。`CommittedWrite.index` 是原供應位置，accepted payload 的 writes 也照供應順序。Ledger append 失敗直接傳出，不再寫其他項目。執行的首錯拋 `WritebackApplyError`，保留 accepted、成功組與已確認的資產前綴；`applied` 算項目，不算組。不重讀目的地、不重試或回滾。

### commit_parameter_updates

[`commit_parameter_updates`](writeback.py) 用固定視圖的同一次 edit 寫入值及 metadata。`create_kind=None` 不建缺少的元件；提供已註冊的 kind 才以提案欄位及 model defaults 建立。既有元件只改明示欄位；`metadata=None` 保留，mapping 整份替換。任一 validation 失敗，建立、值和 metadata 都不發布。Library 的同批入口是 `commit_library_updates`，只收 Spec。

## 輸出位置

`ResultEntry` 提供唯讀的 `predictors_path`、`fast_drag_designs_path`、`dispersive_path`，都在 `analysis/` 下，不建輸出。Caller 選檔名，格式由 [resources〈Entry 分析格式檔〉](../README.md#entry-分析格式檔) 擁有。離線升級以 [`entry_component_paths` 或 `entry_predictor_paths`](result_entry.py) 列明確來源，不解碼內容。

[`capture_storage(view)`](storage.py) 只用 view 的已綁來源及快照建 `StorageBinding`，不重開、不重讀、不建產物。Workflow 用 [`workflow_roots`](save_layout.py) 算 Result／Database 的 `workflows/<name>_<完整 run_id>/`。它把 workflow 名的 `/` 換成 `_`。兩側目錄用途和 iteration 版面見 [Workflow〈Record 與目錄〉](../../experiment/workflows/README.md#record-與目錄)。

### SaveLayout

[`SaveLayout`](save_layout.py) 列出一個 Run 的各檔路徑。`SaveLayout.for_run` 用 entry 的 Database 目錄、檔名前段、run ID 和帶時區的量測開始時間建立，一個 Run 只建一次。不建檔，也不看目的地有沒有檔案。前段、run ID 或圖名不是單一合法路徑段時拋 `ValueError`。

| 檔案 | 位置 |
| --- | --- |
| 數據 | `runs/<前段>_<run ID>/data.h5` |
| 圖 | 同一個 Run 目錄的 `figures/<artifact 名字>_results_<圖名>.png` |
| 分析 | 同一個 Run 目錄的 `analysis/<artifact 名字>.json` |
| Labber | `Labber/YYYY/MM/Data_MMDD/<前段>_<run ID>.hdf5`，日期是量測開始的當地日期 |

開啟的檔案用 `SaveLayout(run_path=<該檔的目錄>, labber=None)`，圖和分析放在它旁邊。寫檔與覆寫由[存檔層](../../experiment/README.md#保存一組產物)負責，規則見 [ADR-0063〈Run 輸出位置與 writer 權責〉](../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。

### default_save_stem

[`SaveContext`](save_names.py) 提供完整 frontend name、point、roles 和 cfg values。`default_save_stem` 將名稱的 `/` 改為 `.`，展平有序 roles 並以 `-` 接名稱，兩段以 `_` 相接；無角色就省略該段。自訂 callback 也只回傳前段，由 [SaveLayout](#savelayout) 接上 run ID。
