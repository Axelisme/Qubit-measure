# `zcu_tools.resources.entry`

**讀者：** framework-dev。開啟 Result Entry，讀寫獨立文件，並定位歷史與量測輸出。

## 快速開始

- **Notebook 或檔案工具。** 用 [ResultEntry](#resultentry) 開啟[既有 entry](#result-entry-的身分)，用 [documents](#notebook-文件組) 取[同一 scope 的三份文件](#文件與-seed)。使用含合法 `parameters.yaml` 的 entry，並先註冊該 entry 的[元件定義與 schema policy](#元件與定義)。

  ```python
  from pathlib import Path

  from zcu_tools.resources.entry import ResultEntry


  def open_global(project: Path, name: str):
      entry = ResultEntry.open(
          name, result_root=project / "result", database_root=project / "Database"
      )
      return entry.documents()
  ```

- **不開檔的程式。** 用 [AliasRow](#aliasrow) 和 [AliasTable](#aliastable) 檢查[有序 alias 表](#global-與-point-alias-表)。

  ```python
  from zcu_tools.resources.entry.alias_table import AliasRow, AliasTable

  table = AliasTable((AliasRow("qubit", "Q1"), AliasRow("resonator", "$qubit.resonator")))
  ```

## Learn

### Result entry 的身分

只有 Result 資料夾也能開 entry。[ResultEntry](#resultentry) 以 `<result_root>/<name>/` 判定存在，並由 caller 另傳 `database_root` 指定輸出。`ResultEntry.result_path` 和 `ResultEntry.database_path` 是唯讀的條目路徑，不是上層 roots。Open 和 create 不檢查或建立 Database。同名 Database 已存在就照用，不另外整理混放資料。Save 和資產發布各自在需要時建目錄，見 [ADR-0063](../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。

Entry 名稱與 point label 都是安全的單一路徑段，沒有物理意義。同一 Result root 內以資料夾名稱判斷歸屬，不使用 UUID。舊 global 或 point 的 `entry_id` 不參與讀取與歸屬檢查，即使內容不合法也忽略。使用建立時間時仍驗證 UTC。

### 文件與 seed

要改這次的工作值，選定 global 或一個 point 再開檔。`zcu_tools.resources.document_names` 定義兩處共同的檔名：`parameters.yaml`、`library.yaml`、`aliases.yaml`。缺新參數檔而有舊 `setup.yaml` 時，入口報出舊路徑及 `scripts/upgrade_parameters.py --scope filenames`。Runtime 不讀舊名。需要升級內容時先改名，再跑 components，見[升級指南](../../../../docs/parameter-upgrades.md#先改檔名再升級內容)。

`zcu_tools.resources.entry.schema.ParameterDocument` 和 `ParameterGeneral` 不攜帶 scope。每個 point 擁有自己的元件、kind、metadata 與 general。General 的固定欄位只有 `created_at`、`description`、`ext`。Caller 可在 `general.ext.flux_value` 和 `general.ext.flux_unit` 保存原始 YAML 值。沒有專用型別、驗證或換算。讀取不改 bytes，明確修改才移除舊 `general.entry_id`。同名 global 換檔後，公開 refresh 或 seed 使用新內容，不比 UUID。`gui.session` 的 [watcher](../../gui/session/README.md#檔案重讀與-revision) 處理 GUI 檔案同步；resources 不建 watcher。

Global 文件也可作新 point 的起點。用 [ResultEntry.new_point](#resultentrynew_point) 選 seed：

| Mode | 參數來源 | Library 與 alias 來源 |
| --- | --- | --- |
| `inherit`（預設） | 建立當下的 global | 當下 global。有檔才複製。 |
| `clone` | 明示的既有 point | 只看來源 point，不讀目的 global。有檔才複製。 |
| `empty` | 最小有效參數文件，只有標頭、目前 `schema_version` 與新的 general | 不建檔。 |

建立後各 scope 的修改、引用與快照互不影響。`ResultEntry` 不因 global 後續變更重做 seed。

### Global 與 point alias 表

要讓同一份參數用在不同工作焦點，保存一張 authored alias 表，而不是改元件事實。`<entry>/aliases.yaml` 是 global 表，`<entry>/points/<label>/aliases.yaml` 是 point 表。兩者和 parameters、library 並列，互不回退。缺檔讀為空表，revision 是 None，讀不建檔。複製規則見[文件與 seed](#文件與-seed)。

`zcu_tools.resources.entry.aliases.AliasFile` 擁有 YAML 讀寫及資料表示。讀檔與寫檔都由 `zcu_tools.resources.entry.alias_table.AliasTable` 驗證整表語法及引用順序。AliasTable 在使用時才解析連結，不做 I/O 或保管工作焦點。`zcu_tools.gui.session.services.context.ContextService` 選擇和安裝作用中表，並在 [GUI 邊界](../../gui/session/README.md#alias-的工作焦點) 轉譯語法錯誤。

檔頭是 `format: zcu.aliases`。Writer 固定寫 `format_version: "1.0"`，reader 接受 major 1 的 forward minor。`zcu_tools.resources.entry.aliases.AliasValue` 是 `str | list[str]`。以下是 `aliases` mapping 的內容，不含檔頭：

```yaml
qubit: Q1
resonator: $qubit.resonator
participants: [$qubit.resonator, Q3]
spare: ""
```

[AliasTable](#aliastable) 只允許 `$alias.field` 指向前列。名稱和 link segments 必須是 public identifiers。空字串、空清單都表示未綁定。非空清單的元素必須是非空名稱或 link。YAML mapping 保留列順序、原始 link、空字串與空清單；清單以 YAML list 保存，不塞進字串。`participants` 是慣例列，順序隨 Run snapshot、storage 和 acquired payload 保留。一般元件路徑只接受單一名稱。Alias 解析不把名稱換成 tone index，見 ADR-0063、ADR-0065。

### 元件與定義

`zcu_tools.resources.entry.registry.component_registry` 是初始化為空的共用 [ComponentRegistry](#componentregistry)。`role_registry` 指向其 `roles`。組合根載入定義並顯式註冊 model、`RoleSpec`、有序 shorthand、預設焦點的 kind patterns 和[版本政策](#保存與版本)。重複 bootstrap 報錯。依賴方向見 ADR-0063、ADR-0072 及 import contracts。

`zcu_tools.resources.entry.schema.ComponentSchema` 只要求字串 `kind`，不特判 `ext`、`wiring` 或 `module`。完整元件投影與寫入執行原 model 的必填、extra、defaults、validators 與 post-init。Leaf read 只驗所需祖先、欄位 annotation 和 field validators，包括 before，不跑 model validators。缺值沿欄位 default 或 default factory，同份文件重讀保持穩定。只在 model validator 內處理的舊欄位，須走明確 edit 或 upgrade。

### 視圖與 metadata

用 [ParameterView](#parameterview) 讀已安裝快照，用 [EditView](#editview) 編輯一份草稿。`FieldView` 也供 `RoleView` 讀子欄位。字典或巢狀 BaseModel 產生子 view。子 view 保留完整路徑，讀取跟隨 owning view 的最新快照。Scalar、null、list 回獨立 YAML 值。沒有 list index 子 view，list 元素保留 raw YAML。

直接讀取 `{"__complex__": [re, im]}` 葉值時，`zcu_tools.core.complex_codec` 解碼為 Python complex，拒絕壞 tag，不當成子 view。單一 scalar 賦值與 `EditView.set` 經同一 codec 編回 tag，再走 schema 驗證。容器沿原有 YAML/model 契約。Snapshot、`document_value`、`document_fields` 和 [DocumentSetCapture](../../gui/session/README.md#固定-capture) 等非 view 讀法保留 raw tag。

Item access 用單一 literal key，`set` 和 `meta` 用點分路徑。含點或空 key 可保存，但無法用點分路徑定址。框架不提供 escaping。Metadata 是 caller 的 opaque YAML mapping，政策也歸 caller。值與 metadata 在同一文件和同一交易提交。一般賦值、加元件或子 view 寫入保留 metadata，不產生來源、時間或 clone 標記。Entry 不查 ledger。

### 角色與失敗

Notebook 的 [ParameterView.resolve](#parameterviewresolve) 用 caller 宣告的角色和 bound snapshot，不用 `aliases.yaml` 推論。Notebook 需要原始 alias 時直接開[文件組](#notebook-文件組)。GUI 的 [ContextService](../../gui/session/README.md#alias-的工作焦點) 採工作表，不做 Notebook 的 focus 或 `via` 推論。MCP 的 temporary overrides 不寫檔。

`RoleView` 固定解析當下的不可修改名稱映射和來源，元件值仍跟隨原 [ParameterView](#parameterview)。交給 [capture_storage](#capture_storage) 時用公開來源契約，不比 callback 或讀 private binding。未綁的已宣告角色，即使用 `hasattr` 也報 [RoleResolutionError](#roleresolutionerror)；未知 attribute 才報 `AttributeError`。

## Guides

### Notebook 文件組

在同一 [scope](#文件與-seed) 讀寫三檔時，用 [ResultEntry.documents](#resultentrydocuments)。指定 `point=label` 選 point，省略選 global。取回的 `parameters`、`library`、`aliases` 各自驗證、各自提交。直接賦值或刪除後，同一 handle 可讀暫存值。呼叫那份文件的 `save()` 才提交；`with document.edit()` 正常結束才提交一次。已有手動暫存時，先保存再進 `edit()`。三份文件的量測快照取已提交內容，見 [Notebook Save](../../notebook/README.md#共用實驗入口)。

### 可攜 entry 範本

先註冊[元件與版本政策](#元件與定義)，再用 [load_entry_template](#load_entry_template) 讀範本。把結果交給建立資源的 caller。Reader 驗證 alias 語法，但不解析連結、不建立 entry，也不決定時間或 module library。範本套用流程見 [Startup 教學](../../../../zcu_lab/tutorial/02-startup-and-entry.md)。

## Reference

### ResultEntry

`ResultEntry` 由 `zcu_tools.resources.entry` 匯出。下列入口使用 [Result 身分](#result-entry-的身分) 和[同一組檔名](#文件與-seed)。

| 呼叫 | 回傳與失敗邊界 |
| --- | --- |
| `ResultEntry.open(name, result_root=..., database_root=...)` | 開既有 Result 目錄及合法 `parameters.yaml`，不猜 legacy。Global 首次載入的 Pydantic `ValidationError` 轉成 `ValueError`，附完整路徑、原驗證文字和 cause。已開 view 的 edit 或 refresh 仍報原 schema 錯誤。 |
| `ResultEntry.create(name, result_root=..., database_root=..., identity=...)` | 只在 Result 建 global、只有標頭的 library、points、records。省略 identity 取 UTC 現在；`EntryIdentity(created_at=...)` 必須是帶時區的 UTC。既有目的地拒絕，不能用 identity 認領、覆寫或修復。失敗只清這次建的 entry，不動 caller roots 和既有資料。 |
| `ResultEntry.read_identity(name, result_root=...)` | 只驗 global 標頭和 `general` 的 UTC 建立時間，回 `EntryIdentity`。不要求元件定義、points 或 records。不建檔、不取鎖，格式或 I/O 錯誤傳遞。 |
| `ResultEntry.list_names(result_root=...)` | 只列含 `parameters.yaml` 的直屬目錄，不解碼，不找 legacy。 |
| `entry.list_points()`、`entry.point_description(label)` | 只以 point 的 `parameters.yaml` 列出 label，缺 points 回空；description 只讀 `general.description`。不建目錄，不開 library 或 aliases。 |
| `entry.validate_point_parameters(label)` | 要求可讀的 YAML mapping、參數 header 和目前 schema version。局部壞元件或 leaf 在使用或寫入時才報，讀取和容器解析錯交 caller 隔離。 |
| `entry.parameters(point=None)` | 開選定 scope 的 `ParameterView`，不開其他兩檔。Point 首次驗證錯誤沿 open 的路徑與 cause 契約。只有缺 `parameters.yaml` 是 `MissingPointError`，它繼承 `FileNotFoundError`。Schema、permission、其他 I/O 或引用檔缺失不冒充 point 缺失。 |

#### ResultEntry.documents

`entry.documents(point=None)` 開指定 [Notebook 文件組](#notebook-文件組)，省略選 global。`zcu_tools.resources.entry.documents.DocumentSet` 提供同一 scope 的三份 handles。

#### ResultEntry.library

`entry.library(point=None, assets=None)` 開選定 [scope](#文件與-seed) 的 module library。`assets` 只用於 materialization。不讀 point 參數，不選作用中 point，不查 ledger。缺檔是空快照和 revision=None，首次非空 edit 才建；外部先建會報衝突，不覆寫。要安裝外部版本可明確 refresh。

#### ResultEntry.new_point

`entry.new_point(label, mode=..., clone_from=..., description=...)` 使用 [seed 模式](#文件與-seed)。只有 `clone` 要求且允許 `clone_from`，不做隱含 clone。來源可用同 entry label、`<entry>/<point>` 或相同 Result root 的 point [ParameterView](#parameterview)。Database root 可不同。Global view 在建立目的前以 `ValueError` 拒絕並提示 `mode="inherit"`。Clone 從來源路徑重讀當下已發布的參數及 library，不用 view 舊快照、UUID 或目的 global。

Inherit 和 clone 保留參數值、metadata、`general.ext`、其他未修改的 general 內容及可接受的 forward-minor 內容，更新 `created_at`。`description=None` 保來源描述，empty 則沒有描述。字串明設描述，包括空字串。Template 驗證產生但尚未落檔的元件 defaults 一併複製。`zcu_tools.resources.context.library_store.copy_library` 複製合法 Specs 和 forward-minor 容器欄位，略去舊 provenance，不修改或備份來源。兩種複製都不匯入事件、附件、data 或圖片，不加 `cloned_from` 或其他來源標記。失敗只清本次 point。跨檔沒有共同 snapshot 保證。

#### ResultEntry.initialize_point_parameters

`entry.initialize_point_parameters(label)` 給離線遷移 caller 在自有、未發布的 empty point 上使用。用 [inherit](#文件與-seed) 的鎖內 refresh、驗證、raw YAML 與未知欄位保真，以及元件 defaults 和新時間，重設參數。它不複製 library 或 aliases。清理與發布歸 caller。

### rename_entry

`rename_entry(old, new, result_root=...)` 只搬 [Result 路徑](#result-entry-的身分)，不改文件、不檢查或搬 Database。目的 Result 存在就拒絕。I/O 錯誤傳遞，沒有雙目錄復原。舊 handle 仍綁原路徑，須以新名重開。新 Run 用 `Database/<新名>/`；既有 Run 重存沿記錄名，舊輸出留原位。

### AliasFile

`entry.aliases(point=None)` 只開指定 [alias 檔](#global-與-point-alias-表) 一次。它不要求 parameters 或 library 存在，寫 point 時才要求該 point 的 `parameters.yaml`。`AliasFile.table` 回傳已安裝表的深拷貝，或拋出讀到的格式或語法錯誤。`AliasFile.read()` 回同次 [AliasReadResult](#aliasreadresult)。[document_revision](#文件投影與欄位查詢) 可取相同 revision。三者均不重讀。

`AliasFile.save(aliases=None)` 成功後保存輸入深拷貝和 writer revision。明示 `EntryAliases` 時替換整表，包括壞檔。透過 `entry.documents().aliases` 開啟的 handle 在整表替換前也比對已觀察 revision。手動 edit 或 `edit()` 提交同樣比對 revision。儲存前驗證整表，語法無效時拋出 `AliasSyntaxError`，不改檔案 bytes。Writer 先寫 sibling temporary，再 atomic replace；失敗留舊檔並清 temporary。不提供跨檔交易、multiwriter merge 或掉電恢復。

`AliasFile.refresh(strict=False)` 只重讀自己的檔。寬鬆模式安裝含格式或語法錯誤的觀察，strict 拋錯並保留舊觀察。其他 I/O 錯都保留舊觀察。回傳值比較表的順序和有效性；兩次無效則比較 bytes hash。只改註解、排版、可接受的 minor，或在缺檔和有效空表間切換，回 False 但仍更新 revision。

### AliasReadResult

`AliasReadResult.error` 保留同次讀檔的解碼、格式、結構或語法錯誤。`require_valid()` 回 authored 資料，`require_table()` 回已驗證 AliasTable 的副本。兩者不重驗語法，遇無效觀察都拋原錯。無效 bytes 仍有 SHA-256，不是有效空表。除缺檔外的 I/O 錯直接傳遞。參數與 library 不必消費 alias 錯誤，見 [session 安裝](../../gui/session/README.md#alias-的工作焦點)。

### AliasRow

`AliasRow(alias, value)` 保存[一列 authored binding](#global-與-point-alias-表)。建 row 不驗整表；交給 [AliasTable](#aliastable) 時才檢查順序與語法。

### AliasTable

`AliasTable(rows=())` 與 `table.replace(rows)` 整批驗證 [alias 語法](#global-與-point-alias-表)。重名、自我引用或引用後列會拋 [AliasSyntaxError](#aliassyntaxerror)，不改舊表。`table.rows` 回有序、可隔離修改的 authored rows。`table.with_override(alias, component)` 回獨立表，原列的位置及依賴它的 authored links 不變，新 alias 加在尾端。不預查元件、kind 或裝置可用性。

`table.resolve_value(alias, point, kind=None)` 針對固定參數內容解析名稱或有序清單，選填 `kind` 時按 fnmatch pattern 驗元件。`table.resolve(alias, point, kind=None)` 只取單名，遇清單拒絕，不取首項。Link 只走需要的前列，不展開巢狀清單；list 不能作單名 link root。清單任一元素錯就拒絕整次讀取，保留零起算位置、原值、原因與 cause。`table.names(point, declarations)` 捕捉所有已綁名稱，含自訂 alias，略過空列和空的 scalar link 鏈。Declarations 要求單名並限制 kind，不做 `via` 推論或同名元件 fallback。

解析失敗用 [RoleResolutionError](#roleresolutionerror)。訊息指名 `$alias`。缺列時要求在 Aliases 新增，未綁時要求綁定；鏈停在空列時指出那一列。欄位缺失、不是名稱和 kind 不符各有診斷。`reason` 供 caller 比對，例如 `Unknown alias`、`Alias is not bound`。清單內未綁元素另用 `Alias list element is not bound`；領域預設只能對缺列或空 binding 回退，不能對壞元素回退。

### AliasReference

`zcu_tools.resources.entry.AliasReference.parse("$qubit.resonator.freq")` 回傳 `alias="qubit"` 和 `path="resonator.freq"`。裸 `$qubit` 的 `path` 為空字串。Alias 根須是公開識別字；有 path 時各段不可為空。Parser 不查 binding 或欄位。用於 [AliasTable](#aliastable) 的連結另要求欄位，且每段都須是公開識別字。

### AliasSyntaxError

`zcu_tools.resources.entry.errors.AliasSyntaxError` 繼承 `ValueError`。它表示 [AliasReference](#aliasreference) 的文字格式錯誤，或 [AliasTable](#aliastable) 的整表語法或順序錯誤。它不是 YAML 格式錯或查值時的未綁錯，也不含 GUI reason code，見 [GUI 轉譯](../../gui/session/README.md#alias-的工作焦點)。

### load_entry_template

`load_entry_template(source)` 回 `EntryTemplate`，包含保持順序的 `components` model mapping 和 `EntryAliases`。格式為 `zcu.entry-template`，版本 1.0、接受 major 1 的 forward minor。必填 `components` mapping 和嵌套的完整 `aliases` document，後者含 `format`、`format_version`、`aliases` mapping。元件沿用 point 的名稱、kind 和 model 欄位規則。Alias 段沿用 `aliases.yaml` 的格式與[語法驗證](#aliastable)。語法無效時載入立即拋出 `AliasSyntaxError`。

### ComponentRegistry

[元件登錄](#元件與定義) 只做 kind 查表與 `ComponentSchema` 子類檢查。重複 kind 報 `ValueError`，非法 model 報 `TypeError`，未知 kind 報 `UnknownKindError` 並附近似名稱。失敗不動 registry，`unregister` 後可明確替換。`kinds()` 回登錄順序的隔離 tuple，不驗 model、不執行 factory。

### component_field_specs

`component_field_specs(kind)` 依[元件欄位宣告](#元件與定義)以深度優先順序回 `FieldSpec`。包括 `segments`、`value_kind`、`required`、`choices`、`unit`、`description`，巢狀 model 先列 group 再列子欄，不列 `kind`。不讀值、不建 defaults、不跑 validator 或 I/O。未知 kind 報 `UnknownKindError`。頂層 text 欄名等於已註冊且沒有 `via` 的角色時，`reference_role` 填該角色。這不是額外的引用標記。

### role_candidates

`role_candidates(document, role)` 按文件順序列出符合該[角色](#角色與失敗) kind pattern 的元件，供編輯器下拉選擇，不預驗引用目標。

### ParameterView

`ParameterView(store, source, result_root=..., database_root=...)` 綁 [global 或 point](#文件與-seed) 的完整來源。兩 roots 和 source 均必填，不額外公開 binding 成員。ResultEntry 回傳和直接建構的 view 使用同一套來源規則。每個 view 只看自己的 `DocumentStore[ParameterDocument]`。屬性讀記憶體，edit、單行賦值、refresh 只讀寫自己的文件。改多個 point 就逐筆提交。

`view.refresh(strict=False)` 和 `ModuleLibrary.refresh` 都回報內容是否變動。一般 refresh 按需驗證，strict 完整驗證才安裝。`gui.session.services.context.ContextService` 的明確重讀及 watcher 用 strict 模式；失敗保留已發布內容、revision 和 binding。

ResultEntry 管理的 store 在使用、refresh、edit 時都拒絕遮蔽 view 成員。直接建構時檢查初次快照；往後由 caller 的 store validate callback 負責。沒有 callback 時，遮蔽的元件可能得透過 [snapshot、document_value](#文件投影與欄位查詢) 讀取。

#### ParameterView.resolve

用[角色契約](#角色與失敗)在 bound snapshot 上解名。Sequence 取 registry 的 `RoleSpec`，mapping 可覆寫 kind pattern 和 `via`。省略 roles 用 caller 的有序 shorthand，未配置則報錯。解析順序為 explicit、匹配焦點、既有元件的同名欄位或 `via`。Explicit `None` 是明確不綁；省略 key 才推論。焦點只填一個角色，`RoleRegistry.default_focus` 要求 focus patterns 的唯一候選。`via` 首段是已解析角色，後段是元件內路徑，該處字串是目標元件名。不預檢整張引用圖。

自動推論遇缺引用、多候選或 `via` 來源未綁時略過該角色。未知角色、多餘 explicit、指定不存在、實際 dangling reference 或 kind 不符報 [RoleResolutionError](#roleresolutionerror)。

### RoleResolutionError

`RoleResolutionError` 是 `ValueError`，不等於 attribute 不存在。它指名[角色](#角色與失敗)或 [alias](#global-與-point-alias-表)及原因。只有要求 kind 或使用焦點時附上對應資訊。Raise 端可用 `message` 給完整診斷，`reason` 保留可比較的短分類。

### EditView

同一 [edit](#視圖與-metadata) 的元件、general、子 view 和 `set` 共用草稿。寫入時複製完整父 candidate，保留 dict 中的 model 型別，再用 `zcu_tools.resources.parameter_fields.stage_model` 按原 model 驗證。Schema 或 body 失敗不污染 draft、metadata 或磁碟。

`draft.add_component(name, kind=..., **fields)` 在原 draft 加註冊元件，不開另一筆 edit。`EditView` 的 source 只供錯誤診斷。`zcu_tools.resources.entry.views.add_component_to_draft` 要文件 draft，不收 `EditView`。新增時保留已生成的 defaults，避免 reload 或 seed 重跑 factory；框架不檢查 validator 的 canonical 或冪等性。

元件名須是 public identifier，不能以下劃線開頭或用 Python keyword。Schema 只驗 identifier。View 綁定與加元件另拒絕遮蔽 `ParameterView` 或 `EditView` 的公開成員，錯誤指名成員。保留集合從兩個 class 取得，沒有手寫表。元件欄位沒有這類保留限制；`wiring`、`ext`、`kind`、`components`、`entry_id`、`created_at` 也可用作元件名。

`draft.set_meta(path, mapping)` 整份替換該路徑 metadata，`{}` 清空。不查值，不 deep merge，不解讀 `stderr`、`source`、`comment` 等 key。`meta` 回隔離副本，缺項回 None。

### ParameterContent

`ParameterContent` 是 live 文件或量測檔中的唯讀[參數內容](#視圖與-metadata)，不帶持久身分。空內容沒有 general 或建立時間。`parameter_content(view)` 複製快取，未用 raw 區塊留原樣；capture 與序列化只移除直接的 `general.entry_id`，保留 `general.ext` 和其他未知內容。不驗整份文件，也不改來源。

`content.component(name)` 全驗一個元件，適用跨欄位不變式，不驗其他元件。明確讀取完整 components、general 或 metadata 時才驗該 section。`content.projection(segments)` 選 subtree，不預驗 siblings；目標是完整元件或 nested model 時跑該層 model 規則。`content.summary(describe)` 只驗輸出的 scalar，把 sequence 交 `describe` 產生形狀，不讀未輸出的元素。完整 `project()`、component 投影與 edit 仍全驗。壞路徑指名第一個不可讀 segment，schema 錯誤不降空內容。

### 文件投影與欄位查詢

以下 `zcu_tools.resources.entry` 的函式都沿用[視圖](#視圖與-metadata)所綁來源，不讀磁碟。它們不加成 view methods，因此不佔用 `snapshot`、`path` 等元件名稱。

| 函式 | 回傳與驗證 |
| --- | --- |
| `snapshot(view)`、`source_path(view)` | 完整 typed model 投影和來源路徑。`snapshot` 對 bound content 全驗，傳 `EditView` 時只複製未提交草稿。 |
| `document_revision(handle)` | `ParameterView`、`ModuleLibrary` 或 `AliasFile` 的已安裝 revision。 |
| `document_value(document, path)` | 邏輯 YAML 值，只讀元件或 general 路徑，不展開角色，分 explicit null 與缺值。 |
| `document_meta(document, path)` | 隔離的 opaque metadata，不檢查該路徑有沒有值。 |
| `document_unit(document, path)` | 固定欄位的 schema unit，包括尚未 set 的 optional leaf。明示宣告的 list、mapping 或 null 不改 unit。Ext、容器內子路徑、缺路徑或無 unit metadata 時沒有 unit。不讀值、不跑 callback、不推導、不換算。 |
| `resolve_path(document, path, roles=..., reserved_names=...)` | 只展開固定角色首段，不查 leaf 或 library key。Role、component、general 與 expression 保留名稱碰撞時拒絕。General 走自己的 namespace。 |
| `document_fields(document)` | 隔離 `DocumentField` 列。Model/mapping 展葉，list/null/空 mapping 各單列。Segments 保留 literal keys。含空或帶點 key 的列沒有 `editable_path`，metadata 也為 None；其餘列附該路徑的隔離 metadata。不跑 serializer/model hook，不列 opaque forward-minor 內容。 |

### 樣本歷史

`entry.records(component)` 綁 [Result](#result-entry-的身分) 下 `records/components/<component>.jsonl`。只接受安全單段，不讀元件 schema、不解析角色、不建檔。Append 將綁定元件寫進信封，不信任 producer 的元件欄位。`zcu_tools.resources.record_table.JsonlRecordTable` 擁有只追加、每 run 最新整列及顯式 CSV 匯出，見 [Record table](../record_table/README.md)。

### Records ledger

[ResultEntry](#resultentry) 的 `ledger` 綁 `records/`。`zcu_tools.resources.entry.ledger.RecordsLedger` 擁有 typed events、部分讀取、JSON 附檔和 append-only 儲存。新事件不帶 `entry_id`，舊欄位即使壞也不參與讀取或 append 歸屬檢查。公開事件型別從 entry package 匯出。Producer 提供事件 ID、UTC 時間及 `gui`、`notebook` 或 `mcp` origin。Acquired 只記 run、experiment、point、roles 和時間。Global 的 point 為 None，cfg 正本在 native data，不另存摘要。

`ResultEntry.read_events_snapshot(name, result_root=...)` 和 `ResultEntry.read_contents_snapshot(name, result_root=...)` 讀歷史身分與 ledger，不開元件，不建 entry、檔案或鎖。缺 entry、records 或 ledger 回空 tuple。已有 entry 的身分、格式與 I/O 錯傳遞；路徑 containment 檢查拒絕重導位置的 symlink。Handle 上對應的 `read_events_snapshot()`、`read_contents_snapshot()` 也不取鎖、不讀附件、不改增量索引。它們驗 JSON、版本、event/run ID、重複 ID 及完整尾行。Events snapshot 另全驗 model。並行 append 的未完整尾行會報錯，caller 可稍後重查。

其他讀取和追加持同一 resolved path 的 per-user runtime lock，見[檔案鎖](../README.md#檔案鎖)。首讀後以 verified byte offset 及 event ID 索引續讀尾段。前 4096 bytes、前次 offset 前末行、檔案身分改變、縮短或同尺寸 mtime 改變，會從頭驗證。Append-only 不保證偵測同 inode、頭尾不變而中段原地改寫兼增長。`ledger.reload()` 明確重驗並更新索引。事件結果互相隔離，附檔不快取。

新事件寫 1.0，寫前完整驗證。既有歷史只驗安全追加所需的行、版本及 ID，不因無關舊 payload 壞 leaf 阻擋。無效新事件不改 bytes。讀 1.x 時 envelope 和 kind payload 忽略未知欄，包括舊 `cfg_summary`。歷史 `ImportPayload` 保留 `source_event_id`、`source_event_json`，不解讀 `source_entry_id`。`ledger.get(id)` 保留 raw event JSON 的原行。Index 不驗未用附件。實際讀附件時須是 canonical `records/<event-id>.json` 且實體路徑未逃出 records。附 record 的 append 先發布新附件再追加事件，不改 caller model 或既有附件。失敗可留孤兒附件或不完整尾行，不提供 crash recovery。缺 records 時讀不建，第一次 append 才建。

### LedgerEventContent

`ledger.content(id)`、`ledger.contents()` 和部分 snapshot 操作回 detached [ledger 內容](#records-ledger)，不讀附件。`value(path)` 只驗指定 annotation、field validators 和必要祖先，支援零起算序列索引。缺值沿同一份內容的穩定 default。`project()`、`events()`、完整 snapshot 和 `ledger.get(event_id).event` 全驗 payload 與跨欄位約束。實際使用的壞欄位指名 ledger 路徑、行或欄位。

Results index 用 `acquisition()` 取時間和 acquired 身分，用 `saved_paths()` 取 run ID 與成功輸出路徑，不預驗未使用的 origin、附件、analyzed summary、Labber 路徑或 output metadata。路徑字串不授權開檔，讀檔前仍由 consumer 驗 containment。

### ResultEntry.record_analysis

`entry.record_analysis(analysis_kind, run_ids=..., summary=..., record=...)` 追加 [ledger](#records-ledger) 的跨 run 分析，回事件 UUID。保留分析種類、輸入 run 順序及 JSON 摘要，origin 為 notebook。不查 run 資料，不要求 point。選填 record 格式由 caller 定義、ledger 保存與引用。不把值寫回；要更新值或 metadata 請正常 edit，不會自動連回事件。

### BoundDocumentWritebackTarget

`BoundDocumentWritebackTarget(view, storage)` 以 [參數來源](#文件與-seed) 綁參數、相鄰 library 和 entry 資產目錄。比對完整來源與 exact Result/Database 路徑，不同 entry、scope 或 root 報 `ValueError`。Global target 的 point 是 None，不改既有 point。

### commit_parameter_updates

`ParameterWriteback`、`ParameterUpdate` 的 `create_kind` 選填，預設 None 不建元件。`zcu_tools.resources.entry.writeback.commit_parameter_updates` 用同一次 [EditView](#editview) 加缺少的已註冊元件，再 set 值與 metadata。只用這項提案供應的欄位，其餘用 model defaults。既有元件只改指定欄位。Caller 定義 kind 和 schema，任一驗證錯誤則建立、值與 metadata 都不寫，見 ADR-0008。

### ArbAssetWriteback

`ArbAssetWriteback(key, samples)` 交 `WaveformSamples` 到 `[entry 的 Database 路徑]/arb_waveforms`。`arb_asset_update_status(database_path, item)` 只按相同規則比較，不寫或建目錄。[資產 owner](../waveform_assets.md) 寫前驗整組。同 key 同樣本保原檔，不同樣本拒整組。批內重複 key 在追加 accepted 前拒。Ledger 只記 `arb_waveforms/<key>`、`sample_count`、`duration_us`，committed value 另含 `status`，即 `created` 或 `existing`。

### apply_writeback

Notebook 和 [GUI](../../gui/session/README.md#寫入與發布) 共用 `zcu_tools.resources.entry.writeback.apply_writeback`。Caller 交固定 target、具體路徑、具名 evidence（`run_id`、`origin`、選填 `source`），不由 executor 再找來源或補 metadata。`validate_writeback` 可讓跨 pane caller 預驗每組提案和 Run 證據，目的地、schema、I/O 由其寫入 owner 在 Apply 驗。

五類項目是 arb asset、parameter、module、waveform 和 record。Parameter 的 metadata 為 None 時保留，mapping 時在同一 commit 整份替換。Module 和 waveform 只交 Spec，不保存 per-leaf stderr 或來源。`RecordWriteback` 收具體元件名與 producer JSON。它補固定 `run_id`、目的 point、accepted 時間及事件 source；global 在 ledger 和 record 可保存 null point。Dev 欄選填，不換單位。巢狀 dict/list 的 NumPy floating、integer 轉 Python float/int，不改 producer 資料；float 沿 Python rounding，int 保精確。非有限或其他非 JSON 值在追加前拒絕，ledger 和 record 用同一正規化內容。

Accepted 不要求前序事件或 run。Executor 先追加 accepted，再依資產、參數、library、逐筆 records 提交。各組保留供應順序。Parameter 與 library 各一次 edit，項目錯則該組不寫；library 到第一個 library 項目才開，owner 驗 key、family、Spec。成功後回各 setter 當時的結果，後項覆寫不改前項 receipt；record receipt 使用 append 的完整 row。

`WritebackResult(event_id, committed)` 按實際提交順序；accepted payload 的 writes 按供應順序。`CommittedWrite.index` 保留供應位置，重複路徑也可區分。Ledger append 失敗原樣傳遞、後續零寫入。執行首錯拋 `WritebackApplyError(result)` 並停止；保留 accepted、已提交項目和資產 I/O 的已確認前綴。`applied` 計項目，不計組。鎖和交易不跨文件，不 retry 或 rollback。

### 輸出位置

[Result](#result-entry-的身分) 放小型資源與歷史。`entry.predictors_path`、`entry.fast_drag_designs_path` 回各自同名唯讀目錄，不建目錄、不列檔、不驗內容。Predictor JSON 由 `zcu_tools.resources.predictor_file` 讀寫，FAST-DRAG 由[設計檔 codec](../fast_drag_design_file.py) 讀寫，檔名由 caller 選。`entry_predictor_paths(entry_root)` 供明確升級列出排序的 `predictors/*.json`，不讀內容、不建目錄，拒 symlink 逃出 entry。它和 `entry_component_paths` 一樣以 `parameters.yaml` 辨識 entry。

`entry.dispersive_path` 是 Result 下 `dispersive/`。它不建目錄、不讀元件或 ledger，拒 symlink 逃逸，不 seed 到 point。Caller 選 component 名或自訂名組 JSON 檔名，再交 [resources codec](../README.md#entry-分析格式檔)。

### capture_storage

`capture_storage(view, roles=None)` 從 [ParameterView](#parameterview) 捕捉的來源和快照取 entry、point、description、exact paths 和 scoped ledger，回 `StorageBinding`。Global 的 point 是 None。可選 `RoleView` 必須綁相同 source 與兩 roots，可來自另一個合法 handle；即使 roles 為空也拒不符來源。Roles 是隔離的唯讀已解析名稱映射，不追 live 焦點；省略為空。不重開 entry、refresh、讀 library/aliases、建輸出或追加事件。

### SaveLayout

`SaveLayout` 用 [exact paths](#result-entry-的身分)、caller stem、選填 point 與帶時區 `saved_at` 計算輸出，拒非法路徑段和 symlink 逃逸，不建立目錄或檔案，不替 stem 補前綴或 run ID。`run_path` 為 exact absolute run 目錄，完整 run ID 一律取 native metadata 或 ledger 證據，不從 stem 推論。每次保存選集用新 layout，保存流程由 caller 編排。

`ArtifactKey` 用 section、artifact name、member kind 定位；figure 和 analysis 另帶 `member_name`。各名稱沿用安全路徑段規則，不解物理含義。圖名 `<section>_<name>_<member_name>` 保留 token 裡的底線與 percent。同 layout 的兩個不同 figure keys 算到同路徑，`ValueError` 列路徑與兩 key；同一 key 可重算。不自動改名。Analysis 只用安全的 `member_name` 作 pane 檔名，不用 section/name。同 pane 可跨 artifact 共用，按選集順序覆寫。Data 與 analysis 不做 figure 式衝突預檢或批次去重。

| 產物 | 路徑 |
| --- | --- |
| Native | `Database/<name>/runs/<stem>/data.h5` |
| Labber | 當地日期樹 `Labber/YYYY/MM/Data_MMDD/<stem>.hdf5`。初始目的已存在才用 `datafile` helper 取 numeric suffix，不做跨程序原子保留。 |
| Figure | Run 的 `figures/<圖名>.png`；另在 Result 的 point 或 global `figures/` 存 `<stem>_<圖名>.png`。 |
| Analysis | Run 的 `analysis/<member_name>.json`。 |

`Output` 含 writer format 和絕對 exact path。除 Labber 避讓既有檔外，路徑固定，覆寫和失敗隔離由上層保存流程決定。

### bind_run_outputs

`bind_run_outputs(result_root=..., database_root=..., entry_name=..., point=...)` 用目前 roots 與記錄名綁定[輸出](#輸出位置)。不開 entry、不讀參數、不要求 entry 或 point 存在。只有 None 名稱用 `unnamed_entry`；顯式空字串或非法路徑段拒絕。None point 原樣保留，Result 圖副本放 entry 層 figures。綁定不建立輸出。`RunOutputBinding.layout` 算 `SaveLayout`，`prepare_ledger` 只建 Result 輸出目錄和綁 ledger，不造 global 或 point 文件。名稱和 symlink 邊界仍由 resources 驗。

### default_save_stem

`SaveContext` 提供 frontend name、run_id、point、roles、cfg values 和 saved_at。`default_save_stem(context)` 把名稱中的 `/` 換成 `.`，展平有序 roles 後以 `-` 接名稱，最後接完整 run ID。各段以 `_` 分隔，無角色時省該段。Caller 選命名 callback，[SaveLayout](#savelayout) 不代呼叫。

### workflow_roots

`workflow_roots(result_path=..., database_path=..., workflow=..., run_id=...)` 回 frozen `WorkflowRoots`。兩側的 `[exact path]/workflows/<workflow名>_<run_id>/` 保留完整 ID，workflow 名中的 `/` 換成 `_`。Result 放 manifest/journal，Database 放 acquisition data 及 `iter/` 內 iteration。只計算絕對路徑，驗安全單段及 symlink，不建檔、不需 point 或 saved_at。Engine 擁有建立與保存，不從單次 acquisition outputs 反推。

### new_run_id

`new_run_id(at=...)` 用帶時區的時間生成 UTC 時間戳，加六個小寫 UUID4 hex 字元。省略取 UTC 現在，不從名稱解析時間，不保證跨程序唯一。存檔定位見 [SaveLayout](#savelayout)。

### 保存與版本

`zcu_tools.resources.document_store.DocumentStore` 以單檔做衝突檢查和 atomic replace。不同 leaf 可合併，同 leaf 衝突拒整筆。List 是整欄的衝突與通知單位。等長編輯按位置保留未改資料；resize 保留 typed base/draft 最長等值前綴，替換的後綴不沿用舊位置 future keys。框架不猜元素身分，不提供 entry 鎖或多檔交易。

`zcu.parameter-container` 寫 `format_version: '2.0'`，值在 `components`，`metadata` 是 dotted path 到 opaque YAML mapping。Header、metadata I/O 和 value staging 見[共用欄位視圖](../README.md#point-欄位視圖)。Open/refresh/空 edit 不改磁碟。Library 讀取也不寫檔，略過無效 Spec，經 `LibrarySnapshot.invalid_entries` 回原因。Open 和 point 入口拒舊 major、錯 header 或 `provenance` 旁表，列路徑、讀到及期望版本，不轉換或雙讀。

非空提交在最新 normalized tree 合併並全驗。Owner 使用實際 `model_dump` 的序列化差異回寫 raw YAML，保未改節點的引號、註解、順序，不藉轉換生成 metadata。較新 2.x minor 保留未知容器欄位與 metadata，不覆寫 model 的 extra 規則。完整投影和 edit 仍由原 model 驗證。`forbid` 拒未知欄位，`ignore` 不投影未知欄位，非空 commit 移除；`allow` 保留並公開。Lax load/refresh 保未用元件原樣。Leaf、完整元件、edit、strict refresh 各用[自己的驗證邊界](#元件與定義)，edit 和 strict refresh 全驗，失敗不提交值或 metadata。Serializer 若讓未知欄位的原位置不再是 mapping，或佔用該 key，直接報錯。

Global、point 和 entry template 另用 `schema_version: N`，它不取代 `format_version`。Caller 以 `component_registry.configure_schema(ParameterSchemaPolicy(current_version, upgrade_command))` 設定政策，框架無預設。Read、refresh、commit 只接受目前版本。缺版或不同版會列來源、文件版與目前版，不改檔。Preview/Apply 指令以整個 entry 目錄為目標，template 則指向單檔。Apply 含 `--apply` 且先備份。Create 寫目前版，seed/clone 複製已驗來源版；[read_identity](#resultentry) 不解析 component schema。元件定義者掌管 defaults、validators 和舊寫法。優先新增有預設的 optional 欄位而不升版；結構變更才加純函式步驟。

`entry_component_paths(entry_root)` 供離線升級列 global 與排序後的 point YAML。它不解析 schema、不要求 library。`zcu_tools.resources.parameter_upgrade` 擁有通用升級鏈、逐檔 dry-run、備份與 apply；lab 擁有版本、完整分類和步驟。不作 runtime 相容讀取，也不依賴可刪的 migrations。型別和 callback 見該模組 docstring。上位依據為 ADR-0063、ADR-0072；GUI 的檔案同步另見 ADR-0081。
