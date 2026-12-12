# `zcu_tools.resources.entry` result entry composition

**讀者：** framework-dev。Result entry、point、ledger 與輸出位置契約。

`ResultEntry` 只以 `result/<name>/` 構成條目。Caller 明確傳入 Result root 與 Database 輸出 root，Database 不參與條目的存在判定。條目名稱與 point label 是安全的單一路徑段，不代表物理量。同一 Result root 下以資料夾名稱判斷 entry 歸屬。Entry 不使用 UUID。舊 global／point 的 entry_id 不參與讀取或歸屬判斷，UTC 建立時間仍在使用時驗證。

檔名由 `resources.document_names` 擁有。Entry 與 point 都使用 `parameters.yaml`、`library.yaml`、`aliases.yaml`。
只有舊 `setup.yaml` 檔的 entry 開啟時，錯誤列出舊路徑與 `scripts/upgrade_parameters.py --scope filenames`。
Runtime 不讀舊名。需要內容升級時先改名，再跑 components，見[升級指南](../../../../docs/parameter-upgrades.md#先改檔名再升級內容)。

`create` 只在 Result 建立 global、entry 層只有標頭的 `library.yaml`、points 與 records。預設產生 UTC 建立時間。傳入 `identity=EntryIdentity(created_at=<UTC datetime>)` 可固定時間，非 UTC 或無時區時間會拒絕。這個參數不授權認領、覆寫或修復既有 entry，Result 目的地已存在仍拒絕。失敗只清理本次建立的條目，不刪 caller 的根目錄或既有資料。`open` 只要求 Result 目錄與合法 `parameters.yaml`，不猜測 legacy 格式。缺 `points/` 時 `list_points` 回空清單，缺 `records/` 時 `read_events_snapshot` 回空 tuple。這些讀取不建目錄。`open`／`parameters(point=...)` 在 global／point 首次讀檔時，將 Pydantic ValidationError 轉為 ValueError，訊息含文件完整路徑與原始驗證文字，cause 保留原錯誤。既有 view 的 edit／refresh 仍回報原本的 schema 錯誤。

`ResultEntry.read_identity(name, *, result_root)` 只驗 global header 與 general 的 UTC 建立時間，回 `EntryIdentity`。它不解析 component schema、不要求註冊歷史 component kind，也不要求 points 或 records 目錄。讀取不建立檔案或鎖，格式與 I/O 錯誤傳遞。

`list_points` 依 `parameters.yaml` 列出 label，不要求 library 或 aliases。`point_description` 只讀 `general.description`，不解讀其他欄位。`validate_point_parameters` 只要求可讀的 YAML mapping、參數 header 與目前 schema version。局部 component 或 leaf 格式錯誤不使 point 不可用，使用該值或寫入時才報錯。解析與 I/O 錯誤仍交 caller 逐 point 隔離，不讀 library 或 aliases。

`parameters(point=...)` 只要求 `parameters.yaml`。缺少它時回報公開 `MissingPointError`，它保留 `FileNotFoundError` 繼承關係。缺少 `library.yaml` 不阻擋選取，point library 為空且 revision=None，讀取不建檔。Schema、permission、其他 I/O 與額外引用檔缺失不歸類為 point 缺失。

兩個入口都不檢查或建立 Database，只有 Result 也能開啟。Save 按需建立量測輸出目錄；發布資產按需建立資產目錄。既有同名 Database 照用，混雜不另處理，見 [ADR-0063](../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。

`predictors_path` 是 Result 條目下 `predictors/` 的唯讀路徑。讀取 property 不建立目錄，也不列檔或驗證內容。`resources.predictor_file` 擁有其中 predictor JSON 的格式與讀寫。

## Notebook 文件組

用 `entry.documents(point=label)` 取得同一範圍的 `parameters`、`library` 與 `aliases`。省略 `point` 取得 global 三份文件。直接賦值或刪除後，同一 handle 讀得到暫存內容。呼叫該份文件的 `save()` 才提交。用 `with document.edit()` 修改時，區塊正常結束才提交一次。已有手動修改時，先提交再開啟 `edit()`。各檔案獨立驗證與提交。三份文件的量測快照取已提交內容，實驗存檔的呼叫見 [Notebook Save](../../notebook/README.md#共用實驗入口)。

## Global 與 point alias 表

Global 的 alias 存在 `<entry>/aliases.yaml`。每個 point 的 alias 存在 `<entry>/points/<label>/aliases.yaml`，與 `parameters.yaml`、`library.yaml` 並列。各表獨立，既有 point 缺檔時使用空表。

`entry.aliases(point=None)` 回傳綁單一檔案的 `AliasFile`。None 選 global，安全的單一路徑段 label 選該 point。Opener 只讀自己的檔一次，不要求 parameters 或 library 存在。缺檔得到空表與 revision=None，不建檔。用 `entry.aliases(point=label).table` 取得表的副本，檔案格式錯誤在取表時拋出。需要同次檔案的 revision 與錯誤時，呼叫 `read()` 取得 `AliasReadResult`。`document_revision(handle)` 也能取得同一份 revision。這三種讀法都取 handle 目前已安裝的觀察。成功保存或 refresh 會更新觀察。

`aliases.yaml` 使用 `format: zcu.aliases`，寫固定 `format_version: "1.0"`，讀接受 major 1 的 forward minor。`AliasValue = str | list[str]` 表達單一名稱、`$` link 或有序名稱／link 清單。Mapping 保留空字串、空清單、原始 `$` link 與元素順序。清單以 YAML list 保存，不編碼成字串。格式、結構與非字串元素錯誤延後存入觀察的 error，其他 I/O 錯誤直接拋出，不退回 preset。`AliasFile` 保存與驗證資料表示。`resources.entry.alias_table.AliasTable` 驗證語法、backward links，並在使用時解析。語法錯誤拋出 `resources.entry.errors.AliasSyntaxError`。Run snapshot、storage 與 acquired payload 也保留有序名稱清單；普通元件路徑解析只接受單一名稱，拒絕清單。Alias 工作焦點與 parameters 元件事實分開，見 ADR-0063。儲存先寫 sibling temporary，再原子 replace；失敗保舊檔並清 temporary。不提供跨檔交易、multiwriter merge 或掉電恢復。

`AliasReadResult.require_valid()` 在有延後格式錯誤時拋出原錯，否則回表。無效 bytes 仍有 SHA-256，不代表有效空表。Session 可先安裝參數與 library，實際 alias consumer 才報該錯。

`AliasFile.refresh(*, strict=False)` 重讀自己的檔。寬鬆模式安裝包含格式錯誤的新觀察；strict 遇格式錯誤拋出並保留原觀察。其他 I/O 錯誤一律保留原觀察。回傳值比較有序表與格式有效性，兩次無效則比較 bytes hash。只改註解、排版或可接受 minor 版號，以及缺檔與有效空表互換，回 False，但仍更新 revision。Session 語法由 caller 驗證，需額外准入時用 opener 開候選，不對已安裝 handle refresh。

透過 `entry.aliases()` 開啟的 handle 可用 `save(aliases)` 直接替換整表，包括壞檔。`entry.documents().aliases` 的整表替換會先核對已觀察到的 revision。直接編輯與 `edit()` 的提交也檢查 revision。成功後保留輸入的深拷貝與 writer revision。Point 的 alias 存檔要求 `parameters.yaml` 存在。

`new_point(mode="inherit")` 從 global 複製已有的 alias 檔。`mode="clone"` 只複製來源 point 的 alias 檔，適用同 entry label、跨 entry 路徑與 ParameterView。來源缺檔就保持缺檔，clone 不讀目的 global 的 alias。`mode="empty"` 不建立 aliases。之後改 global、來源或目的表都不影響其他表。

## 可攜 entry 範本

`load_entry_template(path)` 讀取 `format: zcu.entry-template`、`format_version: "1.0"`，接受 major 1 的 forward minor。它回傳具名 `EntryTemplate`，包含有序的 `components` model mapping 與 `EntryAliases`。Caller 必須先註冊 component models。Reader 只讀範本，entry、時間與 module library 由建立資源的 caller 管理。

範本必須有 `components` mapping 與 `aliases`。Components 沿用 point 的名稱、kind 與原 model 欄位驗證。`aliases` 是完整嵌套的 `zcu.aliases` 1.x document，內含 `format`、`format_version` 與 `aliases` mapping。Reader 在讀檔時拒絕錯誤 header、kind、欄位與非字串 alias bindings。`resources.entry.alias_table.AliasTable` 負責 alias 語法、backward links 與解析。

## 文件與 seed

Global 與 point 的完整參數文件共用 `schema.ParameterDocument`，general 欄位共用 `ParameterGeneral`。兩個 model 不攜帶 scope 身分。`entry.parameters()` 開 global，`entry.parameters(point="P1")` 開 P1，兩者都回傳 `ParameterView`。每個 view 綁自己的 `DocumentStore[ParameterDocument]`，磁碟格式不變。入口只讀選定 scope 的 parameters，不讀 library 或 aliases。

Entry 的 global 參數既供 global 工作，也供新 point 繼承。Point 自帶 kind、元件、metadata 與 general。General 的固定欄位只有 created_at、description 與 ext。舊 entry_id 即使格式不合法也忽略。Read／refresh 不改 bytes，明確修改時移除這個欄位。Global 同名換檔後，公開 refresh 或 new_point 會使用新內容，不因 UUID 拒絕。GUI 的 ContextService 使用同一批次 watcher 監看 entry 與 point 已安裝文件，resources 本身不建立 watcher，見 [ADR-0081](../../../../docs/adr/0081-point-data-disk-sync.md)。

Caller 可在 general.ext.flux_value／general.ext.flux_unit 記錄 global flux，ext 沿既有 YAML 值契約保存原值，不提供 flux 專用型別、驗證或單位換算。

`new_point` 的 mode 預設為 `"inherit"`，複製建立當下的 entry 參數、library 與 aliases。參數保留 general.ext、metadata 與可接受的 forward-minor 未知欄位，再更新 created_at。`mode="clone"` 必須帶 clone_from，從已發布 point 複製文件。inherit 與 empty 禁止帶 clone_from，不提供隱含 clone。`mode="empty"` 只建最小有效 parameters，包含標頭、目前 schema_version 與新的 general，不繼承任何使用者值，不建 library 或 aliases。New point 的 description=None 保留 inherit／clone 描述，empty 則沒有描述。字串明確設定描述，包括空字串。設定在本次建立與失敗清理範圍內完成。Global 與 point 的修改、引用與快照互不影響。

`initialize_point_parameters(label)` 將既有 point 的參數重新初始化為當下 global，供離線遷移在自有、未發布的 empty point 使用。它與 inherit 共用鎖內 refresh、驗證、原始 YAML 與未知欄位保真、component defaults 和新 created_at。它不複製 library 或 aliases，呼叫端擁有失敗清理與後續發布。

`ParameterContent` 在 capture 與序列化時只移除直接的 `general.entry_id`，保留其他未使用或未知內容，包括 `general.ext`。這不驗證整份文件，也不改來源檔案。

`document_revision(handle)` 接受 ParameterView、ModuleLibrary 與 AliasFile，不讀磁碟。`ParameterView.refresh(*, strict=False)` 回傳文件內容是否改變，與 library 的 refresh 相同。`strict=True` 完整驗證候選後才安裝。ContextService 的明確 reload 與 watcher 使用這個入口，失敗保留已發布內容、revision 與 binding。一般 refresh 仍按需驗證，不因未使用的 component 欄位失敗。

每個 `ParameterView` 綁一個 DocumentStore。屬性讀取只看記憶體快照。`edit()`、單行賦值與 `refresh()` 只讀寫自己的文件。修改多個 point 時逐筆提交，每筆各自成功或失敗。

Package functions `snapshot(view)`、`source_path(view)` 與 `document_value(document, path)` 提供完整 typed 投影、綁定文件位置與 logical YAML 值，不讀檔。Snapshot 對 bound content 執行完整文件的 model validation。Snapshot 也接受 EditView，只複製尚未提交的 draft。Document_value 只讀實際元件或 general 路徑，不展開角色，區分 explicit null 與缺值。`document_meta(document, path)` 回傳本文件該路徑的隔離 opaque metadata，不查值是否存在。`document_unit(document, path)` 只讀固定欄位既有的靜態 schema unit，包含尚未 set 的 optional leaf。直接指向已宣告欄位時，list、mapping 或 null 值不影響 label。Ext、mapping/list 內的子路徑、缺失路徑或無 metadata 的欄位沒有單位。查詢不讀 leaf 值、不執行 schema callback、不推導可變單位，也不換算值。`resolve_path(document, path, roles=..., reserved_names=...)` 只展開已捕捉角色的首段，不檢查後續 leaf 或 library key。Role、component、general 欄位和 expression 保留名稱碰撞時明確報錯，general 欄位必須使用 general namespace。這些能力不加成 view method，保留 snapshot、path 等合法元件名稱。

`document_fields(document)` 列舉 logical data 的隔離 DocumentField。Models／mapping 展開為葉列，list、null 與空 mapping 是單列。Segments 保留 literal keys；有空字串或點號的 row 沒有 editable_path，不以另一條 dotted path 冒充它。Row 的 metadata 是該 editable_path 的隔離 mapping，無法定址的列為 None。列舉不執行 serializers/model hooks、不讀檔或顯示 opaque forward-minor 資料。

`ParameterView(store, source, *, result_root, database_root)` 在建構時捕捉完整來源。Global 與 point 都必須提供 source 與兩個 roots。私有 binding 保存這些位置，不增加 view 公開成員。Clone 只比較 Result root，Database root 只設定 Save 輸出位置。直接建構與 ResultEntry 回傳的 view 使用相同規則。

`new_point(mode="clone", clone_from=...)` 接受同條目 label、`<entry>/<point>` 或相同 Result root 的 point `ParameterView`，Database root 可以不同。傳入 global view 會在建立目的地前報 ValueError，訊息指向 `mode="inherit"`。Clone 重讀來源位置當下已發布的 point 與 module_cfg，不用 view 的舊快照或 UUID，也不讀目的 global。目的 point 保留來源的其他 general 資料，更新 created_at。參數值與 metadata 原樣複製，不查 ledger、不匯入事件、不改寫 source，也不加 cloned_from。

`entry.library(point=None, *, assets=None)` 開啟 global library，傳入 point label 時開啟該 point 的 library。Assets 只供 materialization 使用。它不讀 point、不選 active point、不查 ledger，也不建立缺失文件。Entry 與 point library 缺檔時都回空快照與 revision=None，第一次非空 edit 才建檔。若外部先建立，edit 報衝突且不覆寫。Caller 可用 refresh 明確安裝外部文件。

來源缺 library 時，inherit／clone 的目的也不建立 library。兩種模式都由 library owner 的 copy_library 複製合法 Specs 與 forward-minor 容器欄位，忽略舊 provenance，不改來源檔、不備份。跨 entry 不匯入事件或附件，同 entry 也不加來源標記。Data 與圖片不複製。Clone 不承諾 point 與 library 的跨檔 snapshot，失敗清理本次 point。


## 元件與定義

具體 kind 與角色清單由 caller 註冊。`component_registry` 是空的共用 ComponentRegistry，`role_registry` 指向它的 roles。Caller 顯式註冊 model、RoleSpec、shorthand 與預設焦點的 kind patterns。Caller 從組合根載入定義模組並執行註冊，依賴方向由 ADR-0063 與 import contracts 固定。重複 bootstrap 報錯。

Registry 只做 kind 查表與 ComponentSchema 子類檢查。重複 kind 報 ValueError，非法 model 報 TypeError，未知 kind 報 UnknownKindError 並附相近名稱。失敗時 registry 保持原狀，unregister 後可明確替換。`kinds()` 回傳隔離的註冊順序 tuple，不驗證 model 或執行 factory。

ComponentSchema 只要求字串 kind。完整 component 投影與寫入沿原 model 的必填欄位、extra、defaults、validators 與 post-init hooks。Leaf read 只驗請求欄位的 annotation 與 field validators，包含 before，不執行 model validators。缺值使用該欄位的 default 或 default_factory，同一份文件重讀保持穩定。只靠 model validator 的舊欄位轉換不在 leaf read 發生，需明確 edit 或 parameter upgrade。Ext、wiring 與 module 都不是框架特例。

`component_field_specs(kind)` 依宣告順序深度優先投影 kind 的 pydantic 欄位，供編輯器使用。每個 FieldSpec 帶 segments、value_kind、required、choices、unit 與 description；巢狀 model 先列 group 再列子欄位，`kind` 不列。投影只讀 class 宣告，不讀值、不建 defaults、不跑 validator 或 I/O。未知 kind 報 UnknownKindError。頂層 text 欄位的 key 若等於沒有 via 的已註冊角色名稱，`reference_role` 填該角色；`role_candidates(document, role)` 依文件順序列出 kind 符合角色 pattern 的元件，供引用欄位的下拉選單使用。這沿用角色解析的既有慣例，不是引用標記，也不檢查目標是否存在。

`EditView.add_component(name, kind=..., **fields)` 在目前 edit draft 新增 registered model，不開另一筆 edit。
EditView 的 source 由 owning view 傳入，用於新增元件的錯誤來源；它不改寫入目的地。
`add_component_to_draft` 仍只接受文件 draft，不接受 EditView。
新增元件保留已產生的 defaults，避免 reload 或 seed 重生 factory 值。Seed 也複製當次 template validation 產生、原 YAML 尚未保存的 defaults。框架不檢查 canonical 或冪等，不替定義者修復 validator。

`ParameterContent` 承載 live point 與量測檔中的唯讀參數，不帶持久文件身分。空內容不帶 general 或 created_at。`parameter_content(view)` 複製 cached content，未用的 raw 區塊保持不解碼。`document_value` 在請求具體欄位時才驗證。`component(name)` 完整驗證單一 component，供依賴跨欄位不變式的 consumer 使用，不先驗其他 component。明確讀取完整 components、general 或 metadata property 時，owner 才驗證該 section。

`ParameterContent.projection(segments)` 以 document 路徑選取 subtree，不預驗其他 section 或 sibling。選完整 component 或 nested model 時仍執行該層 model 規則。`summary(describe)` 逐欄位驗證輸出的 scalar，將 sequence 交給 describe 產生形狀，不投影其隱藏 elements。未知且未輸出的欄位不擋摘要。完整 `project()`、component 投影與 edit 仍執行完整驗證。Invalid projection path 指名第一個不可讀 segment，schema 錯誤不降成空內容。

## 視圖與 metadata

ParameterView 與 EditView 共用的 FieldView 將 `{"__complex__": [re, im]}` 葉值讀成 Python complex，RoleView 也沿同一讀取路徑。其他 dict 與巢狀 BaseModel 欄位回傳 FieldView。子 view 保留完整路徑，每次讀取都跟隨 owning view 的最新快照。Scalar、null 與 list 回傳獨立 YAML 值，沒有 list index 子 view，list 內保留原始 YAML 元素。Malformed tag 由唯一的 core.complex_codec 拒絕，不當作一般子 view。Item access 使用單一 literal key，set／meta 使用點分路徑。空 key 或含點號的 key 無法以點分路徑定址，框架不拒絕這些 key，也不提供 escaping。

手動 scalar 賦值與 EditView.set 將 native complex 委派 core.complex_codec 編回既有 tag，再走原本的 schema 驗證。Container assignments 仍使用既有 YAML/model 契約。Snapshot、document_value、document_fields 與 DocumentSetCapture 等 non-view 路徑保留 raw tag，文件格式不變。每次寫入複製完整父元件 candidate，保留 dict 內的 model 型別，再由 resources 共用的 stage_model 以原完整 model 驗證。Schema 或 body 失敗不污染 draft、metadata 或磁碟。EditView 的元件、general、子 view 與 set 共用同一份 draft。元件名稱必須是 public identifier，不以底線開頭，也不是 Python keyword。Schema 只檢查這些 identifier 規則。View 綁定與 add_component 另拒絕會遮蔽 ParameterView 或 EditView 公開成員的名稱，錯誤指名衝突成員。公開成員聯集由兩個 class 自動取得，不維護保留字表。元件的欄位名不受框架保留，因此 wiring、ext、kind、components、entry_id 與 created_at 都可作元件名。

ResultEntry 管理的 store 在 use、refresh 與 edit 時也檢查遮蔽，失敗不發布快照、值或 metadata。直接建構 ParameterView 時，constructor 檢查初次綁定的快照。Caller 自建 store 時，後續 refresh／mutation 的檢查由 caller 的 store validate callback 負責。沒有 callback 的 store 可能發布遮蔽名稱，該元件無法以 view 屬性存取，需用 snapshot 與 document_value 讀取。

Global 與 point 文件使用 `format: zcu.parameter-container`、`format_version: '2.0'`，值在 components，`metadata` 是 dotted path 到 opaque YAML mapping 的旁表。Header、metadata 讀寫與 value staging 見[共用機制](../README.md#point-欄位視圖)。`ResultEntry.open()` 讀 global 文件、`entry.parameters(point)` 讀 point 文件時，都會拒絕舊 major 或含 `provenance` 旁表的文件，錯誤含路徑、讀到版本與期望版本；不轉換、不雙讀。

值與 metadata 在同一文件、同一交易提交。普通賦值、draft set、加入元件與子 view 寫入都保留既有 metadata，不產生來源、時間或 clone 標記。`edit().set_meta(path, mapping)` 整份替換該 path 的 metadata，`{}` 清空；不查值、不 deep merge、不解釋 stderr、source 或 comment 等 key。`meta` 回隔離 mapping，缺項回 None。Metadata 的領域意義與更新政策由 caller 擁有，Entry 不查 ledger。

## 樣本歷史

`ResultEntry.records(component)` 以安全單一路徑段綁定 `records/components/<component>.jsonl`，不讀元件 schema、不解析角色，也不建立檔案。綁定的 component 由 append 寫進每列信封，不從 producer 欄位取值。`JsonlRecordTable` 擁有只追加的行、每個 run 的最新整行讀取與明示 CSV 匯出；欄位、來源與失敗契約見 [record table owner](../record_table/README.md)。

## Records ledger

`ResultEntry.ledger` 綁定 records 目錄。新事件沒有 entry_id。舊事件的 entry_id 即使格式不合法也忽略，不參與讀取或 append 的歸屬檢查。缺 records 時讀取回空且不建目錄，第一次 append 才建立 records。RecordsLedger 擁有 typed 事件、部分讀取內容、JSON 附檔與 append-only 儲存。Caller 建立 acquire、save 或 accept 領域事件，提供事件 ID、UTC 時間與 frontend origin。Origin 是 gui、notebook 或 mcp。所有公開型別從 entry package 匯出。

Acquired 只保存 run 身分、experiment、point、roles 與事件時間，不另存 cfg 摘要。Global run 的 point 為 None，沿既有 nullable 欄位保存。Cfg 正本隨 native run data 保存。

`ResultEntry.read_events_snapshot(name, *, result_root)` 封裝歷史 entry 的身分、records 路徑與 ledger 讀取。它不解析 component，也不建立 entry、檔案或 lock。缺 entry、records 或 ledger 回空 tuple；已有 entry 的身分、ledger schema 與 I/O 錯誤傳遞，重導路徑的 symlink 拒絕。

`RecordsLedger.read_events_snapshot()` 供唯讀瀏覽完整事件清單，不取得或建立 lock file。它沿用 events 的 schema、重複 ID 與完整尾行驗證，不讀附檔，也不更新 handle 的增量索引。並行 append 的未完成尾行會報錯，caller 可稍後重新查詢。

`ResultEntry.read_contents_snapshot(name, result_root=...)` 與 `RecordsLedger.read_contents_snapshot()` 提供相同無 lock、無寫入的部分讀取。前者保留 global identity 與 root／entry／records／ledger 的 containment 驗證。兩者驗 JSON、版本、event／run ID、duplicate 與完整尾行，再回傳 detached `LedgerEventContent`。Results index 使用 `acquisition()` 取得時間與 acquired 身分，使用 `saved_paths()` 取得 run ID 與成功輸出的路徑字串。未使用的 origin、attachment、analyzed summary、Labber 路徑與 output metadata 不預驗。Saved paths 不授權開檔，讀檔 consumer 仍先驗 containment。實際消費的壞欄位指名 ledger 行與欄位；整筆 events／snapshot／project 仍完整驗證。

其餘讀取與追加都持同一 resolved path 對應的 per-user runtime lock，位置見 [resources owner](../README.md#檔案鎖)。每個 RecordsLedger handle 保存已驗證的 byte offset 與 event_id 索引，正常追加只解析新尾段。前 4096 bytes、上次 offset 前最後一行或檔案身分改變、檔案縮短，以及同大小但修改時間改變時，重新驗證整份 ledger。Ledger 的契約是 append-only。同 inode、相同頭部與前次尾行下，中段原地改寫並增長不在增量偵測範圍；`reload()` 明確從頭驗證並更新索引。回傳的事件互相隔離，附檔內容不快取。

新事件只寫 1.0。Append 完整驗證新事件，既有歷史只驗追加必需的 JSON、版本、event／run ID、duplicate 與完整尾行。不合完整 model 的歷史 payload 不阻擋追加。無效新事件在寫入前拒絕，原 bytes 保持不變。

`content(id)` 與 `contents()` 回傳 resource-owned `LedgerEventContent`，不讀附檔。`value(path)` 只驗請求欄位的 annotation、field validators 與必要祖先，支援序列的零起算索引。缺值沿欄位 default，同一份內容保持穩定。`project()`、`events()`、`read_events_snapshot()` 與 `get().event` 明確投影整筆事件，執行完整 payload model 與跨欄位檢查。部分讀取不因無關壞 leaf 失敗，實際使用該 leaf 才報 ledger 路徑與欄位錯誤。

讀取 1.0 與較新 1.x 時，envelope 與 kind-specific payload 忽略不支援欄位，包括舊 cfg_summary。歷史 ImportPayload 只保留 source_event_id 與 source_event_json，不解讀 source_entry_id。`get` 的 raw event_json 保留原行，讀取不改寫行或附檔。Index 不驗未使用的 attachment reference。`get` 真正讀附件前，先驗 `records/<event-id>.json` canonical reference，再確認實體路徑未經 symlink 逃出 records。帶 record 的 append 先發布新 JSON 附檔，再追加事件，不修改 caller model 或既有附檔。失敗可以留下孤兒附檔或不完整尾行，不提供 crash recovery。

`ResultEntry.record_analysis(analysis_kind, *, run_ids, summary, record=None)` 記錄跨 run 分析，回傳可供 `ledger.get(id)` 查詢的事件 UUID。事件保留 caller 的分析種類、輸入 runs 順序與 JSON 摘要，origin 為 notebook；不查 run 資料，也不要求工作點。非 None 的 record 交給 ledger 保存與引用，內容格式由 caller 決定。入口只記錄分析，不寫回值；使用者以一般 point 或 global 編輯寫入值，需要時自行寫 metadata，Entry 不自動連回分析事件。

Accepted 不要求前序事件或 run。Producer 先 append accepted，再提交值與 metadata。Point commit 失敗時 accepted 可以保留，值與 metadata 仍由 DocumentStore 單檔交易控制。Ledger 鎖不延伸到 point；兩者不是跨檔交易。

`ParameterWriteback` 與 `ParameterUpdate` 的 `create_kind` 是選填的 registered kind，預設 None 不建立元件。
`commit_parameter_updates` 在同一 edit 以公開 `draft.add_component` 建立缺少的元件，再 set 值與 metadata。
只用該項提案欄位建立元件，其餘使用 registered model defaults。既有元件只更新指定欄位。
Kind 與欄位由 caller 註冊，框架不指定實驗 kind。任一筆驗證失敗，建立、值與 metadata 整組不寫，見 ADR-0008。

`writeback` 提供共用 arb asset／parameter／module／waveform／record 項目與 `apply_writeback`。RecordWriteback 接受具體元件名與 producer JSON 欄位，補上 captured run_id、目的地 point、accepted 時間與事件 source。Global target 的 point 為 None，ledger 與 record row 都可保存 null。
`validate_writeback` 讓跨 pane 呼叫者先核對每組提案與 Run 證據。目的地的資源可用性、schema 和 I/O 由各寫入 owner 在 Apply 處理。

Writeback 入口遞迴將 record dict／list 內的 numpy floating／integer scalar 轉為 Python float／int，不修改 producer 的資料。
Float 沿用 Python rounding，integer 保留精確值；非有限結果與其他非 JSON 值在追加 accepted 前拒絕。
Ledger 與 record sink 使用同一份正規化 JSON。Dev 欄位選填，caller 單位不轉換。

Caller 傳入固定文件的 write target、已解析的具體路徑，以及具名 evidence，包含 run_id、origin 與可選 source。
`BoundDocumentWritebackTarget(view, storage)` 綁 global／point 參數、相鄰 library 和 entry 資產目錄。
建構時比對完整來源與 Result／Database 路徑，不同 entry、scope 或 roots 皆報 ValueError。
Global target 的 point 為 None，參數與 library 編輯不改既有 point。
`ParameterWriteback` 的 metadata 為 None 時保留原值；mapping 在同筆參數 commit 整份替換。
Executor 不加入事件、來源或時間。Module／waveform 項目只交 Spec 給 library owner，不保存 per-leaf stderr 或來源。

`ArbAssetWriteback(key, samples)` 發布 `WaveformSamples` 到 entry 的 `<database_path>/arb_waveforms`。
`arb_asset_update_status(database_path, item)` 使用同一比較規則讀取當下狀態，不建立目錄或寫入。
同一批的重複 key 在追加 accepted 前拒絕。Ledger 只記 `arb_waveforms/<key>` 和
`{sample_count, duration_us}`；committed value 另含 `status`（`created` 或 `existing`）。
[資產 owner](../waveform_assets.md) 在寫任何檔案前檢查整組。樣本相同保留原檔；同 key 樣本不同拒絕整組。

Executor 先追加一筆 accepted，再依序提交資產、參數、library module／waveform 與逐筆 records（ADR-0063）。
各組保留供應順序。Parameters 與 library 各用一次 edit，任一項無效整組不寫。
Setter 捕捉各項驗證後的值，整組成功才回傳；後項覆寫不改前項的 receipt。
Record 直接使用 append 回傳的完整 row。Library 到首次執行 library 項目才開啟，key、family 與 Spec 由 library owner 驗證。

`WritebackResult(event_id, committed)` 依實際提交順序排列；accepted payload writes 依供應順序排列。
`CommittedWrite.index` 保留供應 tuple 的位置，即使 path 重複也可逐項關聯。
Ledger append 失敗原樣傳播，不寫資產、文件或 records。組失敗拋 `WritebackApplyError(result)`，停止後組並保留事件與已提交項目。
資產組內的 I/O 錯誤也保留已確認的前綴；`applied` 計已確認的項目數，不計組。沒有跨文件交易、retry 或 rollback。

Notebook 與 GUI 共用 executor。GUI context owner 發布每份成功文件，並在資產組完成或 I/O 中斷但留下已確認前綴時更新一次共用資產版本。
GUI 不事後重讀目的地。GUI service 標記已確認前綴後原樣拋 cause，保持既有 wire 錯誤分類。

## 輸出位置

`entry_predictor_paths(entry_root)` 為明確 entry upgrade 列出 sorted `predictors/*.json`，不讀內容、不建目錄，拒絕逃出 entry 的 symlink。與 `entry_component_paths` 一樣，以 `parameters.yaml` 識別既有 entry。

`ResultEntry.dispersive_path` 回傳 Result 條目下的 `dispersive/` 目錄。屬性不建立目錄、不讀 component 或 ledger，並拒絕逃出條目的 symlink。Entry 不提供這些檔案的 codec，也不把它們複製到 point。Caller 以 component 名或自選名稱組成 JSON 檔名，再經 [resources 分析格式 owner](../README.md#entry-分析格式檔) 的具名 load/save 讀寫。

`ResultEntry.fast_drag_designs_path` 回傳 Result 條目下的 `fast_drag_designs/`。和 `predictors_path` 一樣，該屬性唯讀，不建立目錄，也不列檔或驗證內容。Caller 選擇檔名並交給 [FAST-DRAG 設計檔 codec](../fast_drag_design_file.py)。

`ResultEntry.result_path` 是唯讀的 Result 條目路徑，`database_path` 是唯讀的 Database 輸出位置，不是上層 roots，也不保證 Database 已存在。`SaveLayout` 接收這兩個 exact paths、caller 產生的 stem、可選 point 與帶 timezone 的 saved_at，集中計算輸出位置。Stem 原樣使用，框架不補前綴或 run_id；非法路徑段直接拒絕。它不建立目錄或檔案。共用 saver 使用這些輸出，entry 不編排保存。`capture_storage(view, roles=None)` 從 global／point view 的 constructor origin 與 cached snapshot 捕捉 entry 名稱、point、description、exact paths 與 scoped ledger，不 refresh 或重開 ResultEntry。Global 的 point 為 None，point view 保留其 label。可選的 RoleView 必須綁同一 source 與 Result／Database roots，另一個合法 handle 可以使用。錯誤來源即使 roles 為空也拒絕。回傳的 roles 是解析當下名稱的隔離唯讀 mapping，不重新解角色或查目前焦點；省略 roles 時回傳空 mapping。

兩種 scope 都回傳 `StorageBinding`。Capture 不讀 library／aliases，不建立輸出或追加事件。

`ArtifactKey` 用 section、artifact name 與 member kind 定位輸出。Figure 與 analysis 另需 member_name，保留同 artifact 的多成員身分。名稱不承載物理語意，安全路徑段規則共用 entry owner。Figure 圖名為 `<section>_<name>_<member_name>`，各 token 原樣保留底線與 percent。每次保存選集使用新的 SaveLayout；同一 instance 中，不同 figure key 算到相同輸出路徑時，會拋出 ValueError 並列出路徑與兩個 key，不自動改名。同 key 可重算。Analysis 使用安全的 member_name 作檔名，producer 傳入 pane 名稱；section／artifact name 不參與 JSON 路徑。同 pane 可以跨 artifact 共用目的地，保存依選集順序覆寫。Data 與 analysis 不套用 figure 的碰撞檢查，不做批次內容去重或路徑衝突預檢。Symlink 不能讓目的地離開 entry root。

`SaveLayout.run_path` 回傳 exact absolute run 目錄，不建立檔案。完整 run_id 由 native metadata 或 ledger 證據識別，不從 stem 推論。

`bind_run_outputs(result_root=..., database_root=..., entry_name=..., point=...)` 綁定目前 roots 與記錄的名稱，不開 ResultEntry、不讀參數，也不要求 entry／point 存在。只有 None 名稱使用 unnamed_entry。None point 保持 None，Result 圖副本使用 entry 層 figures。顯式空字串與其他非法路徑段會拒絕，不建立輸出。回傳的 RunOutputBinding 透過 layout 計算 SaveLayout，prepare_ledger 只建立 Result 輸出目錄並綁定 ledger，不製造 global 或 point 文件。Entry 名稱、point 與 symlink 邊界仍由 resources 驗證。

Run 目錄為 `Database/<name>/runs/<stem>/`。Data 回傳其中的 data.h5 與當地日期樹 `Labber/YYYY/MM/Data_MMDD/<stem>.hdf5`。只有 Labber 初始目的已存在時才交既有 helper 取 numeric suffix，不作跨程序原子保留。

`SaveContext` 提供命名所需的 frontend name、run_id、point、roles、cfg values 與 saved_at。`default_save_stem` 將名稱中的 `/` 轉 `.`，依序接 hyphen-joined role values 與完整 run_id，各段以 `_` 分隔。Role list 按順序攤平，無 roles 時省略該段。命名 callback 由 caller 選擇，SaveLayout 不呼叫它。

Figure 回傳 run 的 `figures/<圖名>.png` 與 Result 的 point 或全域 figures 副本，副本名為 `<stem>_<圖名>.png`。Analysis 回傳 `runs/<stem>/analysis/<member_name>.json`。`Output` 提供 writer format 與絕對 exact path。Labber suffix 重用 datafile helper，只避讓既有檔案，不原子保留。其他 paths 固定，上層保存流程擁有 replacement 與失敗隔離。

`workflow_roots(result_path=..., database_path=..., workflow=..., run_id=...)` 使用同一組 exact paths，回傳 frozen `WorkflowRoots`。兩側目錄都是 `workflows/<workflow名>_<run_id>/`，保留完整 run_id。Workflow 名中的 `/` 轉 `_`。Result 保存小型 manifest/journal，Database 保存大量 acquisition data，iteration 位於其 `iter/` 下。它沿既有安全單段與 symlink escape 規則，只計算 absolute exact paths，不建立目錄或檔案，也不需要 point 或 saved_at。Workflow engine 擁有目錄建立與保存，不借 single acquisition 的 outputs 推導 workflow roots。

`new_run_id` 將帶 timezone 的時間轉為 UTC 時間戳，加上六個小寫 UUID4 hex 字元。預設取 UTC 現在，不從名稱解析時間，也不保證跨程序唯一性。

## 保存與版本

DocumentStore 擁有單檔衝突檢查與 atomic replace。檔案、快照與視圖使用相同工作單位。不同 leaf 可合併，同 leaf 衝突拒絕整筆交易。Entry 不提供條目鎖或多檔交易。

Model 的 before validator 可把舊欄位改成新欄位。Global／point 的 open、refresh 與空 edit 不寫檔。Library 讀取同樣不改檔，無效 Spec 略過並透過 snapshot.invalid_entries() 回報原因。非空 commit 在最新 normalized tree 合併與完整驗證，再把序列化差異套回 raw YAML，保留未改節點的引號、註解與順序。保存消費 actual model_dump 輸出，不用原欄位值繞過 serializer。格式轉換不生成 metadata。

Format 與 format_version 只描述容器結構。檔頭不符或 major 不同時拒絕載入。較新 2.x minor 保留容器層的未知欄位與 metadata 內容，不覆寫元件或 nested model 的 extra 策略。任何 minor 的完整投影與 edit 都由原 model 驗證完整元件 input：forbid 拒絕未知欄位，ignore 丟棄它們，allow 保留並公開它們。Ignore 丟棄的欄位在非空 commit 時移除。元件的 defaults、validators 與舊寫法演進由定義者決定，不綁容器版本號。Load 與一般 refresh 保留未使用的 component 內容。實際 leaf 讀取、完整 component 投影與 edit 各按自己的驗證邊界報錯。Edit 與 strict refresh 仍驗證完整文件，失敗不提交值或 metadata。

容器層剩餘未知欄位的 serialization 位置若不再是 mapping，或 key 已被 serializer 佔用，直接 raise，不猜重塑後的位置。

Global、point 與 entry template 另有整份文件的 `schema_version: N`，不取代 `format_version`。Caller 與 models 一起呼叫 `component_registry.configure_schema(ParameterSchemaPolicy(current_version, upgrade_command))`。未配置時拒絕使用，不採框架預設版本。讀取、refresh 與 commit 只接受目前版本，缺版或不同版本的錯誤列出來源、文件版本與目前版本，不改檔。錯誤的 Preview 與 Apply 指令以整個 entry 目錄為目標，template 則以該檔案為目標。Apply 含 `--apply`，複製執行會先備份再改檔。`create` 寫 caller 的目前版本，seed／clone 複製已驗證來源的版本。`read_identity` 仍只讀建立時間，不解析 component schema。

優先加有預設值的欄位，不為新增 optional 欄位升版。結構變更才新增純函式步驟。`entry_component_paths(entry_root)` 不解析 schema，回傳 global 與排序後的所有 point YAML 路徑，供離線升級使用。它以 `parameters.yaml` 識別 entry，不要求 point 的 `library.yaml` 存在。`resources.parameter_upgrade` 擁有通用升級鏈、逐檔 dry-run、備份與 apply；lab 擁有版本、完整分類與步驟。它不是 runtime 相容 loader，也不依賴可刪的 migrations。公開型別與 callback 契約見該模組 docstring，設計依據見 ADR-0063。

List 是整欄衝突與通知單位。等長編輯按位置保留未改資料。Resize 保留 typed base／draft 的最長相等前綴，替換後綴不沿用舊位置的 future keys。框架不推測元素身分。

## 角色與失敗

GUI 透過 ContextService 讀取作用中文件組的元件／device 共用 alias 表。
`apply_alias_rows(rows, point=None)` 一律 write-through，預設寫 global，明確傳 focus label 才寫該 point；其他 label 在讀寫前拒絕。
未開 entry 時以 no_context 拒絕，不保存 memory-only rows 或 presets。Startup 先開 entry，再明確套用 rows。
Inspect 保存所選 Destination。選 point 時改 global 表只更新 global cache 與 revision，不改作用中 point 或舊 capture。
兩層檔案同步見 [ADR-0081](../../../../docs/adr/0081-point-data-disk-sync.md)。
公開 `read_context` 不要求 GUI consumer roles 或 kind 檢查。Tab 在 Open／Refresh／Reset
捕捉作用中文件組與 alias 表，Run 使用固定 capture。GUI 不自動初始化 point alias，
也不使用 Notebook 的 focus／via 推論。Notebook 在[文件組](#notebook-文件組)讀寫原始 alias 表。`ParameterView.resolve()` 使用 caller 宣告的角色，不循 aliases.yaml 解析。MCP temporary overrides 不寫該檔。

`ParameterView.resolve` 使用 bound global 或 point 的快照。Sequence 取 role registry 的 RoleSpec，Mapping 可覆寫 kind pattern 與 via。未傳角色表時使用 caller 設定的有序 shorthand，沒有設定就報錯。

解析依序使用 explicit、匹配焦點、已解析元件的角色同名欄位或 via。Via 首段是已解析角色，其餘是元件內路徑。路徑的字串值視為目標元件名稱，缺少目標在 resolve 報錯，普通載入不預檢整圖引用。焦點只填一個角色。Notebook roles resolver 使用 RoleRegistry.default_focus 選取符合 focus kind patterns 的唯一候選。

Explicit 的 None 明確不綁該角色，不改用焦點或 via；讀取時指名 RoleResolutionError。省略 explicit key 才允許自動推論。自動推論缺引用或多個候選時省略該角色；via 的來源角色未綁時也省略衍生角色。未知角色、多餘 explicit、明確指定不存在的元件、實際 dangling 引用或 kind 不符仍以 RoleResolutionError 回報。RoleView 保留同次宣告，讀取已宣告未綁角色（包括 hasattr）時指名 RoleResolutionError；未知 attribute 仍為 AttributeError。RoleResolutionError 是 ValueError，工具不能把未綁角色視為不存在的 attribute。它的訊息指名角色與原因，只在有要求 kind 或使用焦點時列出它們；raise 端有更合適的措辭時（例如 session alias 表）以 message 提供完整訊息，`reason` 仍是可比對的短分類。RoleView 固定解析當下的名稱映射與 owning global／point 來源，元件值仍跟隨 ParameterView，回傳映射不可修改。來源由 ParameterView.resolve 捕捉；存檔 caller 只交給 capture_storage 驗證，不比較 callback 或讀 private binding。

`rename_entry(old, new, *, result_root=...)` 只移動 Result，不改文件內容，不檢查或移動 Database。目的 Result 已存在就拒絕，I/O 錯誤直接傳遞，沒有雙目錄復原流程。既有 handles 仍綁原路徑，必須以新名重新 open；之後新 Run 的 Save 使用 `Database/<新名>/`，既有 Run 重存仍沿記錄名稱，舊輸出留在 `Database/<舊名>/`。

Entry／point 提供隔離的 publication 與 read binding。ResultEntry.list_names 只列含 parameters.yaml 的直屬目錄，不解析文件或尋找 legacy 參數。ContextService 與 Notebook 沿公開 capability 讀寫 entry；GUI／MCP accept 由 context owner 接共用 writeback，不私取 point handles。
