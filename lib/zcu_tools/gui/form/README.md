**讀者：** framework-dev。建立 Qt-free Form 草稿，區別編輯、驗證、投影及還原。

# gui/form

`FormModel` 宣告輸入形狀，`FormInput` 持有原稿和明確的選項覆寫，`FormState` 管 current 和 base。宿主持有 state 並決定何時換來源、提交或保存。[ADR-0079〈中立 Core 與單一安裝流程〉](../../../../docs/adr/0079-form-field-transitions.md#中立-core-與單一安裝流程)界定分工。各宿主的提交門檻分別見 [ADR-0065（Measure）](../../../../docs/adr/0065-cfg-editing.md)、[ADR-0062（Workflow）](../../../../docs/adr/0062-experiment-workflow.md#表單-input-與-engine-普通值)、[ADR-0089（Inspect）](../../../../docs/adr/0089-inspect-document-commit.md)和 [ADR-0008〈寫回草稿與 Apply〉](../../../../docs/adr/0008-cfg-editor-session.md#結論)。

## 從宣告到草稿

用 [`static_defaults`](defaults.py) 從 Pydantic 宣告取 fresh raw JSON。需給欄位填 raw 初值、但不改 Pydantic 的值預設時，用 [`InputDefault`](model.py)。宿主可將已算出的 raw defaults 傳入 `FormModel.default_input(env, defaults=raw)`，照常檢查來源和求值，不必再跑一次 defaults hook。初值不是既有草稿的修補 API。

[`FormEnv`](model.py) 由宿主提供固定的參數、library 和裝置快照。Core 不刷新來源；沒參數來源仍可編普通值和純數學式。需要解讀 alias、運算子或下標時，見 [Session 的 Expression 查值](../session/README.md#值來源與-expression)。作者或使用者輸入的 `{"expr": text}` 只在支援它的 scalar 欄位求值，字串前綴 `$` 本身不會啟用求值。[ADR-0079〈原始草稿、求值與失敗〉](../../../../docs/adr/0079-form-field-transitions.md#原始草稿求值與失敗)定義原稿與求值分界；[`InputPolicy`](model.py) 說明如何停用能力。文字與 model 混合且無標記的 union（例如 `str | Model`）在 describe、求值或 restore 報帶欄位路徑的 `ValueError`；檢查會走過 nullable、型別 alias 和 model branches。生成的 ref／inline 是 [Form adapter 的 tagged 欄位](../form_adapter/README.md#選項與持久-spec)。

宣告的 expression 初值若能求得合法值，在支援 Expression 的欄位保留原文；choices 欄位只採納合法的 direct 結果，不因此開放 authored Expression。初值求值或該欄驗證失敗時留空，靜態 Pydantic 預設若有仍供一般驗證使用。來源本身不可用則照常報錯。`FormState.result` 給驗證過的 model 或欄位錯誤；`preview` 在整份草稿無效時仍給可獨立得到的 leaf 值和完整錯誤，不把 coercion、defaults 或已求值的 expression 寫回 input。普通 nullable 欄位以 None 表示未填，非 None 照常求值和驗證。不因其他欄位的值隱藏驗證錯誤。缺必填值保留 `Field required` 前綴；有欄位或父欄位的作者 description 時附呈現資訊，不改路徑。必填數值明填 null 時附在原型別錯誤後。

## 描述一層欄位

用 [`FormState.describe(path, env)`](model.py) 查指定欄位和下一層，根路徑是 `()`。路徑的整數是原始 model-list index，不是 picker 中的顯示順序。無效路徑報 `FormPathError`；這個 API 不求值、不寫 input、不補 defaults。[`FormFieldDescription`](description.py) 說明 `can_expand`、`branch`、`selected` 與 `selection_fixed` 的不同意義：例如 wrapper 攤平不改完整路徑，能展開也不保證有子欄。`fixed` 和 `selection_fixed` 都由宣告決定，不用當次 env 的選項數推定。每個 intrinsic tag 是一個選項；同一 model 的多個 tag 共用 branch fields，保留 JSON 型別與宣告順序。Branch 身分來自 annotation，不從動態選項推定。

宣告 [`Display`](model.py) 提供標籤、群組和其他呈現提示。合併時用 `overlay`，不要用公開屬性的預設值重建 metadata；只有外層明示的屬性才蓋掉內層；其他類型的 metadata 不用此合併規則。`Display(selector=...)` 宣告選項放在標題旁的下拉（`"dropdown"`，預設）或標題的右鍵選單（`"menu"`）；後者的選項以可見欄位名稱命名，select 也收這個名稱。普通 model 的單值結構 tag 不顯示。唯讀由 Core 強制，不由前端決定，同值可寫，替換 parent 或批次寫入也不能變更唯讀後代。[ADR-0079〈宣告唯讀與子樹〉](../../../../docs/adr/0079-form-field-transitions.md#宣告唯讀與子樹)說明作用範圍。

`list[Model]` 可依索引編輯；`describe` 回 `elements` 供前端選列。純量清單與 mapping 是整個 leaf。需鎖定名稱、順序或長度時，由 [Form adapter 的固定元素宣告](../form_adapter/README.md#固定元素宣告)提供政策，Core 不猜 identity。

## 寫值、選項與指令

[ADR-0079〈值寫入與選項切換〉](../../../../docs/adr/0079-form-field-transitions.md#值寫入與選項切換)說明 `write` 為什麼覆寫整個 raw 子樹，不能當成 select。要在宿主 guard 中準備候選，用 [`FormState.prepare_write`、`prepare_selection` 與 `install_input`](model.py)。候選只可在同一 owner turn、同一 current input 和 env 安裝，不跨 await 或 Reset 保存。Core 不核對候選建立時的 env；由宿主把準備、安裝、同步通知和發布放在同一 guard。通知期間可以讀，不可重入修改；參見 [Measure 的 tab form guard](../app/measure/services/tab_form.py)。安裝再跑 root 的 `check_input_change`，不重做來源檢查。Write 不求值舊原稿。Defaults、write、result 和 preview 都用 `check_sources`；Core 把 hook 的相對錯誤路徑接在 consuming model 路徑下。結構或來源拒絕不改草稿；普通無效值可留給 result／preview 報錯。結構錯誤的 `path` 是批次目標，`field_path` 是值內消費錯誤結構的欄位；訊息可列 annotation 允許的 discriminator 值。

### InputConverter

用 [`InputConverter`](model.py) 宣告同一欄位的選項轉換。較深的宣告優先；同一 model 的 hook 覆蓋自身 metadata。Converter 回完整新 input 和結構，Core 不補 defaults。沒有 converter 時，model select 只改選項覆寫，`selected` 可以和實際 `branch` 不同；scalar select 則寫選定值。一般有 env 的驗證只對明確覆寫查當前選單，不把選單當 raw branch 的完整值域。

要提供明確動作，使用 [`OptionCommand`](options.py)，只由當前匹配的選項提供。`run_command` 只改掛載欄位及後代。Converter 和 command 求值的路徑相對於該欄位，不補參與欄位的缺值。Callable 讀深度唯讀的 [`FormCommandSnapshot`](commands.py)，回 `FormCommandResult(selection, structure, input)`，以整個掛載子樹為單位。未知、不適用或執行失敗的命令不安裝候選。

### InputSuggestions

[`InputSuggestions`](model.py) 提供不限制合法值的下拉建議。切換文字／下拉只改呈現、不改原稿或 dirty 狀態。使用資料命令 preparer 的宿主先在 guard 中呼叫 `run_presentation_command`，回 False 再準備資料命令。

## FormState.restore_input

Form 的 JSON complex 表示與解析使用 [`core.complex_codec`](../../core/complex_codec.py)。

[`FormInput.to_json`／`from_json`](model.py) 使用 `{data, selections}`，沒有明確覆寫時 `selections` 是空 list；有覆寫時每筆以 path 陣列和 JSON value 保存，例如 `{"path":["axes",0,"mode"],"value":"list"}`。還原用 [`FormState.restore_input`](model.py)，不是把存檔欄位當作一批普通 write。相容性判準見 [ADR-0079〈保存與還原〉](../../../../docs/adr/0079-form-field-transitions.md#保存與還原)。還原依存檔清單的長度與位置逐項補新欄位；不相容的 selection 回初值並列 dropped，無 discriminator 的 union 原樣保留，不猜 branch。還原不呼叫 converter、查選項或驗證來源；缺 library key 或無效 leaf 留到一般驗證。成功一次安裝，base 不變。宿主從 dropped paths 報告不相容欄位。

`is_dirty` 用 `FormInput.same_as` 比對 model、原稿和選項覆寫，與已求值的 `changes(env)` 不同。整數與浮點數按數值比對，bool 不當成數字。`install_input`／`restore_input` 安裝後依序同步通知 subscriber，單一 subscriber 故障記 log，不回滾或擋住其餘通知。`reset()` 直接跑 callbacks，例外會傳出，不能沿用安裝的隔離保證。

需要從 cfg 或持久 Spec 生成宣告，讀 [Form adapter](../form_adapter/README.md)。需要 Qt 編輯草稿，讀 [FormEditor](../widgets/form/README.md)。
