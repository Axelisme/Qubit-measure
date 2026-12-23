**讀者：** framework-dev。從 cfg 或持久 Spec 生成 Form，選擇初值、module 和 logical 編輯入口。

# gui/form_adapter — 從輸入型別生成 Form

`zcu_tools.gui.form_adapter` 將輸入型別與作者的起始樹轉成 [`FormModel`](../form/README.md)。Host 提供固定來源，Adapter 將驗證後的表單值轉回原輸入型別。Field 的形狀來自 annotation，不由欄位名稱推斷。Measure 的資料流見 [ADR-0073〈Adapter 是黑箱〉](../../../../docs/adr/0073-measure-form-derivation.md#adapter-是黑箱)；[ADR-0065〈Measure tab 的 input 與使用〉](../../../../docs/adr/0065-cfg-editing.md#measure-tab-的-input-與使用)定義 Run／Load 草稿，[Measure〈Save 的放行〉](../app/measure/artifacts/README.md#save-的放行)說明存哪份 Run 結果。

## 選擇入口

從 `zcu_tools.gui.form_adapter` 的公開根匯入 `Form`。

| 要做的事 | 入口 |
| --- | --- |
| 從 cfg 與起始樹生成整份表單 | [`Form(Cfg, tree)`](form.py)。`default_input(env)` 建新原稿；`to_cfg` 將成功的 Form 結果還原成 cfg。Native 錯誤保留原始路徑和理由，只有原欄位名與元素索引不變時才標在對應欄；轉換後的 sweep 路徑不當作 editor 欄位。 |
| 編輯一個具體的 module 或 waveform Spec | [`module_form(spec_type)`](form.py)。用同型的 `input_from_spec` 或 `template_input` 建新草稿；`to_cfg` 保留 child key，不讀資產也不展開成 native cfg。 |
| 手寫 FormModel 內只生成一個 module 欄位 | [`ModuleInputField`](module_input.py)。將 `.annotation` 放在欄位，在同一路徑宣告 `.options(env)` 和 `.converter(env)`，使用同一份 capture。成功值交 `.to_spec` 轉換。 |
| 建 Form 前查引用是否存在 | [`FormContext.has`](context.py)。區分缺 key、slot 或 alias 和語法／來源故障，不 materialize。 |
| 在表單顯示裝置最後讀到的設定 | [`FormContext.devices`](context.py)，和 `FormEnv.devices` 是同一次捕捉。 |
| 查單一 module 欄位的模式與實際值 | [`Form.read_module`](form.py)。用同次 input 和 env，不換來源。 |

需要執行程式算初值時，傳 `Form(Cfg, tree, initial_values=factory)`。Fresh input 時 factory 接收固定 env 和這次新建、未求值的 raw defaults；可修改後傳回，也可傳回另一份完整 JSON。Form 複製結果並整份採用，不回填漏掉的宣告初值。這條入口不改形狀、requiredness 或 `Hidden` 規則，也不在編輯、preview 或 Run 重算。`Form` docstring 列 `field_order` 和初值錯誤。輸入型別原有的 `converters(env)` 和生成的 module converters 使用同一個固定 env；原 hook 在同路徑優先。生成器不自動繼承其他 hooks 或 validators。Whole mapping 不支援作者樹的 `Expr(...)` 或整份 literal seed；可由 core default 或普通草稿寫入供值，mapping 中的 `expr` key 是資料。

[`cfg_model.DeviceName`](../../cfg_model/device_name.py) 驗名稱語法，不查硬體。生成器取 `FormEnv.devices` 的名稱當建議，不以清單限制合法名稱；nullable 可留 None，清單外的既有名稱仍顯示。手寫表單匯入本 package 的 `DeviceName` 可得到同一個 provider。建議與文字模式的切換屬 [Form 的 `InputSuggestions`](../form/README.md#inputsuggestions)。

## 選項與持久 Spec

Module 選項可含 None、符合 family 的 captured keys 與可編輯的 Inline kinds。Nullable 的明確 None 預設使初始選項停用；僅僅允許 None 不會替 required 欄位填值。Raw input 用 `{"kind": "ref", "name": key}` 或 `{"kind": "inline", "module": content}`。Ref 不展開到子欄位。`ModuleRef` 用 capture 驗 key；持久 Spec 內的 `KeyRef` 保留 child key，不要求它存在於表單的 capture。兩者的名稱都只接受 literal；巢狀 `KeyRef` 不加 choices 限制。Standalone waveform 也用同一投影和 seed 流程，materialize 時從固定 capture 取 library 與 arb asset path，不必包成 Pulse。

[ADR-0079〈共用 inline 政策〉](../../../../docs/adr/0079-form-field-transitions.md#共用-inline-政策)定義 module 和生成 union 的 raw 繼承。同型依生成後可編輯的型別判定，移除 `QickParam` 後逐層比對，不依 raw 值有效性或本次生成的 class identity。多一個 None 就不同型；即使內層相同，`list[Axis]` 也不繼承到 `list[Axis] | None`。缺值和無效原稿都照搬，不求值、不修補。從 ref 切換讀固定 Spec，inline 切換不重讀來源。Gauss 換 FlatTop 可保留 `length`，但 `raise_waveform` 用目標初值，不把原波形塞進去。普通切換與 `to_inline` 不等同。後者是明確複製固定 Spec 的指令，保留 child key；在已 inline 的 owner 入口是 no-op。來源失敗不安裝草稿。Copy 或 `input_from_spec` 不帶 module metadata；保留 ref 時仍 materialize 含 metadata 的來源。條目編輯器在表單外保存 metadata，見 [Session〈結構〉](../session/README.md#結構)。

生成的普通 tagged-model union 沿用同名同型繼承，重新選同一 branch 保留原稿，不保存離開分支的草稿。原生 branch 遞迴投影 module、sweep 和巢狀 model，轉回 cfg 時只還原當前分支。手寫 FormModel branch 保留自身宣告。從 None 切入時建目標初值，沒初值的必填欄仍空著；明確預設 None 的 nullable union 初始顯示 None。若宣告者要覆寫切換方式，用 [Core 的 `InputConverter`](../form/README.md#inputconverter)。Module 節點標唯讀會鎖整棵子樹；只標子欄位不會移除 key 選項。可用 `Display(readonly=True)` 或 `FieldMeta(readonly=True)`，不是單值 Literal。

[ADR-0074〈表單與持久資料〉](../../../../docs/adr/0074-flat-readout-module.md#表單與持久資料)定義平鋪 Readout；類型、單位與子 Spec 見 [Readout 宣告](../../cfg_model/module.py)和 [Classifier 宣告](../../cfg_model/classifier.py)；巢狀 gate 的例子另見 [CZ gate〈結論〉](../../../../docs/discussions/2026-12-05-cz-gate-module.md#結論)。Classifier 在 Advanced，切換模式沿一般繼承規則，不清空錯誤的 `confusion_matrix`；Mux 不由 Form 推導校準。

## 範本與 Slot

先 `Form.bind_templates(catalog, adapter=...)` 才能解析作者樹的 Template／Slot。目錄與 placeholder 政策見 [ADR-0073〈持久範本目錄〉](../../../../docs/adr/0073-measure-form-derivation.md#持久範本目錄)。綁定時檢查語法、family 和 seed 路徑，建立 input 才展開 placeholder 並拒絕缺 bindings。`module_form` caller 也能直接呼叫 [`template_input`](form.py) 並提供 catalog 和 env，回傳 input 已帶該範本的 model；換範本就建新 state。

`Template.set` 和 `Slot.set` 寫原 Spec 欄位名，不含生成 wrapper。`Slot.set` 只作用於 `copy=True`。覆寫若穿過 child key，只複製路徑經過的 Spec，其餘 key 保留。缺 child、family 不合或來源故障照常報錯，不改 library。選用 Slot 或 Template 由 `make_form(ctx)` 的作者決定，不自動複製。Model-list seed 用原欄位名按位置填值；某位置的 Expr 求值失敗不使用該欄的靜態預設，不影響其他位置的初值。錯誤路徑保留 list index。範本不接受 seed module metadata。

## Hidden 填入值

[ADR-0073〈Form 的形狀與初值〉](../../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值)定義哪些欄位可隱藏。`Hidden(value)` 提供明確 literal，仍驗型別、範圍與交叉欄位。普通 core tree 由 `to_cfg` 供這個值；module 將 literal 當生成欄位的初值及預設，不因此新增唯讀。普通 core 欄位的 `Hidden()` 可省略有 default 的值，必填且無 default 則拒絕。Module seed 必須明填值，`Hidden(None)` 不是省略。

例如 `Template("readout", bindings={"resonator": "$resonator"}, set={"freq": Hidden(0.0)})` 用於 Run 確定覆寫 `freq` 的表單。巢狀路徑寫 `waveform.length`，不含 `module`。未複製的 Slot ref 仍取完整 Spec，不套覆寫；該欄位的 inline 選項共用隱藏政策。生成器不從 sweep 推論要隱藏哪欄。例如 [Bath reset frequency/gain 表單](../../../../zcu_lab/v2/twotone/reset/bath/freq_gain/form.py) 只隱藏 `cavity_tone_cfg.freq`／`gain`，不隱藏 `pi2_cfg.phase`。

## 固定元素宣告

[ADR-0079〈固定具名元素與參與清單〉](../../../../docs/adr/0079-form-field-transitions.md#固定具名元素與參與清單)定義原始索引和身份的分界。將 [`FixedElements`](fixed_elements.py) 傳入生成器的 `fixed_elements` 或手寫 `FixedElementsForm` 的同名宣告。具名模式固定有序名稱；重複名稱、增刪、重排或改名不能當普通 mutation 裝入。Participants 由一般驗證檢查非空、唯一且原始索引有效；不重填其他 tone。還原以存檔形狀為基準，不與新 capture 比名稱。Reset 才重新捕捉。`identify` 用原始 index 找身份，不查 participants。Logical observation 帶同一份 input 的 `ElementIdentity`，供 Run capture 保留該次名稱。

只傳 `list_path` 時使用固定槽位模式。它只固定目前 active inline list 的長度，允許改 label、換等長資料和 ref／inline 切換，不提供 ElementIdentity。可用 `("modules", "readout", "module", "tones")` 這類 canonical path 進入 wrapper。需要 picker label 時另宣告 `element_label`；真正唯讀仍由 [Form Core](../form/README.md#描述一層欄位)檢查。

### Native model lists

`Form` 以共享元素 model 遞迴生成 `list[ConfigBase]`。各位置供自己的起始值；省略 list tree 時也會投影原生 defaults 的 module 和 sweep。`to_cfg` 遞迴還原清單，不改 participants 順序。位置的 tree 不直接接受 `Hidden`；可用在該位置的 Template／Slot `set`。同一 module 欄位的各位置必須宣告相同的 hidden 路徑。有顯式 nullable None 的位置不參與該欄比較；全部明填 None 就不加 Hidden 路徑。省略初值不等於顯式 None。不一致報 list 路徑及 indices，共享 model 不採用任一位置的 literal、來源或 bindings。

## Sweep 表示

[`SweepInput`](sweep.py) 是 Range／Center × Expts／Step 四種 tagged 輸入。沒有作者初值時只選 Range + Expts，`start`、`stop` 和 `n` 留空必填。沒有 explicit-list branch。用 `Display(selector=False)` 隱藏模式下拉而保留 active 子欄與 row commands；[Qt 編輯器〈提交輸入〉](../widgets/form/README.md#提交輸入)說明命令如何掛在 Sweep 控件。

普通 select 與明確 command 的換算門檻見 [ADR-0079〈共用 inline 政策〉](../../../../docs/adr/0079-form-field-transitions.md#共用-inline-政策)。座標 command 不求值或驗證 `n` 或 `step`；採樣 command 則要求座標和目前採樣值有效。不參與的原文或缺席狀態保留。整份 sweep 若不含 module selector，可用 logical write 替換，不必先使舊 branch 可換算。

Step 的 model 固定 `start` 和 `step`，用 floor count 計算實際 stop／center／span，整數附近採相對容差 `1e-9`。零跨度配零步長才是單點。非零跨度拒絕零步長、方向錯誤或步長大於跨度，不縮成單點。`preview`／`result` 給有效端點，`to_cfg` 使用此值與原 step，原稿不改。Native `SweepCfg` 仍驗單點與點數一致性。

等比掃描 `LogSweepCfg` 不用 `SweepInput`，是只有 `start`、`stop`、`expts` 的一般子表單，沒有 Center 與 Step。精度與單位只傳給兩個端點。初值可寫 `Range`，端點為 None 時留空必填。

## Log／List 整數清單

以 `Form(Cfg, {"depths": LogPoints(max=128, points=9)})` 為 `list[int]` 欄位選用 Log／List。`LogPoints` 從 `cfg_model` 匯入。[`LogIntegerPoints` 與 `PositiveLogIntegerPoints`](log_points.py) 定義起點、端點、最少點數與四捨五入後去重規則。`include_zero=False` 套用正整數模式。Preview 的 points 是實際點數，原稿保留請求值。

Log→List 帶實際清單，List→Log 填最大值和清單長度，不自動提高點數。用 `select` 切換，來源無效或求值失敗不改原稿；可轉出的普通 invalid 值照樣保留。List 保輸入順序，不重取樣。`to_cfg` 只輸出整數清單，不帶模式。

## Logical 操作

Logical path 只略過 `ModuleSelector` 宣告的 wrapper；這份 metadata 記錄 inline/ref families 與 module/waveform namespace，不持有 env。Logical path 不略過真的名叫 `module` 的欄位，也不重編 list index。從本 package 匯入 `KeyRef`、`ModuleRef`、`ModuleInline`、`ModuleInput`。所有入口都由 `zcu_tools.gui.form_adapter` 匯出，接收固定 env；`Form` 的同名方法另檢查 input 所屬的 model。Agent 工具名稱見 [ADR-0075〈Agent 草稿工具〉](../../../../docs/adr/0075-agent-interface-layers.md#agent-草稿工具)；[路徑與編輯操作的例子](../../../../docs/discussions/2026-12-15-agent-draft-tools.md#路徑與編輯操作)並列 canonical、logical 和持久 Spec 路徑。

| 操作 | 找什麼 |
| --- | --- |
| [`read_logical_field`](_logical.py) | 讀一層欄位、來源和錯誤。Observation 的 `readonly` 表示穿過 ref；宣告唯讀另見 description。可描述缺來源的 ref，但讀其後代要有固定 Spec。 |
| [`logical_paths`、`logical_errors`](_logical.py) | 只翻譯既有 canonical 路徑。可略過 wrapper tag 的葉值，tag 的錯誤仍指向 selector。 |
| [`authored_view`](_logical.py) | 去包裝的原稿 JSON：ref 是 key，inline 含 Spec tag，保留 expression。路徑遇缺值停在缺席處，穿過 ref 則在 key 停下，不把後代錯誤改指祖先。 |
| [`prepare_logical_edits`、`prepare_logical_selection`、`prepare_logical_command`](_logical.py) | 純寫值批次用呼叫開始時的結構解所有不重疊路徑。單次 select 收精確 GUI 選項文字、library key 或可停用欄位的 None；command 用宣告名。 |
| [`prepare_ops`](_draft_ops.py) | 混合 write／select／command 依序準備，每筆看見上一筆結果。生成 selector 及含它的容器不可用普通值替換；ref 後代先轉 inline。拒絕帶 `ops[i]` 和請求路徑，不裝前綴；一般 invalid 值留在候選。`changed` 不表示有效。 |

Caller 在同一 guarded turn 準備與安裝；adapter 不取得控制權或自行發布 state。[ADR-0079〈值寫入與選項切換〉](../../../../docs/adr/0079-form-field-transitions.md#值寫入與選項切換)說明原子安裝與普通 write 的限制。

## Seed diagnostics

[`Form.with_seed_metadata`](form.py) 傳回新 Form，以 canonical typed paths 宣告 FieldMeta。整份替換；同路徑優先於採用範本的 `Template.seed_metadata`。來源公式用 description，校準狀態用 uncalibrated 或 None。Template 只提供自己宣告的 metadata，不沿 Slot 翻找別的範本。

Fresh `default_input` 保存 Expression、Slot 或 Template 的原始 seed、[`SeedSource`](diagnostics.py) 的 `available`／`missing`／`literal` 狀態和本次採用範本的 metadata。保留草稿的 Refresh 由新 factory 選擇 Hidden 與 Expr 的宣告，但轉交原 `seed_sources`、`seed_metadata`、`template_seed_metadata`，不跑 `initial_values` 或重算初值；Reset 才建立新初值。 [`Form.diagnostics`](form.py) 將既有 canonical errors 與目前及 seed 欄位合成 `FieldDiagnostic`，可用於 detached candidate，不重新驗證或抓來源。校準狀態只讀作者 metadata，未知為 None。

## 依賴方向

[`FieldMeta`](../../cfg_model/README.md#cfg_model--共享配置核心) 由生成器投影成 [`Display`](../form/README.md#描述一層欄位)，顯示單位不等於儲存軸單位。`SweepCfg` 的單位與精度傳給座標和 `step`，不傳給 `n`；外層保留軸標示。`RangeCfg`（含 nullable）的精度只傳給 `start` 和 `stop`，不改變原始數值或其他顯示屬性。生成器依 [Core 的 `Display.overlay` 規則](../form/README.md#描述一層欄位)疊加 hidden／sweep 顯示政策。Nullable sweep 的分支 validator 驗投影後的實際座標；None 不跑分支驗證。

`form-adapter-no-host` 禁止生成器匯入 host，C16 禁止 framework 匯入 lab。核心、生成器和前端的分工見 [ADR-0079〈模組分工與可執行依賴規則〉](../../../../docs/adr/0079-form-field-transitions.md#模組分工與可執行依賴規則)。
