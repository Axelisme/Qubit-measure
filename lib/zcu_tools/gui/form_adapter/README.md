# gui/form_adapter — 從輸入型別生成 Form

**讀者：** framework-dev。Adapter 輸入型別與持久 Spec 的表單推導與轉換契約。

本 package 是 GUI 的 Qt-free 前端框架。它把輸入型別與作者寫的起始樹翻譯成 `gui.form` 的 `FormModel`，再把表單結果轉回驗證過的輸入物件。它供 measure、workflows、library 與 writeback 的表單定義共用。Measure 的註冊、protocol 與分頁 Form resource 使用 `Form`，workflows 的手寫 plan 表單使用 `ModuleInputField`。

儀器名稱在 core 用 `cfg_model.DeviceName` 宣告，nullable 用 `DeviceName | None`。這是普通字串加中立標記，不查裝置、不增加 cfg 驗證。生成器將標記投影為 `InputSuggestions`，選項只取表單 Open／Reset 捕捉的 `FormEnv.devices` 名稱，nullable 另列 None。手寫 `FormModel` 使用本 package 的 `DeviceName` alias，自動附加同一建議 provider，不必逐表單寫 options hook。預設下拉保留清單外目前值，欄位右鍵可切換文字輸入。宿主可在目前的 `FormState` 執行 `run_presentation_command(path, "toggle_text", env)`。模式不改 cfg、不保存。

主要生成入口如下：

- `Form(core_cfg, tree, *, fixed_elements=(), field_order=())`：生成 FormModel 子類別、defaults hook、choices、options 與 `to_cfg`。`Form[T_Input].to_cfg` 回傳 T_Input 或 FormErrors。Native validation 保留原路徑與理由。只有生成時保留原欄位名與元素索引的路徑可定位到 Form 欄位；例如轉換後的 sweep 路徑不當成 editor 欄位。輸入型別的 annotations 決定形狀與驗證；樹決定起始值、唯讀屬性、隱藏欄位與 module 預設。Expr 初值欄位在生成的 model 中不帶靜態預設，算不出時保持未填。Range 的端點與點數也沒有數值預設。端點為 None 或 Expr 求值失敗時保持空白必填。樹中明填的端點與點數保留原值。未宣告的掃描只選 Range + Expts，start／stop／n 留空必填。
- `module_form(spec_type)`：為一個具體持久 module 或 waveform Spec class 建 Form。生成的 model 可當 FormState root，也可當 `ModuleInline` 的 module 欄位；host 的選項沿用自己的 `choices(env)`。`to_cfg` 回傳同一個 Spec，child library key 保持字串，不讀 library、asset，也不轉 native cfg。`Form.input_from_spec(spec, env)` 把既有 Spec（library entry 或 writeback proposal）投影成 input；它只接受這類 Form 的同型 Spec。
- `Form(Cfg, tree, initial_values=factory)` 在 `default_input(env)` 呼叫 `model.defaults(env)` 一次，取得宣告 raw 初值，再呼叫 `factory(env, defaults)` 一次。env 是同一個固定 `FormEnv`，defaults 是 `model.defaults(env)` 每次剛建的宣告 raw 初值 dict，尚未求值 expression，傳入前不深複製。Factory 可原地修補 defaults 後回傳它，也可回傳新的完整初值。回傳值使用 public input JSON，不回傳 native cfg 或 FormNode。Owner 深複製回傳資料並整份採用，不與宣告 defaults 合併，再走原 seed、expression、來源與 fixed-element admission。每次 fresh input 的 defaults 與採用的 input 互相隔離。未知 root 欄位報 ValueError，普通無效值保留為 FormState errors；factory 的來源故障原樣傳出。Factory 不改欄位形狀、requiredness、Hidden 或 generated model。此入口只用於 Open／Reset fresh input，不在編輯、preview 或 Run 時重算。
- `FormContext(parameters)`：實驗 `make_form(ctx)` 使用的固定來源查詢。parameters 是捕捉的 DocumentSetCapture，缺來源時為 None。`has(ref)` 接受 library root 或 point module slot，含 `$alias` 前綴。缺 key、未設定或懸空的 slot、缺或未綁 alias 回 False；語法錯誤、其他 alias 解析錯誤與來源故障仍 raise。它不 materialize module、不讀 asset、不 refresh。
- `ModuleValues`：`Form.read_module` 回傳的單一 module 欄位實際值、模式與來源。
- `ModuleInputField(family, *, nullable=False, ref_family=None)`：把具體持久 ModuleSpec class 或其 union 生成為手寫 FormModel 可用的 tagged 欄位。`annotation` 是 runtime Pydantic 型別，`options(env)` 是同一欄位的選項與複製指令。`family` 決定 inline 家族，`ref_family` 只限制 captured ref keys，省略時沿用 family。`nullable` 單獨決定 None，不在 family 再放 None。空、不支援或超出 inline family 的 ref 宣告在建構時拒絕。`to_spec(value)` 接收該欄位的成功 FormState.result 值，ref 回 literal key，inline 回 detached、驗證過的持久 Spec，nullable None 保 None。它保留 child keys、不讀來源或 materialize，屏蔽欄位由 Spec defaults 補回。其他欄位的 generated 值或不合法 Spec 明確拒絕。

Measure 的 `Form[T_Input]` 輸出 adapter 自己的輸入，預設可直接使用實驗 cfg 型別。Adapter 的 `run(inp, *, context)` 負責轉成實際實驗 cfg、呼叫實驗並回傳 `RunRecord(cfg=actual_cfg, result=...)`。Form 不提供 extras 或 lower callback。Host 不另存 Form input 作為分析來源，Save 保存 record 的實驗 cfg，Load 依 spec 還原 record 而不反填 Form。分析與 writeback 只讀 record。

輸入型別若繼承 `FormModel`，生成器保留其 `converters(env)` 宣告，並與生成的 module converters 合併。Hook 只綁定本次固定 env，不重新捕捉來源。宣告 hook 沿用 FormModel 的既有優先順序，在同一路徑覆蓋自身 metadata；未覆蓋的 module converters 仍由生成器提供。生成器不自動繼承其他手寫 hooks 或 validators。

手寫表單在 `options(env)` hook 將 `ModuleInputField.options(env)` 放到欄位路徑，並在 `converters(env)` 的同一路徑宣告 `ModuleInputField.converter(env)`。兩個 hook 使用 host 的同一份固定 capture。宣告不讀來源，也不儲存共享 mutable capture。既有最深 local choices 規則照舊。Python 型別檢查器不能反射 runtime `annotation`，靜態別名可用 `ModuleRef | ModuleInline` 作 nominal value view，nullable 時另含 None。這個 view 只供保存結果與傳給 `to_spec`，不表示 generated `.module` 已是持久 Spec。Workflows 三個 plan 表單共用這個入口，先取持久形式再交既有 core/native factories；校準 policy 仍屬 workflows。

Whole `dict`／`Mapping` 欄位的 `Expr(...)` 在 `Form(...)` 宣告入口以 `TypeError` 拒絕，訊息列出欄位路徑與 mapping 型別。Literal mapping 由 core default、`FormState.write` 或 restore 提供，其中名為 `expr` 的 key 是資料。作者樹不支援整份 Mapping literal seed；scalar Expr 保持原有求值規則。

生成器集中處理兩條翻譯政策，host 與 `gui.form` 使用轉換結果：

- `FieldMeta` 的 label、unit、decimals、description、group、readonly 與 element_label 轉成 `Display`，core 欄位與 module 欄位共用同一個翻譯。`Display` 按明示屬性疊加，外層明示的 False／None 也優先；未指定屬性沿用 alias。生成器用 `Display.overlay` 加上 hidden 或 sweep 政策，保留其餘屬性的未指定狀態。`InputDefault` 等其他 metadata 仍整份覆蓋。唯讀不把欄位改成單值 Literal，原有數值型別與精度保留。Sweep 型別分支上的 annotation validators 也保留於 nullable 欄位，驗證投影後的實際座標；None 不執行該分支驗證。Sweep 的 decimals 與 unit 傳到 start／stop、center／span 與 step float 欄位，不套 n。外層保留 unit 作為軸標示。
- Module `metadata` 不在生成的表單欄位、input 或寫入路徑。Convert to inline、`Slot(copy=True)` 和 `input_from_spec` 都不帶入 metadata。保留 library 引用的 Slot 照常 materialize，包含來源的 metadata。Module 條目編輯器在表單外保留 metadata，見 [session](../session/README.md#結構)。
  範本不能 seed metadata，錯誤指出 template id 與欄位路徑。Readout 的必填通道仍可編輯；Pulse cfg 不保存 `ro_ch`、`mux_*`、`mask` 或 `outsel`。

一般 tagged-model union 也由生成器宣告 converter，不依欄位名選擇行為。Native model branches 遞迴投影其內的 SweepCfg、module 與巢狀 model，並在 to_cfg 還原當前 branch 的 native 值。手寫 FormModel branches 保留作者的輸入宣告與 hooks。None→分支使用目標初值，必填欄位保持未填。不同分支沿 ADR-0079 繼承同名同可編輯型別的 raw，其餘欄位使用目標初值。同分支重選保留 raw，不保存離開分支的草稿。作者的 metadata 或 model hook converter 優先。明確預設 None 的 model union 補入 null，讓初始選單顯示 None。此政策不改 `gui.form` 無 converter 時只切 selection 的契約。

Readout 的可選 classifier 在 Advanced 群組，None、circle、linear、centroid3 共用同一個選單。Pulse readout 與 mux 各 tone 的子欄位都可編輯，module Form 與 writeback draft 使用相同投影。Circle 與 centroid3 的 centers 使用 complex tag；linear angle 顯示 rad，其他 Phase 欄位仍顯示 deg。切換模式時，confusion_matrix 沿同名同可編輯型別規則繼承，形狀不符由目標 model 回報錯誤，不清空原稿。Logical 路徑使用原始索引，例如 `("tones", 1, "classifier")`，不按 picker 的選擇重新編號。

Standalone native waveform 欄位沿用 module 的 ref／inline 投影。選項只列出其 annotation 允許的 WaveformSpec families，materialization 透過固定 capture 解析 library 與 arb asset path。Template 與 Slot 使用同一個 seed 與複製流程，波形本身不需要包成 Pulse。

生成的 `options(env)` 宣告可留空欄位的 None、依持久 Spec family 篩選的 captured library keys，以及每個可編輯 Inline kind。只有結構 tag 的 kind 不列為 Inline。對明確預設為 None 的 nullable module，生成器補入停用值，讓選單顯示 None 而非空白。只允許 None、卻沒有 None 預設的 required 欄位不自動停用。通用 Form 的 static defaults 仍省略 None，不影響 validator 推導值。所有 key input 使用 `{"kind": "ref", "name": key}`，inline 使用 `{"kind": "inline", "module": content}`，可留空時也接受 null。Options 的 value 只帶 key 或所選 kind 的 tag。fields 指向該 kind 的 wrapper 子表單，describe 所選欄位才列 children，不重複固定 tag。Ref 選項不帶 fields，也不顯示 entry 內容。切換由 `_converters.py` 集中處理，依 [ADR-0079](../../../../docs/adr/0079-form-field-transitions.md#共用-inline-政策) 共用同名同型別的 raw 繼承。

新型別的每個欄位若在舊型別有同名且相同的可編輯 Form 型別，就沿用原始輸入；否則用目標初值。比較沿生成器去除 QickParam 的規則，不依 raw 值的 Python 型別或有效性判斷。各次生成的同一持久 model 視為同型，巢狀逐層套用。Waveform 與 Pulse、PulseReadout、MuxReadout、各 Reset 都用這條規則。Expression、缺席與 invalid 值原樣保留，超出目標限制由一般驗證報錯，不求值或修正。同型 ref→inline 與 inline→inline 保留全部可編輯欄位，ref 讀固定 Spec，inline 不重新讀來源。Gauss 切 FlatTop 保留 length，raise_waveform 用初值，不把舊 waveform 包進去。Pulse 切 PulseReadout 保留 freq／gain／waveform，但 ch 與 gen_ch 不同名，不搬移。Core 不加入 domain 規則或補 defaults，converter 提供完整目標 input。

只有 key 選項帶 `to_inline` 指令，label 是 Convert to inline。Inline 選項不宣告這個選單動作。`Form.prepare_command` 與 `Form.prepare_logical_command` 在 owner 入口判斷 selector；已 inline 時回 changed=False，保留完整草稿，host 不安裝也不發通知。`FormState.run_command` 執行 ref 選項的指令時，用固定 FormEnv 的 library 複製持久 Spec，保留 child key、丟棄屏蔽欄位，以一次原子安裝提交快照。來源失敗不改 input。明確複製使用 owner 的 `to_inline` 指令或 `Form.prepare_inline_copy`，普通 defaults 只建 fresh 範本／型別初值，不提供隱含複製。作者在 `make_form(ctx)` 用 `ctx.has(path)` 明確選擇 Slot 或 Template。可解析但 family 不相容的 Slot 仍報錯。

持久 Spec 與範本 seed 路徑仍使用原欄位名稱，不含 wrapper。生成器在 input 邊界加入 wrapper，`to_cfg` 去掉 wrapper，保留 child key 字串。Nested ref 使用本 package 的 `KeyRef`，不限制 choices，也不新增 captured source 檢查。Core module ref 仍使用 `ModuleRef` 並檢查固定 library。兩種 ref 的 name 都只接受 literal key，不求 Expr。

`readout/pulse` 直接編輯平鋪的 generator 與 ADC 欄位。`gen_ch` 與 `ro_ch` 必填且可編輯；一般 Pulse 沒有 `ro_ch`。單一 `freq` 同時供兩者使用，不從其他欄位推導通道或補值。Waveform 仍可保留 child library key。

`readout/mux` 沿用 module 的 ref／inline 與 Convert to inline。Scalar 欄位分別編輯，tones 使用一般 model-list 的 indexed editing，每筆 tone 的 freq、gain、phase、ro_ch 與 label 都是獨立欄位。它沒有 waveform 或逐 tone 引用。生成器不推導 mux group 或 resonator 校準初值。

`gate/cz` 的兩支 pulse 是 inline model，不提供 pulse key 選擇。若 `Slot("$coupler.module.cz")` 引用 library gate，先對 gate 執行 Convert to inline，再編輯各支 pulse。編輯只改表單草稿，不改 library。各 pulse 的 waveform 仍可選 key 或 inline。

Core-cfg 表單可用 `field_order=("participants", "tones", ...)` 把指定頂層欄位放在前面。未列欄位維持原相對順序，nested model 不變。空 tuple 沿用原序，tree 的寫入順序不控制畫面。未知或重複欄位在建構時以 ValueError 拒絕。持久 Spec 的非空 field_order 也以 ValueError 拒絕，保留繼承的欄位順序與 validators。

`Template.set`／`Slot.set` 的 model-list seed 使用原 Spec 欄位名，例如 `set={"tones": [{"freq": Expr("6000 + 2"), "gain": 0.1, "ro_ch": 0}]}`。生成器先按原 Spec 補各位置的結構預設，再以共享元素宣告保留 expression 的 requiredness 與原 schema 驗證。某位置的 expression 算不出時留空，不使用該欄位的靜態預設；其他位置仍有自己的初值。未知元素欄位在建立 input 時以含 list index 的路徑報錯。實驗自行提供清單，生成器不推導來源關係或通道。

`Slot(copy=True).set` 的 dotted Spec 路徑若穿過 captured child key，生成器只把路徑上的 child Spec 複製成 inline，再套用覆寫。未涉及的 child key 與來源保持不變，既有 input 不隨後續來源更新重填。查詢不 materialize 或讀 asset；缺 child、錯 family 與來源故障直接回報，None 覆寫沿用必填空白語意。

Template／Slot 節點在 host 呼叫 `Form.bind_templates(catalog, adapter=...)` 後才解析。Measure 在 Open／Reset 捕捉來源，呼叫 adapter 的 `make_form(ctx)`，再綁定 Registry 的範本目錄。註冊與 reload 不呼叫 factory，也不預檢範本。範本目錄的格式在 `cfg_model`，真實範本表在 `zcu_lab`。
通用佔位符只使用呼叫端明填的 `Template.bindings`，例如 `bindings={"qubit": "$qubit1"}`。
FormEnv 只提供來源，不提供模板綁定預設值。
綁定 catalog 時保留語法、family 與 seed 路徑檢查，真正建立 input 時才展開佔位符並拒絕缺 binding。

Spec Form 的 `template_input(Template(id), catalog, env)` 直接建立範本的 fresh input，不需先 bind。它沿用 Expr 初值與宣告唯讀規則。缺 Slot 來源時，required 欄位留空並標 Invalid，nullable 且預設 None 的欄位停用且有效。Nested Slot 解析成 child key 或留空。已綁定 Slot 保留 child library key，`to_cfg` 回持久 Spec，不展開 native cfg。Core cfg Form 拒絕這個入口。

各範本保留自己的 input projection／model，承載非 lock 初值、Expr requiredness 與 branch ancestry，不在其中生成單值 Literal 來實作 lock。範本初值、依 branch ancestry 的 inline 切換初值與 `input.model.default_input(env)` 重算維持既有行為，不改用通用 defaults。用回傳 input 建新 `FormState`，換範本則建新 state。範本目錄與 captured sources 不因這項操作改變。

Module、seed、Display 與 annotation 翻譯放在私有模組 `_modules.py`、`_seeds.py`、`_display.py`、`_types.py`。`_sections.py` 集中遞迴 model 生成、defaults 與 native 值投影；`form.py` 提供公開 Form 操作，`module_input.py` 提供手寫欄位入口。

唯讀欄位以初值與 `Display(readonly=True)` 或 `FieldMeta(readonly=True)` 表示，不使用 `Locked`、`Slot.lock` 或 `Template.lock`。限制只作用於被宣告欄位的子樹。還原保留唯讀欄位的存檔值，不從宣告重算。

Module 子欄位唯讀不移除 library key 選項。Module 節點本身標唯讀則固定整個 module 子樹，包含 ref／inline 選擇與所有子欄位，不論初值是 ref 或 inline。不另設 selector-only 宣告，也不自動強制 inline。

只為組實驗 cfg 存在的固定值不進 Form 或實驗 cfg 型別，由實驗的 `run()` 補齊。供驗證、analysis 或 writeback 使用的固定輸入仍可保留為唯讀欄位。具體分類由 [ADR-0073](../../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值) 定義。

## Hidden 填入值

`Hidden(value)` 隱藏欄位並提供明確的 literal。沒有 core default 的必填欄位也可使用，
但填入值仍受 core／Spec 的型別、範圍與交叉欄位驗證。普通 core tree 在 `to_cfg` 供值；
module 的 generated input 使用該 literal 作為隱藏欄位的初值與 default，不新增 readonly。
`Hidden()` 不帶值時保留普通 core 欄位的省略語意，由 core default 還原；必填且無 default 時
在 Form 建構報錯。Module seed 必須明填值，`Hidden(None)` 表示 literal None，不是省略。

實驗 form 在自己的 `Template.set`／`Slot.set` 以 dotted Spec 路徑標出 Run 會覆寫的欄位，
例如 `Template("readout", bindings={"resonator": "$resonator"}, set={"freq": Hidden(0.0)})`。
巢狀 waveform 路徑寫
`"waveform.length"`，不含 generated input 的 `module` wrapper。Slot 的 `set` 仍只作用於
`copy=True` 的 inline 初值；未複製的 ref 仍使用固定 library 的完整有效值，不改 library。
Inline 選項共用該欄位的隱藏政策。真正 user-owned 欄位照常顯示與驗證。

生成器不推導來源，不新增 sweep→module 關係或另一份 hidden_paths 表。Run 照原樣覆寫，
core input 型別不變。只有經 Run 確認會覆寫的欄位才能這樣宣告，不能以隱藏規避無效設定。
Bath reset phase 維持可編輯。決策見 [ADR-0073](../../../../docs/adr/0073-measure-form-derivation.md#form-的形狀與初值)。

## 固定元素宣告

`FixedElements(list_path, name_field, participants_path)` 指定 root-relative typed paths 與元素的 str 名稱欄位。手寫表單繼承 `FixedElementsForm`，以 `fixed_elements` tuple 列出宣告；生成器接受 `Form(..., fixed_elements=(... ,))`。Fresh `default_input` 先呼叫 Core，再檢查宣告與捕捉名稱唯一性。重名錯誤列出名稱及原始 indices。這個共用能力集中名稱與 participants 政策，Core、widgets 和各 host 使用同一份政策。

`FixedElements(list_path)` 省略 name 與 participants，使用固定槽位模式。它只固定目前 active inline 清單的長度，label 與其他欄位都可編輯。相同長度的值交換不被拒絕，因此它不保證 component 身份，也不提供 ElementIdentity。宣告可穿過 nested ref／inline 的 canonical typed path，例如 `("modules", "readout", "module", "tones")`。合法 ref／inline 切換仍可進行，新 active 清單建立新的長度邊界。增刪或把 active 清單改成非 list 以 FormInputRejected 原子拒絕，還原與 Reset 不受這項 mutation 檢查。

`FixedElements.identify(data, path)` 依同份 input 的完整原始 index 回傳 `ElementIdentity`，不讀 participants。Logical field observation 同時攜帶該 identity，供 Run capture 保留當次名稱；巢狀固定 list 使用最深的宣告。

普通 mutation 比較目前與候選的有序 raw 名稱，增刪、重排或改名以 `FormInputRejected` 原子拒絕。元素的一般 invalid 值仍可保存。Participants 在一般 Pydantic 驗證檢查非空、無重複且原始索引合法。Bool 與字串不能作 index。錯誤保留欄位與輸入位置，順序不變。Nullable 元素欄位保留明填 None，包含普通 model、module 與 sweep。非 None 值照常驗證。實驗自行在 Open／Reset 選定 participants，再初始化各 tone；native cfg validator 決定哪些值必填。一般 participants 編輯不改 tone 值，readout 身分始終必填。還原不比新 capture，存檔 list 成為普通 mutation 的邊界；Reset 才建 fresh input。

宣告者另外提供 `Display(element_label=name_field)` 作 picker label，名稱欄位的 `Display(readonly=True)` 則由 Form core 強制唯讀。同值寫入通過，不同值拒絕；父層或批次寫入不能繞過唯讀名稱。名稱若不接受 expression，可用既有 `InputPolicy(expression=False)` 明訂 literal input。

`Form.read_elements(input, path, env)` 與 tab resource 的 `read_elements(path)` 接受 authored model list 的 logical path。
一次 preview 回傳所有原始位置，即使沒有參與量測。名稱取自 FixedElements 宣告或 description label。
Authored input 保留原樣，row、selection、preview 與 error 路徑使用 logical paths。
可選的 `fields=(("drive", "gain"), ("sweep", "start"))` 指定元素相對 logical paths。
Owner 在同一份 input/env 依請求順序回傳 fields，包含宣告的 FixedElements identity。
Aggregate 不展開 ref 內的清單。個別欄位可讀固定 Spec，明確 materialization 使用 `Form.read_module`。
讀取不觸發 converter、capture 或 UI focus。Unknown path 拒絕，invalid leaf 保留 value_status 與定向 errors。

### Native model lists

`Form` 遞迴生成 `list[ConfigBase]` 的元素 model。起始樹的 list 按位置提供初值，scalar list 也可直接提供初值。省略 list tree 時，生成器把 native defaults 中的 module 與 sweep 投影成可編輯輸入。`to_cfg` 遞迴還原 native model list，不改 participants 順序。

所有位置共用元素宣告，各位置可提供不同的唯讀初值。位置 tree 直接放 `Hidden` 仍在建立 Form 時拒絕。
位置的 `Template.set`／`Slot.set` 可用 `Hidden(value)`。同一 module 欄位的所有非 None 位置必須宣告相同的 Hidden Spec 路徑，
`bind_templates` 把作者宣告的隱藏政策套到共享元素 model，不讀取 capture。路徑不同時，錯誤列出 list 路徑與不一致的 indices。
明示為 None 的 nullable module 不宣告 Hidden 政策，不參與該 module 的比較，也不免除同位置其他 module 的比較。
全為 None 時沒有額外隱藏路徑。省略初值或非 nullable module 的 None 仍照原規則比較。
共享 model 只取得隱藏路徑，不取得第一個位置的值、來源、bindings 或其他 defaults。
各位置仍從自己的 Template／Slot 建 input，Hidden literal 也各自保留。Native 欄位用 `FieldMeta(readonly=True)` 宣告 Form core 的唯讀限制，用 `FieldMeta(element_label="name")` 提供 picker label，不需 import GUI metadata。

```python
from typing import Annotated
from zcu_tools.cfg_model import ConfigBase, FieldMeta, PulseCfg, Range, Slot
from zcu_tools.gui.form_adapter import FixedElements, Form
from zcu_tools.program.v2.sweep import SweepCfg

class Tone(ConfigBase):
    name: Annotated[str, FieldMeta(readonly=True)]
    drive: PulseCfg
    sweep: SweepCfg

class Group(ConfigBase):
    tones: Annotated[list[Tone], FieldMeta(element_label="name")]
    participants: list[int]

form = Form(Group, {
    "tones": [{"name": "Q1", "drive": Slot("Q1.pulses.drive"),
               "sweep": Range(4000, 4100, expts=3)}],
    "participants": [0],
}, fixed_elements=(FixedElements(("tones",), "name", ("participants",)),))
# form.default_input(env) uses the caller's fixed capture containing the slot.
```

## Sweep 表示

SweepCfg 生成 Range／Center × Expts／Step 四個 tagged branches，各自只保存 active 座標與 n 或 step。未指定初值的 fresh input 只選 Range + Expts，raw 為 `{"kind": "linrange"}`；start／stop／n 空白且必填。Range 的 None 端點與求值失敗的 Expr 初始端點保持未填且必填，缺少 input key 也不補 0／1。`gui.form_adapter.sweep` 擁有四種數值 model 與換算。指令掛在 sweep row，以共用 Form 的 readonly snapshot、局部 evaluate 與原子安裝執行，不由葉欄位修改 parent。Step 的有效端點與 floor count 由這些 model 的驗證產生，`to_cfg` 使用這份結果與原 step，不另算步長或截短。既有 SweepCfg 仍驗證單點與點數一致性。Memento 保存 FormInput，因此模式與新 expression 不依賴 Qt view，read／preview／result 不暗改原稿。

描述中的 `options` 列出分支，不代表畫面有下拉選單。[`SweepInput`](sweep.py) 使用 `Display(selector=False)` 隱藏模式下拉，但保留分支描述與 active 子欄。轉寫畫面時，記下 active 子欄及可用的右鍵 commands，不把 `options` 當成選單。呈現規則見 [Form draft view](../widgets/form/README.md#guiwidgetsform--form-draft-view)；在 [`_view.py`](../widgets/form/_view.py) 搜尋 `field.selector` 可找到下拉的判斷。

普通 select 在必要欄位都是有效直接數值時，重用座標與採樣 command 的換算。例如 `{"kind": "linrange", "start": 10, "stop": 14, "n": 3}` 選成 center 後，raw 是 `{"kind": "center", "center": 12, "span": 4, "n": 3}`。選成 center_step 則帶入 center=12、span=4、step=2。此例再切回 linrange，start／stop／n 回到 10／14／3。Step→Expts 沿用 floor count 與有效端點規則。

若任一必要值是 expression、缺席或 invalid，或換算失敗，整次切換退回同名同型別 raw 繼承，不安裝部分換算，也不報換算錯誤。例如 start 是 `{"expr": "10"}` 時，選成 center 只繼承 n，center／span 留空必填。未參與換算的欄位仍保留原文，例如只切換座標時的 n expression。這條 select 規則也適用於 indexed list 內的 sweep 與手寫 `SweepInput`，不改一般 tagged-model union 的切換。

完整的 sweep container logical edit 可以一次安裝 Range + Expts，不必讓舊 Center draft 可換算。Recipe 的完整 set_sweep 使用這條路徑；部分編輯仍只接受目前 active paths。

Step 驗證保留 start 與 step，以 floor count 投影實際 stop／center／span。接近整數的商使用 1e-9 相對容差，不普遍 round。步長大於非零區間、零步長或方向錯誤保留錯誤草稿，不能縮成單點。Input 保存原稿，preview／result 提供有效端點，不回寫 input。不提供 explicit-list 分支。

座標 command 不要求 n／step 有效，採樣 command 要求座標與目前採樣值有效。換算只在成功時將參與 expression 改為 direct 值；未參與 input 保留原文與缺席狀態。缺值、expression 求值失敗或換算失敗不安裝部分結果。手寫表單可使用同一個 `SweepInput`。沒有宣告 default 或 default_factory 的欄位，透過 `InputDefault` metadata 只選 Range + Expts，與未指定起始樹的生成 sweep 相同。四個 branch 的座標與採樣值都沒有數值預設。明確初值、default_factory 與 authored input 保持原值。Annotation 只接受部分分支時，description 與 execution 不提供其他分支的 command。

## Log／List 整數清單

`Form(Cfg, {"depths": LogPoints(max=128, points=9)})` 為 `list[int]` 欄位選用 Log／List 輸入。`LogPoints` 從 `cfg_model` 匯入。未標記的 list 與 SweepCfg 不變。

Log 產生 0 加 `geomspace(1, max, points-1)`，末點固定為 max，再四捨五入、排序並去重。points 包含 0，至少為 2。兩點產生 [0, max]。去重後 preview 的 points 是實際點數，原稿保留請求值，Editor 顯示 Effective 值。max=0 只有 [0]，請求點數仍至少為 2。單元素 List 切到 Log 時，回填的 points=1 保持為 invalid draft，不自動增加點數。

`LogPoints(..., include_zero=False)` 選用正值政策。Log 的 max 至少為 1；max>1 時 points 至少為 2，max=1 時 points 至少為 1。它產生 `geomspace(1, max, points)` 並四捨五入去重，首尾固定為 1 與 max；max=1 得到 `[1]`。List 同樣只接受正整數，保留輸入順序與單點。`PositiveLogIntegerPoints(max=..., points=...).values` 提供相同產生政策給 recipe 等前端 caller，不各自重算。

Log→List 帶入實際清單，List→Log 回填最大值與清單長度。切換經 `FormState.select(path, {"kind": "list"}, env)` 或 `{"kind": "log"}`，使用共用 converter 與原子安裝；無效來源或 expression 失敗不改草稿。List 的 `values` 是非空非負整數清單，不重新取樣，額外實驗限制由 core 驗證。`to_cfg` 只輸出整數清單，不保存輸入模式。

## Logical 操作

`KeyRef`、`ModuleRef`、`ModuleInline` 與 `ModuleInput` 從本 package import。`KeyRef.name` 以通用 `InputPolicy` 宣告 literal input。它不要求 captured key 存在，持久 Spec 保存 child key 的政策不變。`ModuleRef.check_sources` 承接 core module 的 captured source admission。

生成器在 core cfg、Spec 與手寫 `ModuleInputField.annotation` 附上 `ModuleSelector` metadata。它記錄 wrapper 名稱、inline/ref families 與 module/waveform namespace，沒有 env 或 mutable state。Logical paths 只略過這些生成 wrapper，真實名為 `module` 的欄位保留。Canonical Form/widget paths 與持久 JSON 不變。

從 `zcu_tools.gui.form_adapter` 匯入下列函式。每個函式接受任何 `FormInput`，包括手寫 `FormModel` 的 input，並使用宿主提供的固定 `FormEnv`。`Form` 的同名方法保留原本的 model 檢查與行為，並委派給這些函式。

- `read_logical_field(input, path, env)` 回傳一層描述、直接子欄位、canonical authored input、普通值及其狀態、錯誤、selector 與來源。`LogicalFieldObservation.readonly` 只表示路徑穿過 ref；宣告唯讀另見欄位描述。讀 ref 後代只使用 captured Spec，不轉 native cfg、不載 asset samples。Ref 本身缺來源時仍可描述；讀其後代或複製缺來源的 ref 時拒絕，不補 defaults。
- `logical_paths(input, entries, env)` 與 `logical_errors(input, errors, env)` 翻譯已有 canonical 路徑，保留真實同名欄位及原始清單索引，不求值或新增診斷。
- `prepare_logical_edits` 一次準備一批不重疊的 `LogicalEdit`，所有路徑都按呼叫開始時的結構解析。`prepare_logical_selection` 接受精確 GUI 選項文字、可用 library key 或可停用欄位的 `None`。Select 沿用 GUI 的 converter 契約；手寫 tagged union 要切換 active branch 時必須宣告 converter。`prepare_logical_command` 執行欄位宣告的指令，例如 `to_inline` 複製 captured Spec 並保留 child keys。已 inline 時，`to_inline` 不改 input。
- `prepare_ops(input, ops, env)` 依序套用 `LogicalEdit(path, value)`、`LogicalSelection(path, select)` 或 `LogicalCommand(path, command)`。每筆看到前一筆留下的結構。分支選擇欄位必須用 select 或 command；ref 後代必須先將祖先轉成 inline。路徑、結構、來源或 guard 拒絕會帶 `ops[i]` 和請求路徑，原稿不變。一般無效值留在候選中。`changed` 表示候選有變更，不表示有效。
- `authored_view(input, env)` 回傳去掉生成包裝層的 authored JSON。Ref 是 library key 字串；inline 是包括 `type`／`style` tag 的 authored Spec 內容。表達式、complex tag、掃描與清單原樣保留。沿 logical value 或 error 的路徑可找到 authored 值；缺值停在第一個缺席的欄位或索引，ref 後代停在 key 字串。無法索引的錯誤不折到祖先。

候選保留原 input 的 model、requiredness 與唯讀宣告。Adapter 不取得 host 控制權，也不安裝或發布 state。Host 在同一 guarded turn 以目前 input 與 env prepare，再安裝候選。

## Seed diagnostics

`Template.seed_metadata` 與 `Form.with_seed_metadata` 使用相同的 root-relative canonical paths。樹中採用的 Template 只貢獻自身的 metadata，不沿 nested Slot 查詢其他範本。顯式 Form metadata 在同一路徑優先。

`Form.with_seed_metadata(mapping)` 回傳帶逐位置 metadata 的新 Form，原 Form 不變。Mapping 以 canonical typed paths 指向 FieldMeta，來源公式使用 description，calibration 接受 uncalibrated／None。後一次呼叫取代整份 mapping。只有實際產生推導初值的 Form 需要這項宣告，不將動態 seed 的校準狀態綁到 core 靜態欄位。

`default_input` 保存一次 raw seed 宣告及其求值結果。`seed_sources` 是唯讀 path mapping，保存 expression、slot 或 template 來源與 missing／available／literal 狀態。`template_seed_metadata` 是同次 Open／Reset 實際採用範本的唯讀 FieldMeta mapping。保留 input 的 host 在 Refresh 用新 capture 呼叫 `make_form(ctx)` 並綁定範本，Hidden 與 Expr requiredness 由 factory 明確選出的分支決定。Host 不求初值、不呼叫 `initial_values`，也不重算 seed 快照，而是轉交 `seed_sources`、`seed_metadata` 與 `template_seed_metadata` 三份公開 mapping；Reset 才重算來源與範本快照。`Form.diagnostics(input, env, errors)` 把 caller 提供的 canonical errors 與全部目前／seed 欄位合併成 FieldDiagnostic。它不重新驗證或 lower cfg，也不呼叫 defaults 或 capture。欄位的 message 可為 None，name／index 來自同一 input 的 model-list description。Uncalibrated 只讀作者 metadata，未知為 None。Candidate preflight 可交同一 Form 的 detached input 與驗證 errors 使用這個入口。

## 依賴方向

本 package 依賴 `cfg_model`、`program`、`resources`、`gui.form` 與 `gui.session.parameters`。Host、widgets、remote、experiment、MCP、Qt 與 lab 組合位於上層；`.importlinter` 的 `form-adapter-no-host` contract 與 C16 檢查依賴方向。

`gui.form` 提供通用 Pydantic 輸入核心。本 package 擁有 core cfg 推導與 module materialization。

Adapter 將 [`FieldMeta`](../../cfg_model/README.md#cfg_model--共享配置核心) 投影成 `Display`。
`Display.unit` 是表單顯示提示，不是磁碟軸單位。
[Qt FormEditor](../widgets/form/README.md#guiwidgetsform--form-draft-view) 用 Form description 呈現欄位。
[MCP workflow](../../mcp/measure/README.md#workflow-tools) 序列化指定路徑的一層 Form description，不展開整棵表單。

設計背景見 [ADR-0073 measure 表單推導](../../../../docs/adr/0073-measure-form-derivation.md) 與 [`gui/form` README](../form/README.md)。

Readout 的跨 owner 契約見 [ADR-0074](../../../../docs/adr/0074-flat-readout-module.md)。
