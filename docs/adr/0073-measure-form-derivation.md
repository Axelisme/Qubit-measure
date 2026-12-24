---
status: accepted
---

# 0073 — Measure 表單的推導與初值

## 結論

實驗作者以型別宣告 Form 的形狀，用 Python 宣告初值。生成器讀輸入型別，不必再維護一份形狀相同的 builder；它也不替各實驗決定初值。欄位切換、命令作用範圍及草稿還原由 [ADR-0079](0079-form-field-transitions.md#值寫入與選項切換) 規定。

### Adapter 是黑箱

框架用 adapter 的 `make_form(ctx)` 建表，把驗證過的輸出原樣交回該 adapter 的 `run`，不再檢查具體型別或重驗。Form 可以用實驗 cfg，也可以用另一個輸入型別。轉成實驗 cfg 屬於每個 adapter 自己的 `run`，框架不能假定 adapter 內部的 Experiment。RunRecord 帶實驗實際使用的 cfg 和結果，不用表單輸入代替。Load 不反向轉成表單輸入，分析與寫回讀歷史 record，不從當下 Form 補值。分析所需的執行資料由 adapter 放在實驗 cfg，或由實驗放在結果。前端保存與 record 的其餘分工見 [ADR-0069〈核心與前端〉](0069-experiment-core-and-frontends.md#核心與前端)。

**依據。** 使用者 2026-10-14 確認 [adapter 對框架是黑箱](../discussions/2026-10-13-measure-form-redesign.md)，2026-10-24 裁定每個 adapter 明寫轉接，不直接曝露實驗的 bound run。

### 一個實驗的檔案分工

`core.py` 宣告 cfg 和前端中立的 `FieldMeta`，也擁有實驗的 run 及 analyze。Qt-free 的 `form.py` 宣告 `make_form`，決定初值、來源和前端特有的形狀。`gui.py` 組裝 adapter。前端決定控件和版面；中立欄位說明不改 cfg 的序列化。

**依據。** 使用者 2026-10-12、10-13 裁定 [把中立欄位說明放 core，表單寫成同一實驗內的 form.py](../discussions/2026-10-13-measure-form-redesign.md)。作者以整個實驗為單位維護，欄位說明可以跟型別一起改，不需要專用資料檔解析器。

### Form 的形狀與初值

`gui.form_adapter` 用 Pydantic 輸入型別與作者的 tree 推導表單及輸出轉換。作者可用 initial-values factory 表達條件或聚合邏輯；factory 接收尚未求值的宣告初值，回傳的完整樹就是起始輸入，不再合併一份 defaults。作者選擇來源和初值，生成器負責求值和驗證，widget 不重做。見 [Form adapter 的 factory 契約](../../lib/zcu_tools/gui/form_adapter/README.md#選擇入口)與 [Seed diagnostics](../../lib/zcu_tools/gui/form_adapter/README.md#seed-diagnostics)。

`Slot` 讀固定 capture；`Template` 從注入的持久範本建 inline。缺來源時，是否改用 Template 由 lab 的 helper 或 Python 分支決定，不讓生成器猜 fallback；來源存在但 family 不相容仍報錯。One-tone 的實際選擇見 [one-tone README](../../zcu_lab/v2/onetone/README.md)，不是所有實驗都用同一 Slot。

只為組裝執行所需的常數不進 Form。Adapter 可在交給 core 前組裝 cfg；只在實驗執行內部使用的固定值由 core 的 `run` 補，例如不在實驗 cfg 宣告固定的採集次數。輸入型別中必填而 Run 後來會覆寫的欄位，作者須宣告 `Hidden` 並填合法值；不從同名欄位或 sweep 推論。需要顯示的執行或分析欄位可依需要宣告可編輯或唯讀。必須由作者推導、不讓操作者更改的執行索引亦可用 `Hidden`，例如 [two-qubit 的 tone 位置](../../zcu_lab/v2/support/measure/README.md#mux-綁定驗證)。見 [Hidden 填入值](../../lib/zcu_tools/gui/form_adapter/README.md#hidden-填入值)及 [ADR-0079 的子樹唯讀](0079-form-field-transitions.md#宣告唯讀與子樹)。

**依據。** 使用者 2026-10-19、10-20 裁定組裝用固定值不曝露，建議對 Run 覆寫欄位填合法佔位或標記路徑；`Hidden` 是 agent 的實作選擇。使用者 2026-11-01 裁定作者以 helper 避免重複來源名稱；2026-11-02 裁定 factory 接收宣告初值並採用完整回傳樹。使用者 2026-11-18 檢視推導、Hidden 與呈現設計，只把 agent 的選擇當作建議，不視為裁定。使用者 2026-11-21 追認 advisor 讓 LogPoints 沿用 Range 的樹上初值接縫及提供正值分支的代裁。現行只做整數，有實驗需要浮點對數掃描時，再連同 core 的清單掃描設計。局部做法見 [Log／List 整數清單](../../lib/zcu_tools/gui/form_adapter/README.md#loglist-整數清單)。

#### 表單預設引用 library，只在改了 Run 不覆寫的欄位時複製

`Slot` 預設保留 library 引用。只有表單改了 Run 不會覆寫的欄位才在 Open／Reset 複製，並在程式旁寫理由。遮住會被覆寫的值不需要複製；需要試調時先用 Convert to inline。這樣使用相同校準的實驗不會因表單填了一個執行時不用的值就各持有一份副本。

**依據。** 使用者 2026-11-23 裁定[查修無理由的複製](../discussions/2026-11-23-form-ref-not-copy.md)，11-24 裁定該次比較的 CZ 表單全部使用引用。CZ gate 本身的 slot 與共同載波見 [ADR-0072〈Library key 與 module slot〉](0072-module-boundaries.md#library-key-與-module-slot)。

#### 掃描初值的點數

等距 Range 每軸的初值至少 31 點；以參考值為中心的掃描用奇數，讓網格取到中心。單邊 ramp 也適用 31 點下限，但不要求奇數。實機與模擬共用初值。只管初值，Form 不拒絕操作者輸入偶數或較少的點，也不改已存 cfg 或開著的 tab。待填的單點佔位，例如 `Range(0, 0, expts=1)`，不改。Protocol 決定的離散序列和待填的單點佔位不適用。

**依據。** 使用者 2026-11-23 裁定[掃描初值至少 31 點、用奇數](../discussions/2026-11-23-scan-defaults-min-31-odd.md)。

### 捕捉來源與使用時驗證

Registry 註冊時只查 adapter 契約，不執行 `make_form`、不預檢範本。Tab resource 捕捉來源、建 Form 並綁定 Registry 注入的範本，才可檢查該次所需的來源。Factory 借用 `FormContext.parameters` 的固定唯讀文件投影，或用 `ctx.has(ref)` 查引用是否存在，不查 live session。要在表單顯示裝置讀值時，讀同一次捕捉的 `FormContext.devices`。Open、Refresh 與 Reset 的責任分界見 [ADR-0065](0065-cfg-editing.md#固定來源與-form-library-key)。

只有從檔案開歷史 tab 時隔離 `make_form` 失敗，讓結果仍可 Load，不造一份替代表單。一般新建 tab、Reset、範本綁定或 defaults 的錯誤照常傳出。Reset 無 Form 的 tab 失敗時也更新顯示原因，不吞掉例外；成功才安裝 Form。具體顯示與重新建立見 [Measure README〈Sources and workflow〉](../../lib/zcu_tools/gui/app/measure/README.md#sources-and-workflow)。

**依據。** 使用者 2026-10-24 裁定，歷史資料的可讀性不應依附現行 Form factory，但不擴大錯誤隔離的範圍。

### 持久範本目錄

`cfg_model.TemplateDef` 宣告 Spec 及初值；`zcu_lab.templates` 持有目錄，由組合根注入 Registry。實驗 Form、Library 新建與 reload candidate 用這個目錄。模板名稱替換由呼叫端明填，不由 Session 或 startup 設隱含綁定；模板替換和 alias 求值是兩步。出現第二個需要依 `ctx` 選來源的範本時，再評估是否採函式型範本。

**依據。** 使用者 2026-10-14 選擇目前只用資料型範本，2026-10-20 裁定模板和 startup alias 各自宣告。依使用者 2026-11-21 採簡單做法的原則，designer 代裁：有需要讀 seeds 的 factory 由 lab 組裝點綁注入目錄，不 import 全域目錄；使用者未覆核該接線選擇。讀 seeds 的 factory 數量是重評目錄是否放進 `FormContext` 的條件，與是否要函式型範本分開。當時的依賴和重評門檻見 [readout 時序預設的討論](../discussions/2026-11-21-readout-timing-defaults.md)。

### Core 使用具名裝置欄位

Core 用 cfg 的具名裝置欄位取 driver，不認得 alias 或 session。Form 在建立初值時從捕捉的元件欄位取可覆寫的 direct 名稱，不假設某個裝置角色。不會因為後來改了全域 alias 就改名；缺必需來源時留空報錯，不猜裝置。運行時的裝置與 cfg 邊界見 [ADR-0069〈顯式 cfg 與裝置環境〉](0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境)；lab 的裝置初值與歷史記錄分別見 Measure 作者指南[〈Form 與固定來源〉](../../zcu_lab/v2/measure-authoring.md#form-與固定來源)和[〈Record policy〉](../../zcu_lab/v2/measure-authoring.md#record-policy)。

**依據。** 使用者 2026-10-12、10-23 裁定 [core 不認得前端，Form 的裝置名由元件推導並填 direct 值](../discussions/2026-10-13-measure-form-redesign.md)。

### Owner 與驗證邊界

同類初值可由 lab helper 共用，各實驗仍宣告自己的倍率及輸入。通用生成器不包含實驗的校準政策或實驗順序。[Measure 作者指南的校準初值政策](../../zcu_lab/v2/measure-authoring.md#校準初值政策)說明缺值、無效值、來源故障和各實驗共用的來源。框架用 synthetic adapter 驗通用接縫；實驗用真實 Registry、reload 和必要的 Open／Reset 驗接線。離線 Invalid 不算 cfg 有效；不要求每個實驗長期維護舊表單與新生成表單的 parity、Run 或分析測試。使用者 2026-10-17 確認[初值與驗證邊界](../discussions/2026-10-17-measure-form-initial-values-and-sweep-mode.md)。

依賴由 [`.importlinter`](../../.importlinter) C11 限制 `cfg_model` 只依賴中立基礎，`form-adapter-no-host` 阻止生成器依賴 GUI host，C15 阻止實驗 core 依賴 GUI，C16 阻止框架反向依賴 lab。

### 自動推導點到為止

一般實驗用固定的簡單公式，不為了讓個別 point 能 Run 而增加來源或板子分支。可先算 direct 值，也可填 expression；如果會超出不依板子的固定範圍，填數值時先截斷，寫 expression 時用 `min` 或 `max` 截斷。依輸入變動的限制交既有驗證，不再 clamp。這是慣例，不禁止作者為具體需求偵測環境；採特殊邏輯時在 guide 說明。

**依據。** 使用者 2026-11-21 覆核慣例的措辭，保留具體需求的例外，見[板子限制討論](../discussions/2026-11-21-form-board-limits.md)。2026-11-23 使用者裁定 direct 和 expression 都可用，並覆核 designer 保留固定範圍截斷的做法。

### 預設值的瑕疵就改預設值

慣例是初值在一般 point 就違反實驗自己的規則時，修適用各 point 的公式，不另加檢查。Guide 解釋公式，Run 既有檢查仍拒絕手動填錯的值；不必把公式另抄進 seed metadata；欄位的來源仍依 [Seed diagnostics](../../lib/zcu_tools/gui/form_adapter/README.md#seed-diagnostics)記錄。依板子的限制不照此修預設值。

**依據。** 使用者 2026-11-21 裁定 [CPMG 修公式而不加檢查](../discussions/2026-11-21-form-board-limits.md)，並接受 t1_tone 不因板子改公式；2026-11-23 確認公式留在 guide。

### 板子限制先不加程式檢查

不在 Form、另外的 preflight 或 Run 開頭新增板子限制檢查。仍由 Run 內既有的 program build、upload 或 core 檢查拒絕。Guide 不含依板子而異的排錯內容，判讀留給知識庫的 judge 條目，見 [ADR-0075〈判讀依據放知識庫〉](0075-agent-interface-layers.md#判讀依據放知識庫)。若操作員或 agent 多次碰上同一類失敗，再考慮由 adapter 在 Run 開頭檢查。

**依據。** 使用者 2026-11-21 [改判先不新增檢查](../discussions/2026-11-21-form-board-limits.md)，並裁定 guide 與疑難排解的分工。

### 表單只做現成機制做得到的簡單檢查

不依板子的單欄固定範圍用現成 annotation 驗證。掃描不新增專用端點型別、端點投影或其他長期維護的機制；跨欄計算和掃描的限制用既有驗證，說明依內容放 guide 或知識庫。防止程式正常執行卻產出錯誤資料的守門不受本條限制。局部例子與各種拒絕位置見 [Gain 固定範圍討論](../discussions/2026-11-21-form-gain-range.md)。

**依據。** 使用者 2026-11-21 裁定依維護成本決定檢查位置。Mux 只驗參與 tone 是 designer 代裁、使用者整批追認。Host 逐點建所需 module，不逐點重建整份 cfg；這不承諾具體報錯位置和訊息。

## 局部取代範圍

[ADR-0079〈決策狀態與問題〉](0079-form-field-transitions.md#決策狀態與問題)接管普通切換、命令作用範圍和草稿還原。[舊設計摘錄](retired/measure-form-derivation-replacement-scope.md#局部取代範圍)只供追溯。
