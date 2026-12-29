---
status: accepted
date: 2026-10-18
---

# 0079 — Form 草稿的狀態、編輯與還原

## 決策狀態與問題

Qt 和 remote 操作同一份 headless 草稿。開關 editor 不提交、不重設，也不銷毀草稿。Form 保存原稿，求值結果另讀；各宿主才決定來源、有效性何時阻擋提交、保存與生命週期。本篇接管欄位切換、命令作用範圍和還原。[0065 舊編輯規則摘錄](retired/cfg-editing-replacement-scope.md#局部取代範圍)及 [0073 舊推導規則摘錄](retired/measure-form-derivation-replacement-scope.md#局部取代範圍)記哪些規則已被取代。

### 中立 Core 與單一安裝流程

`gui.form` 管 input、狀態、description、驗證及安裝；`gui.widgets.form` 只依 description 呈現，保留尚未解析的本地文字。宿主接受 editor 內容前必須擋下本地文字錯誤，只取目前有效的 result，不拿 preview 或較早有效值代替。這是 editor 提交的前提，不規定宿主的其他 admission 檢查何時執行。宿主不另建 evaluator、validator 或 codec；尚未接受的本地文字錯誤不能進 remote 的草稿診斷。Engine revision 及何時接受 workflow 草稿另見 [ADR-0062](0062-experiment-workflow.md#表單-input-與-engine-普通值)。

每欄最多一個 converter 處理所有目標選項；沒有 converter 時，model 選項只改 selection，保留原 branch 與 input；Core 確認作用範圍及合法結構後一次安裝並通知。宣告者負責來源、繼承或換算，不直接寫 state、操作 UI 或發通知。這使同一欄的行為不因呼叫者變更，也不必讓 Core 認得 Sweep 或 module。呈現欄位見 [Form〈描述一層欄位〉](../../lib/zcu_tools/gui/form/README.md#描述一層欄位)，選項和指令見 [Form 的編輯契約](../../lib/zcu_tools/gui/form/README.md#寫值選項與指令)。

**依據。** 使用者 2026-10-15 同意[共用單層 description](retired/pydantic-form-tool.md#consumer-與版本邊界)，使用方按需展開，不各自重建遞迴 schema。2026-10-16 裁定由宿主決定提交。10-18 裁定沒有 converter 就維持子表單，command 不可向上改父層。

### 值寫入與選項切換

Write 覆寫 typed path 指定的完整 raw 子樹，清除該處及下層的選項 overrides，不合併、不補 defaults。只有明確選項切換跑 converter。單次 write（含多個路徑）、select 或 command 被結構或來源拒絕時，草稿不變。依序執行的操作清單則保留被拒那筆之前的操作，見 [ADR-0075〈Agent 草稿工具〉](0075-agent-interface-layers.md#agent-草稿工具)。生成 selector 的限制及兩個入口見 [Form adapter〈Logical 操作〉](../../lib/zcu_tools/gui/form_adapter/README.md#logical-操作)，agent 入口見 [Measure RPC〈草稿讀寫〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#草稿讀寫)。

**依據。** 使用者 2026-10-19 裁定值寫入一律覆寫，選項切換才做轉換，免得普通值更新有兩種語意。

### 宣告唯讀與子樹

Core 對 Qt、MCP 和 RPC 強制同一唯讀規則。接受同值寫入，拒絕改值；整棵替換或批次不能繞過。唯讀只作用於宣告的子樹，不往上限制 library selector。Module 整棵唯讀時則不能換 ref／inline。生成器投影 `FieldMeta`，不靠單值 Literal；不另設 selector-only 或強制 inline 是 designer 的實作選擇，不是使用者裁定。

**依據。** 使用者 2026-10-19 裁定一律使用子樹唯讀，同值不報錯。通用宣告見 [Form Core README 的唯讀檢查](../../lib/zcu_tools/gui/form/README.md)，生成的 ref／inline 判準見 [Form adapter 的 `Display`／`FieldMeta` 唯讀宣告](../../lib/zcu_tools/gui/form_adapter/README.md)。Wire 錯誤欄位見 [Measure remote 的 Form error 投影](../../lib/zcu_tools/gui/app/measure/remote/form_errors.py)。

### 原始草稿、求值與失敗

Converter 或 command 可用唯讀快照只求值需要的欄位，不要求整份表單已有效。結構錯誤或越出作用範圍時拒絕並保留原稿。求不出需要的值時，由宣告者決定拒絕或留空；[Sweep 切換](#共用-inline-政策)留空。結構合法但普通值無效時仍安裝草稿並回診斷。Core 以型別和宣告檢查結構，不另建可執行 schema。宿主管來源的生命週期。

`FormInput` 保存未填、null 與 expression 原文，普通字串保持 literal，不把求值結果寫回；[Sweep 切換](#共用-inline-政策)例外，參與換算的 expression 改寫成數字。使用者 2026-11-02 裁定，支援 Expression 的欄位保留合法 expression 初值，讓操作者看得見原式。有 choices 卻沒有 Expression 模式的欄位仍可接受求值後的合法 direct 初值。Core 在建立初值時依宣告決定如何保存，不增加新模式。還原不求值存檔原稿；失敗及其餘欄位型別見 [Form Core README 的初值契約](../../lib/zcu_tools/gui/form/README.md)。

### 表單錯誤的呈現

使用者 2026-11-16 裁定錯誤理由不在欄位、祖先和 Run 區重複顯示。可定位且看得到的理由留在欄位下方，其餘只在底部摘要顯示第一項及路徑。Measure 以草稿驗證為準，只有同一欄位才用 Qt 未提交文字的解析錯誤覆蓋理由。Run 區只計數並指向表單；Run 的執行錯誤不回灌草稿。2026-12-03 使用者確認被拒且恢復原值的操作只需在狀態列交代理由，不新增 Run 阻擋。見 [表單回饋討論](../discussions/2026-12-03-measure-form-feedback.md)和 [FormEditor README](../../lib/zcu_tools/gui/widgets/form/README.md)的錯誤呈現。

### 共用 inline 政策

使用者 2026-10-18 裁定 `gui.form_adapter` 的 module 切換按同名、同可編輯 Form 型別繼承 raw，其餘用目標初值。這樣不必維護來源／目標配對表，亦不為每個實驗另寫規則。一般生成 tagged-model union 沿用同一規則，是 designer 2026-10-29 代裁，使用者未覆核。宣告者可覆寫通用 converter；Core 不自行補 defaults。明確的 Convert to inline 複製固定 library Spec，不重讀 live library。本文沒有記這項複製規則的裁定者或日期。繼承、同型判準及 ref／inline 見 [Form adapter README 的 module 切換](../../lib/zcu_tools/gui/form_adapter/README.md)。

**規則。** Sweep 的四種填法只用 select 切換，算不出值也照樣切換。生成器的 converter 對參與換算的欄位求值，算得出的目標欄位寫成數字，算不出的留空，沒有參與的欄位保留原稿。Qt、MCP 和 Python 對同一份草稿得到同一個結果，不各自換算。選項名稱取自各填法的可見欄位名稱，右鍵選單、description 和 select 共用；草稿存的 `kind` 不跟著改名。欄位細節見[生成器的 Sweep 表示](../../lib/zcu_tools/gui/form_adapter/README.md#sweep-表示)。

**依據。** 使用者 2026-12-29 裁定。缺一個值或寫了 expression，不該擋住切換，也不該讓其他算得出的值消失。後端只留一種切換操作，前端直接列出選項，不為 Sweep 另寫顯示邏輯。這取代使用者 2026-10-29 的裁定：普通切換只換算 direct 數字，另設會求值、失敗就保留原稿的 Sweep command。

### 一個欄位一個地址

**規則。** 生成的 module 或 waveform 欄位直接存引用或 Spec 內容，不另包一層：引用是 `{type: ref, name}`，waveform 用 `style`；inline 是帶自身標籤的 Spec。欄位在原稿裡的路徑，就是 Qt、agent、recipe 和錯誤訊息使用的地址。讀草稿只經 `gui.form_adapter` 的 `read_field` 和 `view`，宿主不自行翻譯路徑。引用對外仍讀成 key 字串，也只有這一處和原稿形狀不同。

**依據。** 使用者 2026-12-29 裁定。原本的 `{kind: inline, module: ...}` 使同一欄有兩個地址，每個宿主都要翻譯，獨立的 waveform 引用也因此讀不到子欄位。不為舊草稿加相容轉換，使用者接受舊草稿的 module 欄位回到預設值，見[存檔格式變更歷程](../storage-format-history/2026-12-29-form-draft-shape.md)。

### 保存與還原

`FormInput` 存 raw 與明確 selection overrides，不另存版本、型別 identity 或可執行 schema。還原依現行型別和形狀保留相容原稿、符合型別的 selection 及唯讀欄位的存檔值，並讓宿主回報捨棄路徑。符合型別的 ref 不會因 key 已不在選單而丟掉。一般驗證才檢查來源及執行資格。實際 codec 與還原入口見 [Form〈FormState.restore_input〉](../../lib/zcu_tools/gui/form/README.md#formstaterestore_input)；共用 caretaker 如何回報讀檔失敗見 [Session〈程序偏好與保存〉](../../lib/zcu_tools/gui/session/README.md#程序偏好與保存)。Measure 保存和讀取 tab 草稿的腳本入口見 [Measure〈Composition root〉](../../lib/zcu_tools/gui/app/measure/README.md#composition-root)。

**依據。** 使用者 2026-10-18 裁定不替草稿加版號，採依名稱和形狀遞迴還原。2026-10-19 裁定保留存檔的唯讀值，因為有些值是當時生成的；能否執行另行驗證。

### 固定具名元素與參與清單

Core 提供型別化索引及清單的描述，不擁有領域身分。生成器依作者宣告固定清單長度；有名稱欄位時也固定名稱和次序。不宣告名稱及參與清單時只固定槽位數，不推斷身分。Open／Reset 建立新邊界，槽位模式的合法 ref／inline 切換也能建立新長度。還原保留存檔位置與名稱，不與新 capture 做身分比對。一般編輯可留下無效參與清單以供修正，不因此變成有效 cfg。

使用者 2026-10-18 裁定採參與清單、路徑用原始索引，免去名稱路徑的轉換。10-20 同意從 mux group 建立固定清單並逐欄編輯；有序 list、名稱唯一性與固定槽位模式是 designer 的代裁，使用者未覆核。10-23 裁定 participants 由名稱改存索引，Open／Reset 將未參與 tone 的 drive、Echo π pulse 或逐 tone sweep 初值填 `None`，一般編輯參與者不重算。Lab 擁有完整清單、參與者和初值，不把 group 語意或執行順序交給 Core。詳見[生成器的固定元素宣告](../../lib/zcu_tools/gui/form_adapter/README.md#固定元素宣告)及 [Mux 作者接線與索引規則](../../zcu_lab/v2/support/measure/README.md)。

**規則。** Mux 設定的固定 tone 清單必須完整，保留原始索引。Run 依 `participants` 的順序只選對應的 tone 讀出，完整設定不代表每個 tone 都會被量測。

**依據。** 使用者 2026-12-15 裁定，未找到既有使用者裁定時，以現行程式校正文檔。

### Remote 與 recipe

欄位和 list 元素以 model-field path 定址，名稱供顯示及發現原始索引，不是第二種路徑。Owner 一次回傳元素目錄的索引及名稱，不由 MCP 逐項拼接或另維護名稱排序；參與次序不改原始位置。使用者 2026-10-18 裁定沿用核心索引，避免再加一套轉換。請求與回覆見 [Measure RPC〈草稿讀寫〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#草稿讀寫)。Agent 的操作見 [ADR-0075〈Agent 草稿工具〉](0075-agent-interface-layers.md#agent-草稿工具)，Recipe 作者的方法見 [Recipe〈作者可呼叫的操作〉](../../zcu_lab/recipes/README.md#作者可呼叫的操作)。

### 模組分工與可執行依賴規則

`gui.form_adapter` 由輸入型別或持久 Spec 生成宣告與轉換。它可投影 FieldMeta 及領域 converter；Core 不解讀它們，Editor 不重建領域規則。Measure、workflows、Inspect、New Entry 和 writeback 共用 Core 與 Editor，各自持有草稿並決定何時提交。[ADR-0073](0073-measure-form-derivation.md#form-的形狀與初值)定初值分工；[ADR-0089](0089-inspect-document-commit.md#library-與-inspect)定 Inspect 提交。

Form Core、生成器及 Editor 的禁用依賴，及 MCP 與 framework 的方向見 [ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)。
