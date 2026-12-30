**讀者：** framework-dev。將 Form 草稿接到 Qt，安排輸入、拒絕、錯誤和拆除。

# gui/widgets/form — Form draft view

在 Qt owner thread 建立 [`FormEditor`](editor.py)，傳入宿主持有的 `FormState` 和固定 `FormEnv`。Editor 不持有另一份可寫草稿，不提交或存檔。[ADR-0079〈中立 Core 與單一安裝流程〉](../../../../../docs/adr/0079-form-field-transitions.md#中立-core-與單一安裝流程)說明 Form 的共用責任；提交歸宿主，分別見 [ADR-0008〈Writeback proposal 與提交〉](../../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)的 Save／Apply 和 [ADR-0089〈Library 與 Inspect〉](../../../../../docs/adr/0089-inspect-document-commit.md#library-與-inspect)的隱式提交。

## 畫出草稿

Editor 讀 [Form 的單層 description](../../form/README.md#描述一層欄位) 和完整 preview，不自行解析 union、選項或有效值。Group 放在第一個可見成員的位置，其他欄位照宣告順序。群組預設折疊，Sweep 及其軸預設展開；只有一個非 nullable 且可展開的軸時合用「Sweep · 軸名」標題，保留原 path、選項和右鍵選單。單位只畫在 scalar 輸入列，與同層其他輸入對齊。

普通 Model 列起始折疊；若第一次建立時子樹有錯便展開。之後以使用者已選 folds 為準。首次展開才查下一層，沒有可畫子欄時不留空白 section。折起保留控件和原文。Branch 或 nullable 啟停改變只重建該子樹；選項覆寫若未改 `description.branch`，保留 children。`InputSuggestions` 的 Edit as text／Choose from list 只換該 row，不改原稿。Model-list picker 只換可見元素，不改 participants；切回仍可修正原先未提交的文字及錯誤。固定 identity 由宣告者拒絕改動，不由 picker 判定。

## 提交輸入

文字停止輸入 500 ms、按 Enter 或一般失焦時提交。宿主可用 `set_idle_commit(enabled=False)` 取消 idle 提交，不影響 Enter、一般失焦或非文字控件。收合引起的失焦不提交；收合、切掉 branch、唯讀或 detach 取消待提交 timer。Dropdown、checkbox、Enabled 和 Expression 動作立即提交。`has_pending_text()` 查與 state 不同的本地文字，包含折疊或遭拒的控件；`discard_local_text()` 只清本地文字，不重設 FormState。

若提供 [`FormHostCommands`](editor.py)，Editor 將 parsed batch、帶路徑的選項或帶路徑的 command 分別交宿主的 `write`、`select`、`run_command`，否則直接用 State 的同名操作。Dropdown 和選項選單只走 select。像 `WriteRejected` 或 `FormInputRejected` 這類可呈現的拒絕會保留輸入中的文字；其他控件回到已發布值，不重跑 converter。宿主 callback 已 detach 時不再重繪或通知。預期可呈現的錯誤類別見 [`FormEditor` docstring](editor.py)。每列為 `form.row.<canonical path>`；其他公開 object names 也見該 docstring。

Editor 依 `description.selector` 決定選項放在哪裡：`dropdown` 在標題旁，`menu` 在標題列（含 sweep 折疊標題）的右鍵選單並勾選目前那項，`text` 是建議欄位的文字模式，不列選項。選單不列 None，停用由 Enabled 負責。普通 nullable scalar 的 None 顯示空值；固定選項只鎖標記，不鎖後代或 commands。沒有 command 的固定 scalar 顯示唯讀文字。選項命令從標題列或相應 control 的右鍵選單執行。Sweep 切換時，尚未被草稿接受的子欄文字直接消失，不攔下切換；換算規則見 [Form adapter〈Sweep 表示〉](../../form_adapter/README.md#sweep-表示)。Expression 的右鍵切換、補全資料來源與 Tab／Esc 行為，見 [`FormEditor` docstring](editor.py)。合法初值若保留 expression envelope，初次以 Expression 模式顯示。結果以 `= ` 開頭，字串加 JSON 引號。Direct 數值若與 preview 值不同，顯示 `Effective: `，不改原稿。

## 錯誤與拆除

[ADR-0079〈表單錯誤的呈現〉](../../../../../docs/adr/0079-form-field-transitions.md#表單錯誤的呈現)說明已接受原稿與未接受本地輸入的分工。宿主可用 [`FormHostFeedback`](editor.py) 取代 preview 的錯誤，不取代 preview 值。以欄位本地錯誤為先；接用 feedback 時，已還原的拒絕只通知宿主，不阻擋草稿有效性；未接用時，拒絕保留在欄位錯誤。能對到可見欄位的錯誤在該列顯示，其餘錯誤的第一條及完整路徑放在底部摘要。例如藏在 picker 的 `axes.1.step` 報錯：list 標題標有錯，tooltip 只標出元素名和 `step`；若它是第一筆未能顯示的錯誤，理由和完整路徑才出現在底部摘要。折疊與切換 picker 不消除錯誤。`errors_changed` 在錯誤集合改變時發出，清空時傳 None；`validity_changed` 只在有效狀態切換時發出。

`set_editing_enabled(enabled=False)` 停寫入與 commands，仍可選取、複製、捲動和切換 fold／picker。`refresh(env)` 用新 capture 重讀已建欄位。換 row 只關舊控件的 scope 和 timer。`detach()` 或 close 才關 editor 的 [LifetimeScope](../../README.md#callback-lifetime-lifetimepy)，退訂 FormState；不提交待輸入文字或關閉 caller 的 state。非 Form 欄位可用 [`value_widgets.py`](value_widgets.py) 的 scalar helpers。
