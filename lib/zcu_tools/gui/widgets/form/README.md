# gui/widgets/form — Form draft view

**讀者：** framework-dev。Form 草稿的 Qt 呈現、輸入與錯誤處理契約。

`FormEditor` 借用 caller-owned `FormState` 與 host 捕捉的 `FormEnv`。Editor 讀取 `state.describe(path, env)` 與完整 `preview`，由 Core 解析 annotation、union 與選項匹配。Core 擁有 choices、active option、固定欄位與 lone ordinary wrapper 攤平規則。攤平只改版面，controls 的完整 path 仍含 wrapper。
欄位的顯示單位與群組來自 Form description；生成表單的來源見 [form adapter 的 `Display` 投影](../../form_adapter/README.md#依賴方向)。

Editor 初次只建立可見層與初始展開的 model rows。每層依宣告順序交錯排列普通欄位與 group，group 位於首個可見成員的位置。Refresh、state publication 與 Reset 保持這個順序，不將保留的 group 附加到末尾。分組依 `FieldMeta.group` 翻譯的 `Display.group`，不依欄位名稱。Modules 與其他一般 group 預設折疊。Sweep group 與其軸預設展開。Sweep group 只有一個可展開且非 nullable 的欄位時，Qt 將軸直接畫成「Sweep · 軸名」，不再畫 group 標題。多軸保留「Sweep → 軸」兩層。合併保留軸的 commands、selector 與 canonical path，例如 `scan_window.start`。合併標題的 objectName 是 `form.fold.scan_window`。

群組與 model 標題使用本身的文字寬度，標題列選單填滿剩餘空間，不受同層 scalar label 的長度影響。單位只顯示在實際輸入值的列，不出現在群組或 model 標題。同層 scalar 列共用等寬單位欄；無單位列保留空位，使輸入框右緣對齊。

其他 Model 節起始折疊。首次建立 editor 時，子樹有錯誤（含尚未建立或 hidden 的後代）的節也展開，欄位名為 modules 時使用相同規則。已記錄的使用者 fold 優先，之後輸入、驗證、選項或 nullable 重建都保留節的展開狀態。折起的錯誤仍標在可見祖先，group 標題顯示 Contains errors 與有錯的子欄位路徑。Core 的 `can_expand` 只提供結構上的展開能力，首次展開才查下一層；實際沒有可畫 children 時，該列回到普通標題，不留空白區塊。收起已建區塊會保留 QWidget 與未提交文字，state 維持原狀。實際 branch 改變或啟停普通 nullable model 時只替換該子樹，無關 rows 與使用者設定的 folds 保持不變。沒有 converter 的選項切換只更新 selector，不清除仍相同的 children 與 local parse text。Editor 以 description.branch 判斷子結構，不用 selected 猜 branch。Editor 以已建立的 Qt 子層記錄展開情況，不另持 writable draft。

文字欄位預設停止輸入 0.5 秒後提交，Enter 或一般 focus loss 仍立即提交。Host 可用 `set_idle_commit(enabled=False)` 停用文字 idle 提交並取消 pending timer，保留 Enter、一般 focus loss 與非文字 controls 的提交。`has_pending_text()` 不解析、不提交，只回報已建立 controls 是否仍有不同於 state 的文字，包含折疊與遭拒的文字。新輸入重新排程，立即提交會取消 pending timer。打到一半的值也走同一 parse／validation，錯誤保留原文，修正後自動清除。折疊、移除舊分支、唯讀與 detach 會取消 pending timer，pending 輸入保持未提交。折疊引起的 focus loss 不提交，重新展開後的一般 focus loss 仍提交保留文字。Expression action、dropdown、checkbox 與 Enabled 立即提交。未解析或 host 拒絕的輸入保留在 view，`local_parse_errors()` 讓 host 阻止提交。`discard_local_text()` 只丟掉 view-local 輸入，不重設 FormState。外部 publication 仍以 state 的輸入更新已建 controls。已接受草稿的診斷與未接受的本地輸入決定 validity；折疊、hidden 或尚未建立的 child 不會移除錯誤。

Host 建立 editor 時可傳入 `feedback=FormHostFeedback(...)`。它提供完整的已接受草稿診斷，讓首次展開判斷就能看到這些錯誤。它取代 preview 的錯誤，不取代局部預覽值。Editor 將本地無效文字與草稿診斷合併。文字優先於可對應到同一欄位的診斷，未對應的 native 理由仍去摘要。折疊取消待提交時，editor 檢查保留文字的語法，但不寫入草稿。已還原的拒絕交 host 通知，不算表單錯誤。未接用的宿主維持原有拒絕與提交行為。

Host 可訂閱 `errors_changed`，在 `errors()` 結果改變時取得新的 `EditorErrors`，全部有效時取得 `None`。錯誤集合相同時不重送，detach 後不再發出。`validity_changed` 仍只在有效與無效之間切換時發出 bool。

Model-list 的 `form.picker.<path>` 依 Core 的 elements 列出「index: name」。Picker 只控制哪個元素可見，不寫 FormState、不改 participants，也不抓取來源。選中元素的欄位直接接在清單列下，不畫元素子節標題或再縮排；欄位標籤維持原名，objectName 保留完整 index path。切走保留該元素的 controls、未提交文字及 parse errors；切回能繼續修正。隱藏元素的錯誤標在 list 標題，row tooltip 指出元素名稱與欄位。Participants 使用獨立 JSON 原始索引清單輸入。Nullable 欄位維持一般可編輯呈現，None 顯示未啟用或空值。缺值與無效值沿一般 row tooltip 顯示。Widgets 不解讀清單內容。`Display` 提供元素 label 與 readonly 呈現提示，固定 identity 的拒絕由宣告 owner 提供。唯讀模式仍可切 picker、展開與複製，不能編輯值。

`selection_fixed` 不鎖內層選項。`fixed` option.value 也不凍結 children 或移除 commands；只有固定 scalar 且沒有 command 時畫成唯讀文字。

Host 可用 `commands=FormHostCommands(...)` 提供 `write`、`select` 與 `run_command`。三者分別接收 parsed input batch、typed path 與 option.value、typed path 與 command 名稱，並使用同一 guard。Dropdown 只呼叫 select，不以值寫入觸發 converter。Editor 不另寫 state。Host 以 `WriteRejected(message)` 拒絕時，文字保留且顯示訊息；dropdown、checkbox 與 Enabled 回到已發布值。各 mutation 路徑都處理明確的 `FormConversionError` 或 `FormInputRejected`。來源拒絕的 `PydanticCustomError` 也顯示為欄位錯誤，不送到 Qt 的 unhandled exception。Selector 回到已提交的 selection，不重跑 write 或 converter，也不發布 mutation。未使用 host feedback 時，拒絕理由留在該列；接用時，已還原的拒絕只通知宿主，留在文字框的拒絕仍是欄位錯誤。每個 row 有 `form.row.<canonical path>` objectName。若 owner callback 已 detach editor，editor 不再重繪或送出通知。其他例外照常拋出。沒有 callback 時，editor 直接呼叫 FormState 的 write、select 與 run_command。

`set_editing_enabled(enabled=False)` 保持表單可讀，不停用整個 widget。文字可選取與複製，fold titles 可展開、折疊與捲動；寫入與 commands 不可用。唯讀時第一次展開的 controls 也遵守這項限制。`refresh(env)` 使用新 capture 重讀已建層的 descriptions，不沿用舊 choices 或 active branch。Detach 與 close 關閉 editor 的 LifetimeScope，先停用回呼，再解除訂閱、row timer 與 eventFilter，最後停用 controls 並丟棄 local text。換 row 前也先關閉 row 的 scope。這些動作不提交文字，不關閉 caller 的 state。

欄位錯誤在控制項下方的 `form.error.<path>` 顯示可選取的文字。底部的 `form.error.summary` 只顯示第一條沒有可見欄位呈現的錯誤及完整路徑，包含折疊、hidden 欄位與 model／group 錯誤。錯誤都已由可見欄位呈現時隱藏摘要，展開或折疊後立即更新。無錯誤時兩者隱藏。此呈現分工見 [ADR-0079〈表單錯誤的呈現〉](../../../../../docs/adr/0079-form-field-transitions.md#表單錯誤的呈現)。Direct 文字與 dropdown 以目前 palette 的 Base 混合淡紅底色，checkbox 與 model section 的名稱標紅。Expression 保留原底色，改以紅色邊框標示錯誤。帶色控制項或名稱標籤的 `formError` property 反映錯誤狀態，tooltip 先顯示錯誤再保留說明。折疊或未選中的元素只在可見祖先提示位置，不重複顯示理由。無可靠對應的 native 路徑只進摘要。錯誤消失時還原顏色與 tooltip。Expression 的求值結果以 `= ` 前綴顯示，字串用 JSON 引號。Direct 數值的 authored input 與 preview value 不同時，旁邊以 `Effective: ` 明示有效值；相同時不重複顯示。Step 不整除後的 stop／center／span 使用這條路徑，Qt 不重做採樣公式。

Measure Run panel 使用 tab resource 的 guarded callbacks。Workflows 使用自己的 FormState 與 Apply／Discard／Start policy。Inspect 停用文字 idle commit，明確完成編輯後由 host 寫入有效 Spec。New Entry 與 writeback 編輯器保留各自的 entry capture、Apply／Cancel 與 destination guard。共用 editor 不接管這些 lifetime 或提交政策。公開 control object names、keyboard 與 Expression 細節見 `FormEditor` docstring。

`InputSuggestions` 欄位預設使用下拉，清單外值仍顯示目前值而不清空。欄位標題與輸入控制項的右鍵選單都列出 field commands。Edit as text 與 Choose from list 透過相同的 guarded command callback 切換呈現。模式改變時重建該 row，保留 cfg 值；retiring row 先停用、解除 parent 並明確隱藏，等待 Qt deleteLater 期間不再提交文字，也不會顯示成獨立視窗。

文字欄位的右鍵選單保留標準文字操作與 Expression。Owner description 的 field commands 顯示在掛載 row 的標題右鍵選單，包括 sweep 的折疊標題。Editor 不換算座標，只檢查 command.inputs 上的 local parse errors，再送既有 guarded run_command。換分支後保留不參與換算的 local 原文，包括未解析的 n／step。唯讀時 command actions 停用，晚建立的欄位也相同。Selector 是否畫成 dropdown 由 description.selector 決定，不由 Qt 猜 sweep 型別。`SweepInput` 的下拉設定與右鍵 commands 見 [Sweep 表示](../../form_adapter/README.md#sweep-表示)。

共用 scalar 控制項 helpers 位於 `value_widgets.py`，analysis forms 直接重用。Library／Inspect 與 module writeback 不保留第二套 cfg widget。宿主提交邊界見 ADR-0008、ADR-0089。
