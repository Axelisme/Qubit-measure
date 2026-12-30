---
status: accepted
---

# 0008 — Writeback 提案與提交

## 結論

Adapter 只提案，不在分析時改工作文件。GUI 和 MCP 操作同一份 `gui.app.measure.writeback.WritebackDraft`，不必先開 dialog。Dialog 的 Save 只更新共用草稿，有無效的本地輸入就不能 Save。寫入工作文件另用 Apply。Draft 持有自己的固定來源和待提交值；Analysis 與 Post-Analysis 各有一份，依 Primary、Post 順序提交。Module 項目共用 Inspect 的持久 Spec 表單，但只在明確提交時寫入，不沿用 [Inspect 的隱式提交](0089-inspect-document-commit.md#library-與-inspect)。宿主撤銷草稿和 view 不帶來隱式提交，介面見 [WritebackDraft](../../lib/zcu_tools/gui/app/measure/writeback/service.py)。

## Writeback proposal 與提交

Adapter 提供 parameter、module、record 或 arb asset 提案。校準寫回時，module builder 取 Run 實際使用的 module 設定，換上作者指定的欄位，建立完整 replacement。不和 library 比對，也不因兩邊不同而拒絕：校準值只對量測時的設定成立，連同那份設定一起寫回才一致，差異由審查視窗列給人看。代價是 library 引用的具名波形變成 inline。Framework 不解讀 classifier。寫 metadata 也走完整 module 提案；寫其他欄位時保留 Run cfg 帶的 metadata，由人判斷是否過時。提案準備失敗不影響分析，見 [writeback README](../../lib/zcu_tools/gui/app/measure/writeback/README.md)。Apply 寫草稿輸出的完整 Spec，不把目標後來變更的 metadata 合併回去。生成表單未呈現的選填硬體欄位依 Spec 初值，見 [`WritebackService.create_draft` 的建構契約](../../lib/zcu_tools/gui/app/measure/writeback/service.py)；framework 不加 provenance，也不解析各實驗的 key。提案內容見 [writeback README〈Complete module proposals〉](../../lib/zcu_tools/gui/app/measure/writeback/README.md#complete-module-proposals)。

**依據。** 使用者 2026-10-29 裁定採完整 Spec replacement；2026-12-05 裁定 [普通欄位寫回保留 metadata 的規則](../discussions/2026-12-05-module-metadata.md)；2026-12-30 裁定以 Run 的設定直接寫回，取代從 library Spec 出發並核對 Run 設定的做法。舊做法在兩邊不同時讓整個分析失敗，要先改 library 再重量。使用者接受具名波形變成 inline，以及表單轉成 inline 後不保留原 metadata。

Apply 使用歷史 Run／Load 來源求值，用命令當下作用中的文件組提交。Global 和 point 都可寫，不另要求選 point，也不自動建 point。Preview 不是寫入許可，不鎖定 Apply 的目的地；未開 entry 時仍可預覽，但非空 Apply 拒絕。缺歷史來源不阻擋不依賴來源的提案。詳見 [writeback README〈Apply〉](../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply)的來源與位置。

後端只有一個寫入入口，[`WritebackControlFacet.submit_writeback`](../../lib/zcu_tools/gui/app/measure/writeback/control.py)。GUI 按鈕、agent 直接寫回和 Recipe 都是它的前端。同樣的項目遇到同樣的問題，三者寫下的內容和錯誤相同，所以檢查規則和收據欄位只加在這裡，前端不另做一份。寫入前發現的問題直接報錯，一筆不寫；開始寫入後的失敗隨已確認的項目一起回覆。

入口先驗全部選中草稿的內容，逐份準備具體值和目的地再提交。Module Form 尚未有效就不寫；後一份的目的地準備或寫入仍可能在前一份已提交後失敗。Context owner 把準備好的項目交給 `resources.entry.writeback.apply_writeback`。每份寫回先記 accepted，再提交各組；新資產先發布，讓同批 library 可引用它。Analysis 與 Post-Analysis 同時接受時仍分開提交，每份寫回各有 accepted，對每份要修改的工作文件各寫一次。逐組順序、不覆寫資產與 accepted 追加失敗的行為見 [Entry〈apply_writeback〉](../../lib/zcu_tools/resources/entry/README.md#apply_writeback)；GUI 的提交及提案欄位見 [Measure writeback〈Apply〉](../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply)。首錯停止，保留已追加事件和實際提交的成功部分，不回滾、不自動重試。交易範圍見 [ADR-0081 的單檔提交規則](0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)。Ledger 的角色見 [ADR-0091](0091-records-ledger.md#ledger-只作紀錄)〈Ledger 只作紀錄〉。

寫入 owner 形成逐項實際值，executor 回傳這些值與先前追加的 accepted event ID。GUI 以提案索引對應 item 與 pane，不按路徑猜、不在批次後重讀，也不拿提案冒充實際值。這樣後一項覆寫同一路徑也不會改掉先前項目的收據。預檢、例外與收據欄位見 [writeback README〈Captured acceptance〉](../../lib/zcu_tools/gui/app/measure/writeback/README.md#captured-acceptance)和 [executor 的提交契約](../../lib/zcu_tools/resources/entry/README.md#apply_writeback)。

**依據。** 使用者 2026-10-23 裁定寫入 owner 回傳逐項確認值，並採用 [ADR-0081 的單檔提交規則](0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)。使用者 2026-12-15 放寬單檔規則：同一次接受兩份寫回時不合併交易，讓每份寫回的行為更容易維護與預測。2026-10-29 裁定目的地使用當前作用中的文件組，取代只准寫到選定 point 的限制。2026-12-29 裁定後端只留一個寫入入口、前端行為一致，並接受寫到一半失敗時保留已寫入的部分。2026-12-30 裁定寫入前的拒絕直接報錯。2026-11-19 裁定 [arb 資產可由 GUI 與 MCP 共用的 writeback 發布](../discussions/2026-11-20-arb-asset-writeback.md)，不必為此把保存交給 recipe。

### Arb 引用只在解析波形時檢查

使用者 2026-12-11 裁定移除 Apply 的引用預檢。發布順序不變。寫入 library 或 module 不應因某個引用暫時不能解析而失敗，因此不要求資產已發布或隨同一份 draft 發布。[資產 owner 的引用與發布契約](../../lib/zcu_tools/resources/waveform_assets.md#資產引用與提交)分開說明何時檢查 key 及缺檔。

### Parameter upsert

Adapter 可指定缺少元件時使用的已註冊 kind。未指定就維持缺元件報錯。Apply 在同一個 parameter edit 內建立或更新；對既有元件只改提案欄位，不改 kind 或其他值。Kind 與欄位由 lab 定義，executor 不認得 resonator。這樣 `onetone/range_find` 可同時校準已有的 resonator，也能為首次找出的已命名谷建元件；拼錯名稱也可能建出多餘元件。

**依據。** 使用者 2026-11-16 裁定 [Range find 的 upsert 與中立的 EditView 入口](../discussions/2026-11-16-range-find-writeback-upsert.md)。建構預設、組內失敗與局部 API 見 [entry README〈commit_parameter_updates〉](../../lib/zcu_tools/resources/entry/README.md#commit_parameter_updates)，命名操作見 [Range find guide](../../zcu_lab/v2/onetone/range_find/guide.md)。
