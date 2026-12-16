---
status: accepted
---

# 0089 — Inspect 編輯如何提交工作文件

## Library 與 Inspect

Inspect 編輯完成就提交工作文件。使用者 2026-10-25 裁定以隱式提交配合 write-through，因此沒有 Apply 或 undo。無效或尚未完成的輸入不寫；寫入被拒時保留草稿和理由。同一目標的來源通知不丟草稿或改它的 revision；換條目、point、目的地或關閉會丟棄未提交的輸入，不問要不要保存。隱式提交也要核對載入時的 revision；衝突時見 [ADR-0081 的草稿保留與重載規則](0081-point-data-disk-sync.md#外部改檔由-watcher-重載)。這只約束 Inspect；共用 Form 的 writeback 仍由 [ADR-0008](0008-cfg-editor-session.md#writeback-proposal-與提交) 的 Apply 邊界決定何時提交。

Modules 編輯持久 ModuleSpec／WaveformSpec，用開啟時的來源求值，保留 child library keys，不先轉成 runtime cfg。Library entry owner 持有全部 Spec，包含生成 Form 不呈現的 metadata；Inspect 可另外編輯它，Measure 表單不顯示。使用者 2026-12-05 裁定 [GUI 與 agent 編輯同一份 Spec；agent 的入口後來改為檔案](../discussions/2026-12-05-module-metadata.md#後記)；欄位在 GUI 中不可見，不表示不能由檔案入口編輯。Agent 的改檔與 reload 規則見 [ADR-0075](0075-agent-interface-layers.md#agent-編輯規則)〈Agent 編輯規則〉。操作觸發、Metadata 彈窗及建立條目時的範本選擇見 [session README〈Inspect 的編輯與範本〉](../../lib/zcu_tools/gui/session/README.md#inspect-的編輯與範本)。

## 共用 Inspect 與來源

Session 提供 Inspect，宿主注入來源與寫入能力，不從 app 名稱推測可操作範圍。Parameters、Modules、Aliases 可選 Global；有作用中的 point 時也可選該 point。選 Global 不切換作用中的 point。已固定的來源與檔案重讀見 [ADR-0081〈外部改檔由 watcher 重載〉](0081-point-data-disk-sync.md#外部改檔由-watcher-重載)。使用者 2026-10-23 裁定 alias 表可存有序的 participants 名稱；依領域轉成 tone 索引是表單作者的工作，Inspect 不解讀 mux。Parameters 編輯元件值；Aliases 的語法見 [entry README〈Global 與 point alias 表〉](../../lib/zcu_tools/resources/entry/README.md#global-與-point-alias-表)；[ADR-0081〈Global 與 point alias 表〉](0081-point-data-disk-sync.md#global-與-point-alias-表)定義 alias 的用途與檔案版本。

`gui.session.library_entry.LibraryEntryForm` 用固定 capture 準備持久 Spec，回傳一筆包含名稱和 Spec 的結構變更。Inspect 將變更和原目的地交給 `gui.session.services.context.ContextService` 提交。ContextService 不接表單輸入，也不用宿主提供轉換 callback。改名不連帶改寫引用。寫入與發布順序依 [ADR-0081 的單檔提交規則](0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)。

**規則。** 本機持有 Measure 控制權時，Run 期間仍可編輯 Inspect。共用對話框中，Run 只鎖 Entry 與 SoC。Run 已固定本次設定，操作員可以為下次 Run 準備。遠端持有控制權時，本機 Inspect 唯讀。持有者與本機寫入的分工見 [ADR-0070〈RPC 與 GUI 寫入〉](0070-control-identity.md#rpc-與-gui-寫入)。

**依據。** 使用者 2026-12-15 裁定 Run 中保留本機 Inspect 編輯權。
