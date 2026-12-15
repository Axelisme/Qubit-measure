---
status: accepted
date: 2026-10-23
---

# 0081 — Global 與 point 工作文件的磁碟同步

## 同一種資料不因 global 或 point 分兩套

**規則。** Global 與 point 共用參數、library、aliases 的型別和入口。只在 point 使用的欄位保留為共用型別的選填欄位；文件本身格式不同才另設型別，例如 `EntryTemplate`。`point=None` 選 global；選 point 就整組切換，不逐名回退。Focus 在 ContextService 或 Notebook caller，不是底層 view 的型別。文件組型別、檔名與 seed 見 [entry 的文件接縫](../../lib/zcu_tools/resources/entry/README.md#文件與-seed)。Point availability 只判參數文件是否可讀及結構版本可用，不預驗每個元件、library 或 aliases；它不是 Load、Save 或直接切換的額外放行條件，見 [Session 的可用工作點](../../lib/zcu_tools/gui/session/README.md#contextsession-environment-與-run-snapshot)。一般驗證層次見 [ADR-0090](0090-working-document-validation.md#資料容器的讀取契約)。

**依據。** 使用者 2026-10-29 裁定整組切換、沒有個別 fallback；2026-11-16 裁定[中立型別和共用文件組](../discussions/2026-11-17-global-point-parameter-types-and-document-set.md)，2026-11-17 追認切回 global 的入口。不為管理層的 focus 複製儲存介面。選填欄位與不同格式的例外，見當時 ADR-0063〈同一種資料不因 global 或 point 分兩套〉（Git `6a3cae3d6`）。

## Global 與 point alias 表

**規則。** Alias 是工作焦點，不是元件事實。各 scope 的 `aliases.yaml` 保存有序 mapping 及其連結，不另維護一份可寫入的列清單。Inspect 草稿可暫時容納重名列，提交的 mapping 不可重名。檔內不保存展開後的名稱。展開結果會隨參數變，提早寫回會使兩檔失去同步。`resources.entry.AliasTable` 擁有語法和解析；session 安裝同一次觀察到的表或錯誤，實際用到壞表才報錯，不等同空表。Revision 表示觀察到的 bytes，不證明表可用。這個隔離只適用開啟與 capture，不放寬嚴格重載或提交。語法與連結見 [entry〈Global 與 point alias 表〉](../../lib/zcu_tools/resources/entry/README.md#global-與-point-alias-表)，安裝觀察值與錯誤見 [Session〈Alias 的工作焦點〉](../../lib/zcu_tools/gui/session/README.md#alias-的工作焦點)。歷史 Run 記錄的表與解析結果不跟著修復更新，見 [ADR-0063](0063-persistence-ownership.md#設定快照與-acquired-事實)。

**依據。** 使用者 2026-10-20 裁定獨立 alias 檔，2026-10-29 確認隔離錯誤及 observed revision。使用者 2026-12-12 裁定語法 owner 移至 entry，取代[把語法留在 GUI 的選擇](../discussions/2026-11-17-alias-file-cached-observation.md#後記)。Notebook 不靠 alias 找元件，但存檔需與 GUI 一致，不能依賴 GUI 才能解同一張表。

## 磁碟是真相，記憶體是帶 revision 的快取

**規則。** Writer 先驗證並原子提交單檔，再更新 cache 和 revision、發布結果；不能先安裝後補寫。一次使用者動作對每份文件提交一次，不提供跨檔交易、fsync 或掉電保證。Notebook 可在文件 handle 暫存變更，明確 `save()` 或正常離開 edit 區塊才提交；量測存檔看已提交快照。外部編輯器仍可直接改檔，磁碟候選和已安裝快取可能暫時不同。操作見 [entry 的 Notebook 文件組](../../lib/zcu_tools/resources/entry/README.md#notebook-文件組)及 [session 的 Inspect 編輯入口](../../lib/zcu_tools/gui/session/README.md#inspect-的編輯與範本)。[ADR-0089〈共用 Inspect 與來源〉](0089-inspect-document-commit.md#共用-inspect-與來源)定義 Inspect 與文件 owner 的分工。

**依據。** 使用者 2026-10-23 認為讓 agent 直接改檔的同步方案可行，並同意[單檔批次提交](../discussions/2026-10-23-store-read-efficiency.md#結論)，2026-10-29 確認 global 和 point 都 write-through。記憶體先寫會讓外部讀到舊值，下次保存也可能蓋過外部編輯。使用者 2026-12-11 裁定 Notebook 可先完成多次賦值，不必逐次發布。

## 外部改檔由 watcher 重載

**規則。** GUI 用同一批次 watcher 看已安裝文件，包括選 point 時仍可由 Inspect 改的 global 組。Hash 不同才重讀。Session 先嚴格驗證再安裝，包括整份候選 Library 的 Specs；aliases 另開候選，不在已安裝的 AliasFile 上原地 refresh。去抖減少讀到半檔的機會；無效候選留在磁碟，舊 cache 不變，Inspect 顯示受影響檔案與原因。只重載非作用中 global 不推進 active content；重載也不換既有 tab capture，Refresh／Reset 的 capture 分工見 [ADR-0065〈固定來源與 Form library key〉](0065-cfg-editing.md#固定來源與-form-library-key)。[Session 的重讀契約](../../lib/zcu_tools/gui/session/README.md#檔案重讀與-revision)區分公開狀態、已安裝文件與候選。

Holder 是唯一寫入控制權，見 [ADR-0070](0070-control-identity.md#owner-與身份)的單一 holder 規則。Agent 非 holder 時不可重載；人持有時 watcher 只提示，不代人安裝。Inspect 草稿帶原 revision；衝突可重載或保留草稿。表小，重做比維護自動合併簡單，也不會猜錯。快取更新和表單草稿不是同一件事，草稿的處理見 [ADR-0089〈Library 與 Inspect〉](0089-inspect-document-commit.md#library-與-inspect)。

**依據。** 使用者 2026-10-29 裁定 global 與 point 要有相同偵測行為並監看所有已安裝檔，偏好批次監看，但實作方式留給 agent；2026-11-18 過目外部改檔與快取的補充條文，仍視為建議。使用者 2026-12-12 移轉語法 owner 時保留候選准入，避免檔案物件與 session 表先後分離。

## Agent 直接讀寫檔案

**規則。** Agent 改 parameters、library、aliases 一律改檔再呼叫 `context.reload(path, expected_revision)`，不另開持久編輯 RPC。Reload 接受已安裝文件的位置與原已安裝 revision，依 holder、revision 與內容驗證決定是否安裝；修復壞 alias 也用原觀察 hash，不增例外入口。Agent 的編輯分工見 [ADR-0075〈Agent 編輯規則〉](0075-agent-interface-layers.md#agent-編輯規則)及 [Measure MCP 的作用中文件版本與已安裝文件的重載條件](../../lib/zcu_tools/mcp/measure/README.md#point-檔案讀寫)。

**依據。** 使用者 2026-12-05 裁定[持久工作文件只留檔案入口](../discussions/2026-12-05-agent-edit-contract.md)，2026-12-15 解決 ADR 間不同寫法時確認。用同一份 schema 和同一次 owner 准入，不為方便 agent 再維護另一個持久寫入介面。
