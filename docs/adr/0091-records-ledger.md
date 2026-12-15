---
status: accepted
---

# 0091 — Ledger 只記已發生的事實

## MCP call log 與 ledger

**規則。** MCP call log 是可停用或截斷的 best-effort 除錯紀錄，不併入 ledger，也不證明事件或輸出已提交。Ledger 只標操作的發起端，不保存或依賴 call ID。Call log 不提供跨檔原子性、fsync 或掉電保證。

**依據。** 使用者 2026-10-08 裁定去掉跨層 call ID。可丟棄的除錯紀錄不能成為持久證據，傳 ID 只會讓 MCP、GUI 和 ledger 耦合。

## Ledger 只作紀錄

**規則。** 整個 repo 的程式只追加事件，不讀 ledger 決定行為、顯示或回傳。`RecordsLedger` 追加前驗證既有行、測試驗證寫入，以及人或 agent 直接看該 entry 的 `records/ledger.jsonl`，不受此限。Ledger 的程式讀取入口只供前兩項使用，不是其他模組的資料介面。[Entry 的 Records ledger](../../lib/zcu_tools/resources/entry/README.md#records-ledger)定義事件和驗證接縫。

Run 的身分及時間來自 `data.h5`；輸出路徑見實際產物。Results browser 和 `results.list` 沒有可用的 native metadata 時，仍可列可讀的圖或分析，身分留空，不查 ledger 或猜目錄名。[ADR-0092〈Results browser 唯讀檢視〉](0092-experiment-figure-presentation.md#results-browser-唯讀檢視)定義該檢視；[Measure Results index](../../lib/zcu_tools/gui/app/measure/services/README.md#results-index)是掃描入口；[Saved results](../../lib/zcu_tools/gui/app/measure/remote/README.md#saved-results)說明 RPC 投影。Acquired 可早於產物保存，不為此建立 Run 目錄或另存 cfg。Measure 的追加時機見 [services〈Run 證據〉](../../lib/zcu_tools/gui/app/measure/services/README.md#run-證據)；[ADR-0066〈取消與互動〉](0066-operation-lifecycle.md#取消與互動)說明追加失敗時為何不補寫。設定正本見 [ADR-0063〈設定快照與 acquired 事實〉](0063-persistence-ownership.md#設定快照與-acquired-事實)。Accepted 記接受提案，不證明後續寫入成功；提交與收據見 [ADR-0008〈Writeback proposal 與提交〉](0008-cfg-editor-session.md#writeback-proposal-與提交)。

`resources.record_table` 保存作者組裝的量測內容，另依 table binding 標識元件，不與事件 ledger 或其附件共用行格式。擬合才依需要組合記錄，量測端不替之後的分析預定欄位。事件不定義量測欄位，record 也不拿 ledger 證明座標或校準；見 [RecordTable 的保存契約](../../lib/zcu_tools/resources/record_table/README.md)及 [Lab adapter 的取樣裁定](../../zcu_lab/v2/measure-authoring.md#record-policy)。

**依據。** 使用者 2026-10-14 裁定設定快照的正本不放 ledger；[當時的 artifact 取捨紀錄](../discussions/2026-10-14-artifact-persistence.md)，2026-10-25 裁定量測紀錄的內容由 adapter 組裝。使用者 2026-12-15 將 ledger 限定為紀錄；新功能需要 ledger 裡的資訊時，找該資訊的正本，或先問使用者。
