---
date: 2026-10-23
status: active
superseded_by: null
related:
  - docs/adr/0063-persistence-ownership.md
  - docs/adr/0067-gui-application.md
  - docs/adr/0068-remote-transport.md
  - tests/README.md
  - lib/zcu_tools/gui/remote/control_service.py
basis:
  - "repo@e837af2a014518320649dbc09646204274e9eede，已包含 library cleanup 的批次 provenance 查詢，尚未包含 writeback 分組提交、本次增量讀及已驗證快照快取"
  - "writeback 分組提交當時已裁定，後來由 base 02 實作並收集至 repo@fbd681a42dfa1f8e8d7bde31156841445cd50718，不屬於上述 e837 基準已實作的功能"
  - "2026-10-23 寫回延遲調查、使用者裁定與後續依賴存在性檢查、ledger 失效邊界的細化，原始工作檔未入庫；必要事實與判斷保留於本文，未引用外部來源"
---

# Store 讀取效率與寫入慣例

## 結論

使用者 2026-10-23 同意保留已裁定的 writeback 分組提交，再用 ledger 增量讀和已驗證快照減少重複 parse 與驗證；I/O 不搬離 owner thread。使用者同意相應的測試慣例、延遲診斷和由本篇保留設計快照。當時一次使用者動作對每份文件只交一筆交易，單項也走批次入口，不增加跨文件 rollback，不改成功前綴及錯誤契約。分組提交後來收錄於 `fbd681a42`。

使用者 2026-12-15 只放寬分組提交的一部分：同一次接受 Analysis 與 Post-Analysis 時，每份寫回對每份文件各寫一次，行為較容易預測和維護。見 [ADR-0008〈Writeback proposal 與提交〉](../adr/0008-cfg-editor-session.md#writeback-proposal-與提交)及 [ADR-0081 的單檔提交邊界](../adr/0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)。本文的 library provenance 清理和 ledger 查詢是當時的政策：使用者 2026-10-28 [移除 library 來源限制](../storage-format-history/2026-10-28-remove-module-provenance.md#原因與依據)，2026-12-15 [限制 ledger 只作紀錄](../adr/0091-records-ledger.md#ledger-只作紀錄)。

## 為什麼批次提交還不夠

調查用有 100 筆歷史的合成專案比較單項 `set_module` 與多項寫回。逐項提交反覆開檔和驗證，library 的本地來源驗證又要查 ledger。歷史愈多，單項寫入也要付出更多讀取成本。調查基準 `e837af2a0` 已把 provenance 查詢合批，尚未實作分組提交。當時 YAML bytes 相同可以省 parse，但仍重跑 Pydantic、cleanup 和完整來源驗證；ledger 也仍重 parse 已讀的歷史。因此保留分組提交，另減少每次讀取的工作。

## 只讀新增歷史，重用有效文件

- Ledger 採 append-only。查詢記住 byte offset 和 `event_id` 索引，只 parse 新增尾段。後續細化用前 4096 bytes、裝置和 inode、是否縮短、同大小時的 `mtime_ns`、以及上次 offset 前最後一行檢查失效。比對不符就整份讀。每次 hash 全檔會使 I/O 隨歷史增長；增量方式也不保證抓到 inode、prefix 和舊尾行不變的中段改寫加增長。要驗整份歷史，當時另提供強制重讀入口。
- DocumentStore 先 stat，再讀完整 bytes 並計算 hash。同內容可以省下 YAML parse、Pydantic、cleanup 和完整 validate；內容不同就重驗並清理。當時 library 即使 bytes 未變，owner 仍用 ledger 索引及 attachment stat 檢查快照引用的所有來源是否還在，不重驗未變 library 或附檔內容。任一依賴缺失就回到完整驗證、清理、備份和報錯；不存在的本地事件仍移除所屬 root，缺附檔仍在當次讀取失敗。全量重驗太貴，但只比 hash 會延後已失去來源的 root 清理，也不再保證當次就報附檔錯誤。快取不吞 ledger schema、附檔或 I/O 錯誤，不改 lock 範圍。

## 量測工作量，另外診斷延遲

搬到 worker 雖會減少直接占用 owner thread，但要重設計併發、發布和衝突處理，因此當時不加 worker 或另一份可寫快照。也不只調高 timeout，那只會讓 caller 等更久，找不到慢 method。使用者同意由[共用 remote dispatcher](../../lib/zcu_tools/gui/remote/control_service.py)記 warning。當時只計 owner handler 本身，超過 500 ms 不論成功或拋錯都向 GUI log 記 method 和毫秒耗時。不含排隊、權限檢查、回覆處理或 off-main handler；10 s request timeout 不改，不取消、重試或回滾。

回歸測試改看合成資料下的工作量，不按秒數斷言。CPU 負載、檔案快取和平行測試都會影響耗時。現行[測試慣例](../../tests/README.md#測試成本)區分工作量回歸與離線計時；應用查詢受 [ADR-0091〈Ledger 只作紀錄〉](../adr/0091-records-ledger.md#ledger-只作紀錄) 約束。

## 當時的驗收與依據

驗收目標是 100 筆歷史與乾淨專案的單項 `set_module` 耗時差小於 2 倍，另留 24 項寫回的 old／new 記錄。兩邊用同一 harness、相同資源配置，同輪背靠背跑。本文沒有記目標已通過。文件 hash 仍付出整份讀取成本，增量索引占記憶體，當時的 library 依賴檢查也隨來源數增加；若 warning 仍顯示 owner 長時間被占用，先查剩餘成本，不視為改併發模型的授權。

延遲調查、裁定與後續細化的原始工作檔未入庫。當時的接縫在 `resources.context.library_store`、`RecordsLedger` 和 `DocumentStore`；現行工作文件的驗證與升級見 [ADR-0090](../adr/0090-working-document-validation.md)，ledger 檔案接縫見 [entry README〈Records ledger〉](../../lib/zcu_tools/resources/entry/README.md#records-ledger)，owner 與 remote 分工見 [ADR-0067](../adr/0067-gui-application.md#session狀態與協作)及 [ADR-0068](../adr/0068-remote-transport.md#分層與連線)。
