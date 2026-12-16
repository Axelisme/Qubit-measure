---
status: accepted
---

# 0090 — 工作文件內容的驗證與明確升級

## 資料表示與完整性

**規則。** 參數的 YAML、view 與 `DocumentStore` 的快照[不換算單位](../../lib/zcu_tools/resources/README.md#scope-差別)。實際單位見 [Lab 元件欄位](../../zcu_lab/README.md#component-欄位單位)。Lab component model 定義型別、預設與 extra 策略；組合根在啟動時顯式註冊 `ComponentRegistry`，不在 import 或 reload 時註冊。框架只消費宣告。Entry 讓值與 opaque metadata 在同一文件提交，不解釋 metadata；[Module Library](../../lib/zcu_tools/resources/context/README.md#module-library)只保存 Spec，不追查模組來源或 ledger。移動文件不會因作者來源失聯而清除資料。檔頭、forward minor 及 raw YAML 保留見 [entry〈保存與版本〉](../../lib/zcu_tools/resources/entry/README.md#保存與版本)，metadata 欄位見同頁[視圖與 metadata](../../lib/zcu_tools/resources/entry/README.md#視圖與-metadata)。同一次動作的單檔提交及 revision 見 [ADR-0081](0081-point-data-disk-sync.md#磁碟是真相記憶體是帶-revision-的快取)。

**依據。** 使用者 2026-10-13 同意參數的 metadata 可由 caller 更新；2026-10-23 裁定單檔提交，見[2026-10-23 的單檔提交裁定，早於 Library 來源規則變更](../discussions/2026-10-23-store-read-efficiency.md#結論)；2026-10-28 裁定[移除模組來源讀取條件的格式歷程](../storage-format-history/2026-10-28-remove-module-provenance.md#原因與依據)，取代 2026-10-15 來源找不到時清除 Library 條目的舊做法。Metadata 不該讓本來可以用的參數因無關來源而失效。

## Module metadata

**規則。** 量測摘要放在 `cfg_model` 的 module Spec，不掛在 component 或 slot。Slot 改綁後會指向另一個 module，留在 slot 上的數值看不出已失效。作者以有限 JSON mapping 保存摘要，內容隨 materialized cfg 進入 native 快照，供人查看；program 與 analysis 不依賴它。各實驗在自己的 guide 說明會寫哪些鍵。它不是 Library 來源、參數 metadata 或 Run metadata。可用的 Spec 與 JSON 值見 [cfg_model README 的 Module metadata 欄目](../../lib/zcu_tools/cfg_model/README.md)。

這類共用顯示欄位不影響執行或分析，且新舊 Native Load 都能讀前後的實驗 cfg 時，不升實驗 cfg 版號。這不是 Library reader 的相容承諾；實驗自己持久欄位的版本規則見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

**依據。** 使用者 2026-12-05 裁定[以 module 自己的 mapping 保存給人讀的資料](../discussions/2026-12-05-module-metadata.md)，避免每新增一個摘要鍵就遷移，也確認該次顯示欄位變更不升實驗 cfg 版號。

## 資料容器的讀取契約

**規則。** 讀者只開所需的檔案，選讀只驗自己要用的欄位和必要祖先，不因無關欄位錯誤而拒讀，也不要求舊欄位有相容別名或轉換。[開啟完整工作 Library](../../lib/zcu_tools/resources/context/README.md#module-library)則逐 root 驗證並隔離壞項；從量測檔選讀 Library 是按需驗證。實際用到壞值時要指出來源和欄位；可選功能可以不做，但要說明原因，不把壞值當空內容。這不放寬 header、適用的 schema 版本或路徑安全。只取 point 的特定有效值，或選讀舊分析成果，也依這個規則；若要種入一份完整 point，則走[文件與 seed 契約](../../lib/zcu_tools/resources/entry/README.md#文件與-seed)。Leaf 投影只保證該欄及祖先，跨欄位不變式要讀完整 component。完整投影、嚴格重載、寫入、seed 及 clone 仍各按 owner 的完整契約驗證。欄位 validator 和 default 的範圍見 [entry〈元件與定義〉](../../lib/zcu_tools/resources/entry/README.md#元件與定義)。Native 變數及 JSON 文件的選讀見 [ADR-0080〈選讀單一變數〉](0080-datafile-generic-container.md#選讀單一變數)；[Ledger 追加驗證](../../lib/zcu_tools/resources/entry/README.md#records-ledger)另有舊行與新事件的檢查邊界。

**依據。** 使用者 2026-10-26 要求量測與擬合分開，分析時才知道要組哪些記錄，不應先用完整 schema 排除尚可用的資料。使用者 2026-10-28、29 將同一原則明定為只檢查實際使用的資料。見 Git `c30bf2bbd`、`d0fe4fde9`。

## Component 文件版本與明確升級

**規則。** Global、point 與 entry template 用整份 component 文件的 `schema_version`，與 YAML 容器版本獨立。Lab 透過 registry 提供現行版本及升級命令，另交完整分類、各版驗證及純轉換給 `resources.parameter_upgrade`。Runner 管執行與 I/O；CLI 只組合這兩方。Runtime 只接受 lab 宣告的現行版本；缺版或不符就指向明確命令，不猜、不寫。新增有預設值的選填欄位不必升版，需要改寫舊文件的結構變更才加一步轉換。Lab 的現行版號見 [Component 定義](../../zcu_lab/components/README.md)，命令、備份及結果見[參數文件升級](../parameter-upgrades.md)。

**依據。** 使用者 2026-10-27 裁定整份文件定版、通用 runner 與 lab 步驟分開。這讓 runtime 不必維護多版相容讀法，舊資料仍有明確升級路徑。

## 失敗、路徑與遷移邊界

**規則。** 升級與讀取分開。Apply 升級先重讀、驗證及備份原 bytes，再原子替換單檔；單檔驗證或 I/O 失敗不改來源，並繼續處理其餘檔案，不承諾跨檔交易。逐檔升級的備份位置由 `resources.upgrade_backup` 統一決定，預設放資料專案旁，不放資料項目或工具 checkout 內。檔名改動與內容升級各有入口，互不代做；見[先改檔名再升級內容](../parameter-upgrades.md#先改檔名再升級內容)。

長期升級不依賴一次性的 `migrations/`。離線匯入可重用 lab 純轉換，先組完整文件、驗現行 schema，再發布；不讓框架猜 lab 欄位或接管舊工具的資料。離線驗證只查裝置名稱語法，不查連線中的裝置清單；實際操作才由取用端檢查裝置是否存在。C14、C16 禁止 framework 匯入 lab；C20、C21 禁止 lib 依賴 migrations 與 scripts，見 [ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)。舊 chip／qubit 目錄的資料搬移、路徑防護與清理由[離線遷移工具](../storage-migration.md)處理。

**依據。** 使用者 2026-10-28 裁定升級與遷移的備份放在資料項目外。2026-10-29 確認逐檔升級共用備份定位，並裁定[統一文件名](../storage-format-history/document-file-names.md)。[整樹遷移的備份](../storage-migration.md#正式執行與備份)由遷移工具自己定位，不走逐檔升級 helper。分開驗證、轉換與發布，不讓讀者把一次讀取變成對原檔的修改。
