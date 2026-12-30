---
status: accepted
---

# 0063 — Run 歷史資料的身分、快照與保存

## 保存目的與 owner

**規則。** 保存按用途分工，不設一個替各 owner 決定內容及路徑的 service。原生 `data.h5` 是單次 Run 的正本。實驗只讀寫 Native major 4。`RunSpec` 宣告實驗身分及 Result、cfg 型別。`BaseResult.save()` 和 `BaseResult.load()` 依 [Result 欄位宣告](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)轉換具名陣列。`zcu_tools.datafile` 的責任見 [ADR-0080 的通用容器邊界](0080-datafile-generic-container.md#容器只認三種東西)。Native writer 與 Labber writer 消費同一份準備好的資料，互不讀取對方的輸出。Notebook 與 GUI Load 讀 native；Labber 是供 Log Browser 用的衍生輸出。舊資料轉換走[按資料狀態選擇離線遷移工具](../../migrations/README.md#choose-a-migration)，不在 Load 猜格式。

Reader 先辨認產物種類，再依該種類的版本及完整性規則讀取，不猜舊 shape 或單位。跨輪資料按各 workflow 的 layout 讀取，不因同為 HDF5 就當作單次 Run；Grouped Labber 的版本辨識見 [grouped reader](../../lib/zcu_tools/datafile/grouped.py)。[ADR-0062](0062-experiment-workflow.md#iteration-目錄與保存責任) 定義 engine 管的提交紀錄、作者管理的產物與每輪目錄。[ADR-0066〈取消與互動〉](0066-operation-lifecycle.md#取消與互動) 定義單次 Measure Run 的終局，以及收尾失敗後哪些結果可留待 Save。

**依據。** 使用者 2026-10-14、2026-10-15 裁定量測正本與 Labber 的用途；[Load 的後續修正](../discussions/2026-10-14-artifact-persistence.md#後記2026-10-15)說明 Load 與 Inspect 的分工。保存正本與衍生格式分開，Labber 的版面限制就不會反過來改變 Result。使用者 2026-12-29 裁定全部實驗改用具名陣列。現役實驗只維護自己的 Result 宣告，不再為離線工具保留舊格式。

分析步驟之間用[各自的結果檔](../../lib/zcu_tools/resources/README.md#entry-分析格式檔)交接。結果檔只存擬合值，不存量測樣本陣列或稠密擬合曲線；樣本留在 records，曲線由擬合值重算。

## 設定快照與 acquired 事實

**規則。** `docs/cfg` 是設定快照的正本，`vars` 保存量測資料及實際掃描軸。[ADR-0091〈Ledger 只作紀錄〉](0091-records-ledger.md#ledger-只作紀錄)定義 acquired 與設定快照的分工。

Run 的身分、時間及完成度是當次量測的事實。歷史欄位缺值的表示見[Storage migration〈Native 歷史證據〉](../storage-migration.md#historical-native-evidence)。不從檔名、mtime 或 run ID 補造，也不加遷移來源標記。`RunRecord.metadata` 是中立 JSON，對應 `docs/metadata`，不固定為 `RunMetadata`。Experiment producer 與 reader 以具名 schema 驗證所需內容；Save 完整驗證但保留原 JSON 的欄位。這讓底層 record 不依賴 experiment schema，也不替資料作者丟掉額外內容。

GUI Run 固定當時的文件組。參數、Library Specs 與使用的 alias 表保留在 `ParameterSnapshot`，`RunSnapshot.roles` 記本次解析後的名稱，不展開取代原表。Notebook 的 `save_run` 從指定文件組取已提交的內容；一次性 alias 覆寫只改本次觀察，不改原檔。它們共用 [ADR-0081〈Global 與 point alias 表〉](0081-point-data-disk-sync.md#global-與-point-alias-表)所指的 entry 解析器。歷史分析使用自己的 capture；缺快照時用空環境。GUI Apply 的目的地另依 [ADR-0008](0008-cfg-editor-session.md#writeback-proposal-與提交)〈Writeback proposal 與提交〉選定。

Device snapshot 記 Run 開始前已連線裝置的觀察，不是 Run 後的即時 cache。觀察失敗不以舊值補足；掃描與 Save 都不重讀。Cfg 和掃描軸記量測輸入；GUI 與 Notebook 的取值時機、無裝置與缺觀察的區別，見 [experiment 資料介面的兩個 capture 入口](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)。

**依據。** 使用者 2026-10-14 裁定設定快照的位置；2026-10-19 同意歷史時間和完成度可未知、不加遷移來源標記（見 Git `b1956e3db`）；2026-10-28 裁定 Load 不依賴原 entry 或 point，缺快照仍可分析。2026-11-01 裁定 record 保持中立、保留原 metadata 欄位；2026-12-15 確認具名驗證屬於 experiment。使用者 2026-12-12 裁定 Notebook 與 GUI 存檔使用同一套 alias 規則。

## Run 時固定值

**規則。** Run 時才確定且不隨格點變的值屬於 Result，不是使用者輸入或標準 Run metadata。Native major 4 把固定值存於 `/vars`，與其他 Result 陣列走同一份宣告。分類欄保留當次有序類別；只有當次校準提供讀錯機率表才保存。缺必填陣列就拒讀，缺選填陣列就還原為 `None`。見 [experiment 的資料宣告](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)。

**依據。** 使用者 2026-11-24 裁定 major 3 [另設文件](../discussions/2026-11-24-run-values-native-document.md)及缺值與離線匯入規則。使用者 2026-12-27 裁定類別以文字清單跟著資料存檔，不用數字代碼。使用者 2026-12-29 核准 major 4 統一用具名陣列保存固定值，避免再宣告一次。

## Entry 的目錄

**規則。** Entry 目錄按用途分：設定、工作點、樣本、分析結果、workflow 和查閱用的紀錄。最上層的項目是固定名單，新增前先問使用者。名單和各位置的內容見 [entry〈目錄結構〉](../../lib/zcu_tools/resources/entry/README.md#目錄結構)。

樣本是分析的輸入，流水帳只供查閱，所以分放 `samples/` 和 `records/`。程式中的名稱仍是 record，因為框架不解讀樣本的內容。分析結果和圖收在 `analysis/<種類>/`，新增一種分析不會多出最上層資料夾。以前樣本、流水帳附件和匯入報告都在 `records/`，每種分析各占一個最上層資料夾，看目錄分不出哪些檔要拿來分析。

程式不讀舊位置，由[離線工具](../../migrations/README.md#move-old-entries-to-the-current-layout)搬移。

**依據。** 使用者 2026-12-31 裁定。

## Run 輸出位置與 writer 權責

**規則。** Entry 依 `result/<name>/` 定位，不用 UUID。Database 是同名的輸出位置，不決定 entry 存在，也不隨 entry 改名。同名 Database 已有資料就照用，不加另一套綁定或復原規則。Point 表示該實驗語意下環境參數一致的單位；不要求被掃參數固定，例如 flux sweep 的 flux 不決定 point 身分。

單次 Run 的存檔位置只算一次。按 Run 時固定 entry、工作點、開始時間、run ID 和檔名前段；量完由 [`SaveLayout`](../../lib/zcu_tools/resources/entry/README.md#savelayout) 算出各檔路徑，之後不重算。預告、Save 和重存用同一組路徑，預告不建立目錄。重存覆寫同一份，Labber 也一樣：資料夾取量測開始那天，檔內時間也是開始時間。GUI 在按 Run 時就拒絕不合法的檔名前段，不開始取數。檔案只放在 entry 的 Database 目錄，不在工作點目錄另放圖副本。

開啟的檔案由使用者管理，框架不改它。新的分析和圖寫在那個檔旁邊，不寫 Labber 或 ledger，註解只能看。所以打開從別處複製來的檔再存，不會覆寫本機 entry 裡的同一個 Run。

檔名前段由 adapter 或 Notebook／workflow 的 caller 決定，框架接上完整 run ID。兩個 Run 用了同一個前段，也不會互相覆寫。註解只屬於一個 Run，和數據一起存在 `data.h5` 的 `docs/comment`；`docs/metadata` 量完就不再改。

`experiment.artifacts` 只認得名字、路徑和寫檔函式，不解讀內容，由 GUI、Notebook 和 workflow 匯出共用。每個檔先寫到暫存檔，寫完才替換正式檔，所以重寫失敗時舊檔仍完整。一個檔失敗不擋其他檔。能存哪些種類的檔由框架固定，見 [experiment〈保存一組產物〉](../../lib/zcu_tools/experiment/README.md#保存一組產物)；實驗作者只交內容。Caller 在寫完檔後追加 ledger，追加失敗不回滾已寫的檔。保存不改 acquisition 時間或完成度，也不承諾跨檔交易或掉電復原。GUI 列出哪些檔、何時拒絕 Save，見 [Measure artifacts](../../lib/zcu_tools/gui/app/measure/artifacts/README.md#輸出規劃)。

**依據。** 使用者 2026-10-20 裁定 Database 只作輸出，不隨 entry 改名。2026-10-28 裁定以 Result 位置識別 entry、不用 UUID。2026-10-29 確認 global 也能 Run、Save，且首次 Save 前能預覽。使用者 2026-12-30 裁定位置只算一次、重存覆寫、框架接 run ID、開啟的檔案不改、取消圖副本，以及存檔層只認得名字、路徑和寫檔函式。先前每次存檔都用當下時間重算位置，同一個 Run 重存會多出 Labber 檔，還可能放進另一天的資料夾；由 adapter 接 run ID 時，漏接就會讓兩個 Run 共用檔名。

## 失敗、路徑與遷移邊界

Native writer 驗後寫 caller 指定的 exact path，不把格式錯誤降成 defaults。讀取不觸發 autosave 或遷移；舊資料由使用者經離線工具處理。UI 偏好的 [SingleFileCaretaker](../../lib/zcu_tools/gui/session/README.md#程序偏好與保存) 是不同契約。Apply 的成功前綴、逐項確認值與 accepted 事件另見 [ADR-0008](0008-cfg-editor-session.md#writeback-proposal-與提交)〈Writeback proposal 與提交〉。

## 歷史 Load 與 cfg 版本

**規則。** GUI、Notebook 與 workflow 都先按檔頭判定 Native major 4。檔頭不符就拒讀，不依陣列形狀選解碼器。這項限制也適用於只讀 metadata 和 cfg 的索引。Load Data 將任意選檔與目前 entry 的 run 清單分開；清單只把 native metadata 投影成候選，能列出不等於能 Load。歷史瀏覽的資料來源見 [ADR-0092〈Results browser 唯讀檢視〉](0092-experiment-figure-presentation.md#results-browser-唯讀檢視)，cfg 投影見 [Measure 的檔案索引](../../lib/zcu_tools/gui/app/measure/results.md#results-index)。GUI 還原見 [Measure services〈Run／Load 與 pane 提交〉](../../lib/zcu_tools/gui/app/measure/services/README.md#runload-與-pane-提交)，Notebook 還原見 [Notebook〈共用實驗入口〉](../../lib/zcu_tools/notebook/README.md#共用實驗入口)。Load 不回填表單，不從目前環境補 cfg，不回寫 metadata 或補寫 acquired。

結果仍相容但 cfg envelope 內的具體 cfg 不相容時，保留 Result 與 metadata，回報 cfg 不可用；需要 cfg 的操作明確拒絕。缺失或損壞的 cfg envelope 不等於具體 cfg 不相容。實驗自身持久欄位改名或移除升 major，不加別名或遷移。若須保留舊 Run 依原 cfg 重新分析的能力，先不改名，另行裁定相容方案。結構不變但新 writer 可寫出舊 validator 拒絕的值時升 minor。新 writer 對每份 cfg 都用新 minor，不依當筆值選版號。新版仍讀舊合法值，舊版也不只因 minor 不同就拒絕。與執行無關的共用 module 顯示欄位另見 [ADR-0090〈Module metadata〉](0090-working-document-validation.md#module-metadata)。

Native 與 Labber 分開宣告所需變數及匯出選集。Labber 可以選用 Native 變數，也可以由實驗從同一個 Result 推導匯出通道，兩者互斥。推導只在匯出時執行，失敗不阻擋有效的 Native 保存。通用容器不解讀實驗統計量。實驗層驗所有要保存的 native 變數，未選入 Labber 的也不略過；Labber 預設要求 common grid；異質 grid 必須由實驗明示，不能為修正一個匯出個案而放寬其他實驗的檢查。除已裁定的整體換版外，要更改結果格式而不支援舊檔，須先確認該家族只有模擬測試資料。無法確認時先問使用者。原檔不動。完整驗證、缺 cfg 時的可用入口與選集宣告，見 [experiment 資料介面](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)。

**規則。** [Native 3 轉檔](../../migrations/iq_native.py)遇到同時保存平均 IQ 與選填六矩的舊資料時，逐點判定來源。有實收發數和總和時，[平均 IQ](../../zcu_lab/v2/support/iq_mean.py)從總和重算，不以差值大小決定是否採用。零發的平均是 NaN。沒有總和的點保留原有平均，不補矩。分析和 Labber 匯出使用同一份平均。

**依據。** 使用者 2026-12-29 裁定新舊檔用同一份總和計算平均與矩，不因原存平均的差異切換來源。

**規則。** [One-tone 窄掃](../../zcu_lab/v2/onetone/README.md#freq-的統計與保存)只存同批 shots 的總和，平均由總和推導。僅有平均的舊檔由歷史 checkout 提供[離線重分析](../../migrations/README.md#reanalyze-mean-spectra-offline)，一般 Load 不猜發數或補二階矩。

[TwoTone Gain Amp Rabi 與其校準 workflow](0092-experiment-figure-presentation.md#能推導的誤差棒都畫)也只從總和取平均。只有平均的舊檔離線轉成 major 4 時，[每點寫成值等於平均的一發](../storage-format-history/2026-12-29-gain-amp-rabi.md#舊檔怎麼讀)，並在檔案裡註明發數是補的。其他實驗不比照。

**依據。** 使用者 2026-12-29 裁定保留無法還原的原檔，退役只服務舊格式的離線分析工具，見[基準變更](../storage-format-history/2026-12-30-migration-baseline.md)。使用者 2026-12-27 裁定窄掃只保留一份數值來源，並准許實驗宣告衍生的 Labber 通道。使用者 2026-12-29 核准 Gain Amp Rabi 和共用校準只讀新格式。使用者 2026-12-30 裁定純平均舊檔補一發後轉檔，不再匯出 CSV。使用者 2026-10-14、2026-10-15 裁定[優先保留有效資料且不回填表單的 10-15 後記](../discussions/2026-10-14-artifact-persistence.md#後記2026-10-15)。使用者 2026-11-19 裁定[實驗欄位改名不保相容別名](../discussions/2026-11-20-experiment-naming-and-display.md)；2026-11-24 追認 designer 為五個掃頻入口採用 minor 的代裁。[掃頻 drive 的 minor 版本取捨](../discussions/2026-11-24-swept-drive-cfg-minor.md)說明值域擴張的先例。使用者 2026-10-16 裁定原 cfg 可離線讀、不加 GUI 入口，見 Git `b6fbfa57c`。使用者 2026-10-19 裁定 Labber 匯出問題單獨修，不改其他實驗的檢查。使用者 2026-11-22 界定[只有模擬資料的例外](../discussions/2026-11-22-two-qubit-native-axis-cutover.md)，2026-11-23 追認[單一 spec 與獨立的 Labber 選集](../discussions/2026-11-22-amp-rabi-shot-moments.md)。

### Workflow 舊 trace 的接納

**規則。** 重新匯出時，[`export.load_trace`](../../lib/zcu_tools/experiment/workflows/export.py) 預設只接納 `complete`。Workflow 作者可明確接納 `stopped`；`partial` 與 `unknown` 一律不接納。這些值記量測的完成狀態。開始時間是另一欄，仍可未知。

**依據。** 使用者 2026-12-15 裁定，未找到既有使用者裁定時，以現行程式校正文檔。
