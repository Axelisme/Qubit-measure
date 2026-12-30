---
status: accepted
date: 2026-10-22
---

# 0080 — datafile 通用容器

## 容器只認三種東西

**規則。** `zcu_tools.datafile` 依表示法分三個可空的命名空間。`vars` 保存陣列，`docs` 保存具名的有限 JSON object，`groups` 保存不透明的 HDF5 子樹。[Major 4](../../lib/zcu_tools/datafile/README.md#native-major-4獨立具名陣列)每份陣列各用一個 dataset，明寫維度和單位。座標不必附著在訊號下。容器檢查同名維度的長度，不解讀座標、量測、統計或具名文件的語意。`cfg`、`metadata` 和 `analysis` 的 schema 由 producer 與 consumer 約定。

**依據。** 使用者 2026-10-22 裁定以資料及 JSON 為核心。其他 repo 應能直接讀寫同一個格式，不必匯入本 repo 的實驗模組。使用者 2026-12-29 核准具名陣列的實作，保留沒有訊號的座標，也允許同一個陣列重複使用維度名稱。

## 版本與相容規則

**規則。** `format_version` 是容器版本，不是 producer 文件的版本。讀寫入口明示接受 `zcu.container` 的哪個 major，不從 dataset 或 group 的形狀猜測。`/vars/<name>` 從附軸 group 改為 dataset，舊 reader 無法沿原路徑讀取，因此使用新 major。Minor 只在各命名空間內加可選內容。往返保留同 major 的來源 minor、未知的具名陣列／文件／子樹，以及額外根屬性。實驗只收 major 4，讀寫入口不轉檔。舊版只由[離線遷移工具](../../migrations/README.md#convert-native-major-3-to-major-4)轉成 major 4，不能向現役實驗查詢舊規格。文件 schema 在文件內定版。入口對照見 [datafile〈Versions〉](../../lib/zcu_tools/datafile/README.md#versions)。

**依據。** 同 major 的保真規則來自 2026-10-22 的容器設計。使用者 2026-10-24 同意移除未用的 append 入口。使用者 2026-12-29 裁定全面切換至 major 4，以免每個實驗同時維護兩套宣告。

## 介面

**規則。** 公開接縫在 `zcu_tools.datafile`。`Container`、`load` 和 `save` 只表示 Native major 4，不提供帶版號的別名。寫入路徑由 caller 指定，不另設逐列 append writer。`validate_variable` 檢查附軸數值變數，供 Labber 與離線匯入共用。Major 4 由 `DataArray` 和容器驗證陣列的通用結構。單位換算及統計語意仍屬 experiment。入口與失敗範圍見 [datafile 讀寫及驗證介面](../../lib/zcu_tools/datafile/README.md#選擇讀寫入口)。

**依據。** 使用者 2026-11-23 追認共用 Variable 結構檢查；[Native 與 Labber 驗證範圍的取捨](../discussions/2026-11-22-amp-rabi-shot-moments.md#考慮過的選項與比較)解釋為何不複製 validator。使用者 2026-12-29 裁定，一般程式只支援一個 major，公開名稱不必再區分版本。

## 選讀單一變數

**規則。** `read_variable` 與 `load` 共用陣列解碼。它只讀指定的 `DataArray` 和必要祖先。壞 cfg 或損壞的座標不能阻擋合法 IQ 的讀取。`inspect` 只讀結構。光譜分析直接從完整容器選擇訊號與座標，讀檔端不組裝附軸變數。同理，`read_doc`、`read_docs` 可只讀指定 JSON，不替 caller 驗 experiment schema。選讀不保證整檔有效。各入口的錯誤範圍見 [datafile 的選讀介面](../../lib/zcu_tools/datafile/README.md#read_docread_docsread_variable-與-inspect)。

**依據。** 使用者 2026-12-02 覆核[窄選讀與重用同一解碼](../discussions/2026-12-02-native-sweep-identity-and-selective-read.md)，讓離線工具只查當下需要的資料，不增一套 reader 或通用 selector。使用者 2026-12-29 裁定，具名陣列是選讀單位，光譜投影歸分析端。

## 獨立性

**規則。** `.importlinter` 的 `datafile-standalone` 禁止 `zcu_tools.datafile` 匯入其他 framework packages。Fluxdep 的專用 reader 屬 `zcu_tools.gui.app.fluxdep.database`；`AnalysisDocument` 的內容屬 `zcu_tools.experiment.artifacts`。通用編解碼無須跟著專用文件演進。

**依據。** 使用者 2026-10-22 裁定 datafile 可由別的 repo 獨立匯入使用，不必載入本 repo 的其他框架模組。專用 schema 或 reader 跟著使用它的實驗及 app 演進，不把這些依賴帶入通用套件。

## 其他 package 的對應

通用容器不替宿主決定該選讀 metadata 還是交給 experiment 還原，瀏覽與 Load 的分界見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

## 衍生輸出的身分與命名

Labber codec 消費變數及 caller 明傳的 metadata，不解釋 native 文件或猜測檔名。[ADR-0063〈Run 輸出位置與 writer 權責〉](0063-persistence-ownership.md#run-輸出位置與-writer-權責)定義來源 Run 的歷史身分及檔名由誰決定；[Labber log 命名與 comment encoder](../../lib/zcu_tools/datafile/README.md#write_labber-與-encode_labber_comment)列出 caller 可明傳的資料。
