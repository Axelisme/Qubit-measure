---
status: accepted
date: 2026-10-22
---

# 0080 — datafile 通用容器

## 容器只認三種東西

**規則。** `zcu_tools.datafile` 依表示法分三個命名空間：`vars` 是附軸的數值陣列，`docs` 是具名的有限 JSON object，`groups` 是不透明的 HDF5 子樹。三者都可空。容器驗表示法，不解釋 `cfg`、`metadata` 或 `analysis` 的意思；命名及具名驗證是 producer 與 consumer 的約定。量測與分析可共用容器，不必讓分析填一個沒有意義的 cfg。陣列 dtype、`GroupSource` 與各命名空間的輸入驗證見 [datafile〈Container〉](../../lib/zcu_tools/datafile/README.md#container)。

**依據。** 使用者 2026-10-22 裁定以資料及 JSON 為核心。其他 repo 應能直接讀寫同一個格式，不必匯入本 repo 的實驗模組。

## 版本與相容規則

**規則。** `format_version` 是容器版本，不是 producer 文件的版本。Reader 只接受 `zcu.container` major 3；minor 只在各命名空間內加可選內容，往返保留同 major 的來源 minor、未知的具名變數／文件／子樹，以及額外根屬性。要變更文件 schema，在該文件內定版，不由 datafile 轉換。盤上版本與保真細節見 [datafile〈Versions〉](../../lib/zcu_tools/datafile/README.md#versions)。

**依據。** 同 major 的保真規則是 2026-10-22 容器設計的一部分。使用者 2026-10-24 同意移除未用的 append 入口及不支援的舊 reader。僅接受 major 3 的具體 reader 契約經使用者 2026-11-18 過目；該次過目屬建議，不另視為裁定。

## 介面

**規則。** 公開接縫在 `zcu_tools.datafile`。整份讀寫共用 `Container`，寫到 caller 指定的路徑，不另設逐列 append writer。單一變數的結構由 `validate_variable` 檢查，native、Labber 與 experiment 可共用同一檢查，不重寫它；單位及統計語意仍屬 experiment。入口與失敗範圍見 [datafile 讀寫及驗證介面](../../lib/zcu_tools/datafile/README.md#選擇讀寫入口)。

**依據。** 使用者 2026-11-23 追認共用 Variable 結構檢查；[Native 與 Labber 驗證範圍的取捨](../discussions/2026-11-22-amp-rabi-shot-moments.md#考慮過的選項與比較)解釋為何不複製 validator。

## 選讀單一變數

**規則。** `read_variable` 共用整檔 Load 的變數解碼，只驗所選變數及必要祖先。壞 cfg 不能阻擋合法 IQ 與座標的讀取。同理，`read_doc`、`read_docs` 可只讀指定 JSON，不替 caller 驗 experiment schema。選讀不保證整檔有效。各入口的錯誤範圍見 [datafile 的選讀介面](../../lib/zcu_tools/datafile/README.md#read_docread_docsread_variable-與-inspect)。

**依據。** 使用者 2026-12-02 覆核[窄選讀與重用同一解碼](../discussions/2026-12-02-native-sweep-identity-and-selective-read.md)，讓離線工具只查當下需要的資料，不增一套 reader 或通用 selector。

## 獨立性

**規則。** `.importlinter` 的 `datafile-standalone` 禁止 `zcu_tools.datafile` 匯入其他 framework packages。Fluxdep 的專用 reader 屬 `zcu_tools.gui.app.fluxdep.database`；`AnalysisDocument` 的內容屬 `zcu_tools.experiment.artifacts`。通用編解碼無須跟著專用文件演進。

**依據。** 使用者 2026-10-22 裁定 datafile 可由別的 repo 獨立匯入使用，不必載入本 repo 的其他框架模組。專用 schema 或 reader 跟著使用它的實驗及 app 演進，不把這些依賴帶入通用套件。

## 其他 package 的對應

通用容器不替宿主決定該選讀 metadata 還是交給 experiment 還原，瀏覽與 Load 的分界見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

## 衍生輸出的身分與命名

Labber codec 消費變數及 caller 明傳的 metadata，不解釋 native 文件或猜測檔名。[ADR-0063〈Run 輸出位置與 writer 權責〉](0063-persistence-ownership.md#run-輸出位置與-writer-權責)定義來源 Run 的歷史身分及檔名由誰決定；[Labber log 命名與 comment encoder](../../lib/zcu_tools/datafile/README.md#write_labber-與-encode_labber_comment)列出 caller 可明傳的資料。
