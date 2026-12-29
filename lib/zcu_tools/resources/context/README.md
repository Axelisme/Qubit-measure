**讀者：** framework-dev、lab-author。讀寫 global 或 point 的 module library，並從固定 Spec 取得執行用 cfg。

# `zcu_tools.resources.context`

用 [ResultEntry.library](../entry/README.md#resultentrylibrary) 取得單一 scope 的 `ModuleLibrary`。Global 與 point 的選擇見 [ADR-0081](../../../../docs/adr/0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)，存檔與驗證的分界見 [ADR-0090](../../../../docs/adr/0090-working-document-validation.md#資料表示與完整性)。

## Module library

`library.yaml` 保存 `ModuleSpec` 或 `WaveformSpec`，不存執行用 cfg、asset bytes 或校準來源。Key 用 `component.name`，例如 `Q1.pi_amp`。同一元件的 module 和 waveform 共用名稱，種類看條目的 `type` 或 `style`，用 [`LibrarySnapshot.entry_kind`](library.py) 查。寫入時，若同名條目屬於別的種類（pulse、readout、reset、gate、waveform）就拒絕，見 [ADR-0072〈Library key 與 module slot〉](../../../../docs/adr/0072-module-boundaries.md#library-key-與-module-slot)。`gate/cz` 的兩支 pulse 必須 inline。若存成 library key，讀取隔離整個 gate，編輯拒絕，診斷指名條目與欄位。Readout 採 [ADR-0074 的平鋪 Spec](../../../../docs/adr/0074-flat-readout-module.md)。模組 `metadata` 的值由 [cfg_model](../../cfg_model/README.md) 定義，waveform 不收。YAML 日期若未用引號寫成字串，會使該條目無效。Classifier 隨各自 readout Spec 保存，不另開校準檔；缺 `classifier` 的條目不補寫。

[`open_library_store`](library_store.py) 的 docstring 列出讀取、無效 Spec、缺檔與 strict refresh 的行為。寬鬆讀取隔離單筆無效 Spec，`snapshot.invalid_entries()` 查 key 和原因；容器、檔頭、I/O 錯誤仍傳出。普通讀取、strict refresh 和空 edit 都不改 disk bytes。Header-only 文件表示空庫。

Writer 新建時寫 `zcu.module-library` 3.0；較新的 minor 及未知容器欄位保留。非空提交移除已略過的無效 Spec。2.x 檔依版本契約拒讀。要轉換舊副本，查歷史版本的[離線升級指令](../../../../migrations/README.md#ungroup-library-entries)。容器版號何時變更見 [ADR-0074〈表單與持久資料〉](../../../../docs/adr/0074-flat-readout-module.md#表單與持久資料)。

[`ModuleLibrary`](library.py) 的 `modules`、`waveforms` 各存自己的具名 Spec。直接改 handle 後用 `save()`，或在 `with library.edit()` 內修改，正常離開才提交。`snapshot()` 取已發布資料，draft 的 snapshot 則含該 draft 目前的寫入。單檔衝突、通知及快取沿用 [DocumentStore](../README.md#單檔交易)。缺檔時非空提交才建立；外部先建會報 `ConflictError`，可用 `refresh(strict=True)` 明確驗證並安裝外部檔。

[`copy_library`](library_store.py) 說明 seed 如何複製有效 Spec、如何處理不存在的來源及較新的 minor。只有 caller 自有、尚未發布的目錄可用 `create_empty_library` 明確建庫；不能用來覆寫既存檔，也不替讀取或空 edit 建檔。

## 固定 snapshot 與 cfg materialization

[`LibrarySnapshot`](library.py) 不重讀 library。Spec 查詢回未展開的 authored 內容；`get_module`／`get_waveform` 用固定 Spec 和顯式 asset capability 建執行用 cfg，缺引用或讀取失敗原樣傳出。Rename、replace 和 delete 產生新候選，不重寫其他條目的引用，也不 cascade。

`projection(segments)` 只驗選定 subtree，選完整 Spec 或元件則驗該層完整 model。`summary(describe)` 只驗要輸出的 scalar 和描述 sequence 所需的結構，不驗未輸出的元素。兩者都不展開引用、不讀資產。

量測檔中的 `LibraryContent` 是 opaque 內容；`LibrarySnapshot.from_content` 不預驗未用 Spec。查一個 key 才解碼，列 key 只讀各條目的 `type` 或 `style`。用到的區塊缺失、無效或屬於別的 major 版本就報錯，不轉換、不補空庫。不從目前 point 回填，見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

GUI 怎麼用固定 library 與 device snapshots 降低表單輸入，見 [Form adapter](../../gui/form_adapter/README.md)；Notebook 從固定 snapshot 取得成品後如何建 typed cfg、何時重捕捉來源與讀取 Run 前的裝置，見 [Notebook〈共用責任與目前邊界〉](../../notebook/README.md#共用責任與目前邊界)。
