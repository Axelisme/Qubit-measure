---
date: 2026-12-02
status: active
superseded_by: null
related:
  - ../adr/0067-gui-application.md#results-browser-唯讀檢視
  - ../data-sync.md#連結-checkout-與開啟其他來源
  - 2026-11-18-results-browser-open-speed.md
basis:
  repo_commit: 8842e8f84907ebc9182304a289b7fc52a947f011
  external_sources: none
---

# Results Browser 資料根連結

## 結論

使用者於 2026-12-02 答「好，採用」。Results index 綁定 `Database` 和 `result` 各自的實體目錄。原先列出 A 的索引遇到 `Database` 改指 B，不把檔案讀取或 Open 轉到 B。操作契約由 [ADR-0067](../adr/0067-gui-application.md#results-browser-唯讀檢視) 定義。

## 問題

同步工具在 Windows 建立 NTFS junction，在 Linux 和 macOS 建立目錄符號連結。舊掃描把 checkout 的 `Database` 連結當成路徑逸出，Results Browser 因此沒有列出已保存的 run。使用者問：「這是好維護的設計嗎？有沒有可能的隱患呢？」

允許連結後，還要處理連結在掃描後改指的情況。不同來源可以有同一個 entry、run 目錄和檔名。這些名稱相同，不表示兩份檔案有共同來源。

## 考慮過的選項與比較

在掃描入口解析兩個設定根，把實體位置交給背景批次和最終索引。縮圖檢查和 Open 從該索引取得成員。這使不同平台共用路徑契約，並保留 [開窗與背景索引](2026-11-18-results-browser-open-speed.md) 的先例：GUI 隱藏再開沿用 app 索引，RPC 各自新掃描。

也可以開檔時只用原實體路徑。這不會讀到 B，卻會讓 A 的操作在 checkout 已選 B 後繼續成功。比對設定根後拒絕讀取，能讓操作者知道要重啟，而不是從舊畫面猜目前來源。Open 仍由既有 Load admission 驗證內容。

## 被否決的選項與理由

- 只為 Windows junction 加特例，會讓兩種目錄連結走不同契約，卻解的是同一個來源解析問題。
- 遞迴接受根以下的連結，會改變原本索引可讀取的範圍。Ledger 仍只提供歷史身分，不能提供額外讀檔權限。
- 改指時重綁或自動重掃，會改變已呈現清單的來源。這次只拒絕後續存取並提示重啟，不提供即時換源。

## 留下的問題

固定的是實體目錄路徑，不是每個檔案的內容。檢查與開檔之間仍可能發生變更。Linux 的 ComponentDriver 情境驗證目錄 symlink；NTFS junction 的原生執行需另行核對。Save、直接 Load、資料格式及同步工具不因本裁決調整。

## 依據

- 2026-12-02 的使用者裁決與維護性問題記在原始工作檔，未入庫；裁決和取捨保留於本篇及 ADR。
- [Results index 公開接縫](../../tests/gui/app/measure/services/test_results_index.py) 與 [Results Browser 元件情境](../../tests/gui/app/measure/ui/test_results_browser_actions.py) 驗證舊索引拒絕改指、正常 Open 移交與縮圖重用前的檢查。
