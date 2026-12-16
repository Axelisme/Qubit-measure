---
date: 2026-12-02
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視
  - ../data-sync.md#link-a-checkout-or-open-another-source
  - 2026-11-18-results-browser-open-speed.md
basis:
  repo_commit: 8842e8f84907ebc9182304a289b7fc52a947f011
  external_sources: none
---

# Results Browser 資料根連結

## 結論

使用者 2026-12-02 裁定 Results index 固定當時 `Database` 和 `result` 的實體目錄，設定根可為目錄連結。若 `Database` 從 A 改指 B，舊索引拒絕後續的縮圖讀取或 Open，既不重開 A 的成員也不轉到 B，提示[重啟 Measure GUI](../data-sync.md#link-a-checkout-or-open-another-source)，不自動換源。2026-12-15 [移除 ledger fallback](../adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)後，索引不再綁 `result`；固定 Database 與改指拒絕的規則保留。

## 為什麼允許根連結，卻不接受改指

同步工具在 Windows 用 NTFS junction，在 Linux 和 macOS 用目錄 symlink。舊掃描把 checkout 的 Database 根連結視為逸出，所以看不到已保存的 run。只做 Windows 特例會讓等效的目錄連結有不同契約；遞迴接受根以下的連結又會擴大原可讀範圍。當時從 Native metadata 取到 run ID 就以它找 ledger 取得事件。沒有 run ID 才按成功保存事件的確切成員路徑找，不猜目錄後綴；核對到事件也不增加讀檔權限。`result` 缺失或無法讀取時，Database runs 仍可列，無法補的身分留空。

採掃描入口一次解析設定根，把實體目錄交背景批次及索引，縮圖和 Open 用索引確認的成員。不同來源可以有同名 entry、run 目錄或檔名，不能據此當作同一份結果。若開檔時只用索引的原實體路徑，雖然不會讀到 B，使用者選 B 後仍能在舊畫面操作 A；重綁或重掃則會讓已呈現清單換來源。因此比對後拒絕。GUI 重開仍沿用[本次背景索引](2026-11-18-results-browser-open-speed.md#結論)，RPC 仍[每次另掃](../adr/0092-experiment-figure-presentation.md#results-browser-唯讀檢視)。通過重驗的 Open 交既有 Load admission。

## 驗證與邊界

固定的是實體目錄，不凍結檔案；檢查與開檔間仍可能變更。不改 Save、直接 Load、格式或同步工具。Linux 的 ComponentDriver 情境驗目錄 symlink；NTFS junction 仍在支援範圍，當時沒有 Windows 環境，使用者選擇先提交、日後自行實測。[索引改指與讀取案例](../../tests/gui/app/measure/services/test_results_index.py)與[視窗改指及縮圖重驗情境](../../tests/gui/app/measure/ui/test_results_browser_actions.py)驗改指拒絕、Open 移交及縮圖重用檢查。討論未入庫。
