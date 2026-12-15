---
date: 2026-11-27
status: active
superseded_by: null
related:
  - docs/discussions/2026-11-25-multi-machine-data-sync.md
  - docs/discussions/2026-11-25-bidirectional-labdata-sync.md
  - docs/data-sync.md
  - lib/zcu_tools/utils/data_sync/README.md
basis:
  repo: 7a58bcea3e87a158dc384c53905192c3be4922bb
  external: rclone v1.75.2
---

# LabData 用 rclone 原生命令傳輸

## 結論

使用者要傳輸「與 rclone 行為一致」。以 `bisync` 做雙向同步，以 `copy push|pull` 做單向複製，以 `sync push|pull` 做單向鏡像。命令預設選整根，也可選一個相對子目錄。設定兩端根與建立 checkout 資料連結分開操作。現行介面見[資料同步指南](../data-sync.md)；程式責任見[同步模組說明](../../lib/zcu_tools/utils/data_sync/README.md)。

## 問題

[先前的同構資料樹](2026-11-25-multi-machine-data-sync.md)讓同一個 prefix 指向兩端的同一路徑。[後來的逐檔基準](2026-11-25-bidirectional-labdata-sync.md)負責挑選雙向傳輸方向，並在未解衝突或單邊刪除時停止。當時的選集限於 `result/` 和 `Database/`，省略 prefix 又會依 checkout 的連結選範圍。一般檔案和整根備份不符合這個命令模型。

## 選項與取捨

一個做法是把原有 planner 擴到整棵資料樹，保留逐檔基準和刪除處置。這樣可以保留過去的衝突回報，但團隊仍得維護、驗證兩端盤點、歷史與衝突判斷。

另一個做法是讓固定版 rclone 自己保存雙向歷史，並用各原生命令決定複製或刪除。好處是同一動詞在腳本與 rclone 有同樣意義。代價是首次需要初始化，也不再把單邊刪除一律視為要人工解決的衝突。

## 淘汰的做法

沒有擴寫 Python planner 或折衷成部分原生、部分人工判斷。若保留自製的刪除詢問，或解析 rclone 的私有清單重判動作，同名命令仍會在兩個入口產生不同結果。舊基準只記錄當時 Python 驗證過的檔案，不當作 native bisync 的歷史。

保留同構樹讓 GUI 開啟來源的用法。它仍使用含 `result/` 或 `Database/` 的實體專案目錄，但這個布局不是傳輸的必要條件。

## 留下的問題

每台電腦的每組 bisync 路徑對都要先核對預覽。原本的下載帳號若只有讀取權限，仍只能執行不需寫入雲端的操作。不同雲端後端支援的比較資訊與路徑行為由 rclone 決定。

## 依據

- 本 repo 的既有傳輸工具及兩篇前例。
- [rclone v1.75.2 的 Bisync 文件](https://github.com/rclone/rclone/blob/v1.75.2/docs/content/bisync.md)，含初始化、路徑對歷史和過濾規則變更時的重同步。

## 後記

2026-12-01，整根不再是預設。新的範圍選擇見 [LabData 的預設傳輸 prefix 由 setup 保存](2026-12-01-labdata-default-prefix.md)。

2026-12-14，雙向同步不再交給 rclone bisync，改由 `sync_data` 自己偵測變動，見 [ADR-0087](../adr/0087-data-sync-change-detection.md)。`copy` 與 `sync` 仍是 rclone 原生命令。
