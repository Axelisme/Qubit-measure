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

使用者 2026-11-27 要傳輸行為和 rclone 一致。當時 `bisync` 做雙向，`copy push|pull` 做單向複製，`sync push|pull` 做單向鏡像，預設整根，也可指定相對子目錄。設定兩端根和 checkout 資料連結分開，傳輸不限 `result/` 和 `Database/`。

2026-12-01 [改用設定的預設 prefix](2026-12-01-labdata-default-prefix.md)，同日再[與 checkout 連結共用設定流程](2026-12-01-labdata-checkout-prefix.md)；2026-12-14 [由同步模組接管雙向變更偵測](../adr/0087-data-sync-change-detection.md#偵測自己做rclone-只傳內容)。後者只取代雙向部分，`copy` 和 `sync` 仍交 rclone。現行用法見[資料同步指南](../data-sync.md)。

## 為什麼當時放棄 Python planner

[逐檔基準方案](2026-11-25-bidirectional-labdata-sync.md)把範圍限在兩個量測目錄，省略 prefix 又依 checkout 連結選範圍，不適合一般檔案及整根備份。擴寫 planner 能保留衝突報告和人工處置，但兩端列舉、歷史及衝突仍要自行維護驗證。部分原生、部分自製刪除詢問，或解析 rclone 私有清單重做判斷，會讓同一動詞在兩個入口有不同結果。

因此當時讓固定版 rclone 維護雙向歷史，由同名原生命令決定複製和刪除。不採用舊 Python 的基準，也不把單邊刪除一律當人工衝突。仍保留 GUI 以實體 project root 開存檔的方式，但傳輸不要求那種布局。

## 當時的操作代價與依據

每台電腦的每組雙向路徑要初始化、先核對預覽。下載帳號若無雲端寫權限，仍只能做不需寫入雲端的操作。各後端能比較哪些資訊及路徑行為依 rclone；初始化、路徑對歷史與改過濾規則後的重同步，見 [rclone v1.75.2 的 Bisync 文件](https://github.com/rclone/rclone/blob/v1.75.2/docs/content/bisync.md)。
