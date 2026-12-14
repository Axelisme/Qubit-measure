---
status: accepted
date: 2026-12-14
---

# 0087 — 資料同步自己偵測變動

## 脈絡

`sync_data.py bisync` 原本交給 rclone bisync 處理。2026-12-14 在 `79b2b7482` 以固定版 rclone v1.75.2 對實驗室 Google Drive 的資料根單輪實測：沒有變動的 `bisync --all` 要 19 秒，幾乎都花在列舉。資料夾改名時 rclone 逐檔處理，`--track-renames` 每個檔案約 2.3 秒；改名 7,090 個檔案外推約 12 分鐘。資料只增不減，依使用者估計的成長速度，5 年後約有 15,000–42,000 個目錄，每次完整列舉約 1–2.5 分鐘。原始工作檔未入庫。

[2026-11-27 的討論](../discussions/2026-11-27-native-rclone-labdata.md)讓雙向同步沿用 rclone 原生命令。本決策取代其中雙向同步的部分；`copy` 與 `sync` 仍是 rclone 原生命令。

## 偵測自己做，rclone 只傳內容

**規則。** `utils.data_sync` 自己判定兩邊的變動：本機掃描帶 inode，雲端用 Drive API 列舉帶 ID，再和每台電腦保存的上次同步紀錄比對，分出改名、內容變動、新增與刪除。改名在對側只做一次：雲端依 ID 改名或搬移，本機用 `os.rename`。rclone 只傳內容，每個方向一次 `rclone copy --files-from-raw`。平常只讀 Drive 的 Changes API 更新雲端索引，完整列舉的時機見模組說明。Drive API 用標準庫的 HTTP，同步紀錄用標準庫的 `sqlite3`，不新增第三方依賴。同步紀錄的格式由本模組自訂，不沿用 rclone bisync 的歷史。

**例子。** 在本機把 `Axel/021-zcu216` 改名成 `Axel/022-zcu216` 後執行 `bisync`，雲端那個資料夾以一次 Drive API 呼叫改名，ID 不變，底下的檔案不重傳。

**邊界。** 範圍是 `lib/zcu_tools/utils/data_sync` 與 `scripts/sync_data.py`，長期規則。只支援有自有 OAuth client 的個人 Google Drive remote；共用雲端硬碟或其他後端要另行裁決。各項行為規則見[模組說明〈雙向同步的決策〉](../../lib/zcu_tools/utils/data_sync/README.md#雙向同步的決策)。

**否決的選項。**

- 保留 rclone bisync，前面加一層資料夾搬移：接收端仍逐檔處理，每次仍要完整列舉。
- 自己偵測但每次完整列舉，不用 Changes API：5 年後即使沒有變動，每次同步也要約 1–2.5 分鐘。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。
