---
status: accepted
date: 2026-12-14
---

# 0087 — 資料同步自行偵測變更

## 偵測自己做，rclone 只傳內容

**規則。** `zcu_tools.utils.data_sync` 擁有雙向同步的變更判斷與上次同步紀錄。本機以 inode、Drive 以 ID 比對位置，將改名與內容變動分開。資料夾改名在對側移動一次，不逐檔複製。平常用 Drive Changes API 更新索引，完整列舉作為安全網。rclone 只搬內容；`copy` 與 `sync` 仍用原生命令。現行只承諾[指南所列的本機 LabData 與個人 Google Drive 配對](../data-sync.md#sync-in-both-directions)。共用雲端硬碟或其他後端須另行裁定。

**依據。** 使用者 2026-12-14 裁定，接替[原生命令方案](../discussions/2026-11-27-native-rclone-labdata.md)的雙向同步部分。同日以 `79b2b7482` 和 rclone v1.75.2 對實驗室 Drive 資料根單輪實測，無變動的 `bisync --all` 需 19 秒，幾乎都在列舉。`--track-renames` 處理改名約 2.3 秒／檔；就算先搬好雲端資料夾，rclone 仍需完整列舉並逐檔確認。後者約 0.1 秒／檔，按這個確認速度外推 7,090 檔約 12 分鐘。兩者不是同一個操作。按使用者提供的一年約 10 次 cooldown、每次新增一個 Database 條目且資料不刪的假設，五年後估計有 15,000–42,000 個目錄，一次完整列舉外推約 1–2.5 分鐘，即使沒有內容要搬也照付。原始量測工作檔未入庫；本文沒有記改名或逐檔確認的樣本規模，也沒有記五年估算所用的列舉速率。

模組的[雙向同步政策](../../lib/zcu_tools/utils/data_sync/README.md#雙向同步的決策)說明狀態、衝突和刪除分工；[完整列舉的時機](../../lib/zcu_tools/utils/data_sync/README.md#完整列舉的時機)說明何時改用完整列舉。[雙向同步的六組局部取捨](../discussions/2026-12-14-labdata-bisync-rules.md)說明衝突、刪除、列舉時機等政策的理由。
