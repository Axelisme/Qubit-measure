# 資料同步

**讀者：** framework-dev、agent。查找同步 CLI 的程式接縫、雙向同步的決策與驗證入口。

`zcu_tools.utils.data_sync` 是同步的程式 owner。`scripts/sync_data.py` 和套件如何分工，見 [ADR-0072〈分層〉](../../../../docs/adr/0072-module-boundaries.md#分層)。舊引擎的列舉與改名成本、以及偵測異動與傳輸的分工，見 [ADR-0087](../../../../docs/adr/0087-data-sync-change-detection.md)。

使用指令前，從[資料同步指南](../../../../docs/data-sync.md)查設定、操作和退出碼：

- [選同步範圍](../../../../docs/data-sync.md#choose-a-scope)說明 prefix 的預設值、明確覆寫、路徑限制與排除規則。
- [單向複製與鏡像](../../../../docs/data-sync.md#copy-and-mirror-in-one-direction)說明兩者的刪除差異，以及 rclone 的旗標和退出碼怎麼傳遞。
- [雙向同步](../../../../docs/data-sync.md#sync-in-both-directions)說明 Drive 帳號與名稱限制、預覽、衝突、刪除確認與 `bisync` 的操作結果；[`cli.main`](cli.py)另有參數錯誤和中斷的退出碼。
- [同步紀錄和鎖](../../../../docs/data-sync.md#sync-state-and-lock)列平台路徑、遇鎖或損壞紀錄的處置。
- [Checkout 連結與來源列舉](../../../../docs/data-sync.md#link-a-checkout-or-open-another-source)說明何時用 `link` 和 `sources`。

## 程式接縫

| 要找的行為 | Owner |
| --- | --- |
| 驗證 transfer scope、組 rclone 引數、開始 bisync | [`zcu_tools.utils.data_sync.cli.main(argv, checkout=...)`](cli.py) |
| 讀寫兩端根與 prefix，隔離 checkout 和實體 LabData | [`settings`](settings.py) |
| 建立或確認 checkout 的既有資料連結 | [`binding`](binding.py)。只查指定目標，不推導 prefix。 |
| 找雲端的 GUI 專案來源 | [`discovery.list_sources`](discovery.py)。檢查來源路徑語法，不套傳輸排除規則。 |
| 解析 Google Drive 根與 ID、讀取異動、改名或刪除 | [`drive.DriveClient`](drive.py)。逐次換取的 access token 只留在記憶體。 |
| 擷取可比對的本機與雲端項目 | [`local.scan_local`](local.py) 掃本機，[`cloud_index.read_cloud_scope`](cloud_index.py) 以完整根更新索引，再取所選 PATH。 |
| 判定動作與已收斂項目 | [`plan.plan_sync`](plan.py)。用兩側清單和上次基準產生計畫，不寫資料或快取。 |
| 套用計畫 | [`bisync.run_bisync`](bisync.py)。先改名與搬移，再建資料夾和傳檔，最後確認刪除。搬移等父目錄就緒，無可行順序則列為衝突。 |
| 保存基準與 Drive 索引 | [`state.StateStore`](state.py)。索引與頁面權杖同一交易提交；確認的 Drive 異動也和該批的同步基準一起提交，避免下一次同步等 Drive 回報自身寫入。 |
| 阻止同一狀態目錄的雙向同步重疊 | [`bisync_lock.hold_bisync_lock`](bisync_lock.py)。鎖定範圍見下列決策。 |

`bisync` 在建立雲端資料夾前批次查詢上層；如果前次已建資料夾卻沒保存基準，就沿用同名資料夾。上傳後只重查相關上層，為已上傳項目取得 Drive ID。Drive 延後送來本機已提交的異動時，索引依 ID 套用，結果不變。

## 雙向同步的決策

### 命令與第一次接管

**規則。** `cli` 保留雙向命令名 `bisync`。[指南的雙向同步操作](../../../../docs/data-sync.md#sync-in-both-directions)說明首次接管是否需要初始化、遇到兩邊已有資料會怎麼處理。

- 換一個新命令名：舊的 bisync 行為本來就移除，換名字只會讓使用習慣與文件跟著改。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 範圍與同步紀錄

**規則。** 工具只認 LabData 根下的相對路徑。每台電腦對每組（LabData 實際路徑，雲端根資料夾 ID）存一份同步紀錄。一次 `bisync PATH` 只比對、也只更新 PATH 底下的部分，範圍巢狀或重疊時共用同一份紀錄。雲端有、本機沒同步過的路徑，在 PATH 底下就下載，不在 PATH 底下就不碰。紀錄放在各平台存放程式狀態的目錄，不放快取目錄；Windows 用 `%LOCALAPPDATA%`，不用 Roaming，避免網域漫遊把一台電腦的 inode 紀錄帶到另一台。紀錄讀不出來時，`bisync` 在改動任何東西前以退出碼 1 停下，訊息寫出路徑，並說明刪掉它會照第一次接管重來。

- 每台都同步整個根：照資料成長速度，5 年後筆電放不下。
- 每台設定 prefix 清單或跟隨清單：工具會因此知道每台電腦的角色。
- 每個範圍各存一份紀錄：範圍重疊時互相干擾，這正是舊 rclone bisync 的問題。
- 紀錄放快取目錄：清快取後，刪過的檔案會被複製回來，改名的資料夾會在兩個名稱各出現一份。
- 紀錄損壞時自動照第一次接管重跑：會把刪過的檔案複製回來，這個後果應由使用者決定。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 衝突與刪除

**規則。** 若需指定保留哪一側，另行裁定，不把它當成現有衝突處理的一部分。[雙向同步指南](../../../../docs/data-sync.md#sync-in-both-directions)說明怎麼排解衝突、何時提示刪除；[`plan.SyncPlan`](plan.py) 的契約說明衝突或略過的項目是否更新基準。

- 自動合併或自動選一邊：使用者希望衝突機制先保持簡單。
- 專用的解決衝突命令：使用者選擇自己讓兩邊一致。
- 依比例的刪除門檻：改成每次刪除前直接確認。
- 本機垃圾桶資料夾：使用者會忘了清。
- 兩邊都永久刪除：救不回來。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 正在寫入的檔案

**規則。** 不另加偵測正在寫入檔案的機制。[指南〈雙向同步〉](../../../../docs/data-sync.md#sync-in-both-directions)列交接順序，不提供寫入中的一致性保證。

- 略過最近修改過的檔案：沿用現有規則已足夠，不值得多一個時間門檻。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 完整列舉的時機

**規則。** 工具不在背景執行任何東西。完整列舉的觸發條件與何時只讀 Changes API，見[指南〈雙向同步〉](../../../../docs/data-sync.md#sync-in-both-directions)。

- 只在使用者手動要求時完整列舉：要使用者自己記得。
- 每 N 次同步完整列舉一次：間隔取決於同步次數而不是經過的時間，安全網不穩定。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 一次只跑一個 bisync

**規則。** 同一使用者同時只能有一個 `bisync`。它整段執行期間以作業系統的檔案鎖持有狀態目錄裡的鎖檔，程式當掉或被終止時自動放開。第二個 `bisync` 在改動任何東西前以退出碼 1 結束，訊息寫出鎖檔完整路徑、持有者 PID 與開始時間，以及等它結束、結束那個行程或刪掉鎖檔的處置。手動刪掉鎖檔後，下一次一定能開始；Windows 上持有者還在執行時檔案刪不掉，要先結束那個行程。`copy`、`sync` 不取鎖；不同 `--state-dir` 各有各的鎖。

[指南的鎖檔處置](../../../../docs/data-sync.md#sync-state-and-lock)說明 Linux／macOS 上刪檔為何不會停止原程序。

- 每組（LabData，雲端根）一把鎖：共用同一個 LabData 的兩組擋不住。
- 不加鎖，只寫在文件裡：擋不住 agent 與使用者同時操作，後果要手動收拾。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

## 預設傳輸範圍的決策

**規則。** 由 `zcu_tools.utils.data_sync.settings` 持有 checkout 的預設傳輸範圍。[指南〈連結 checkout〉](../../../../docs/data-sync.md#link-a-checkout-or-open-another-source)說明連結與保存的順序以及如何處理衝突；[設定狀態](../../../../docs/data-sync.md#first-setup)說明 `status` 讀取什麼。

**依據。** 使用者 2026-12-01 裁定。見[為什麼讓連結與預設 prefix 共用設定](../../../../docs/discussions/2026-12-01-labdata-checkout-prefix.md)。

## 固定版工具

rclone 版號與六平台 checksum 由 [`rclone.VERSION` 和 `rclone.ARCHIVE_SHA256`](rclone.py) 指定；第一次安裝需能連 GitHub release。同檔的 `prepare_rclone` 區分可重建的執行檔和必須移除後重試的損壞 archive。固定版內含 Web GUI 1.1.11。不用系統 PATH 的 rclone、Node 或 Google Python SDK。升版時一起更新版本與六平台 checksum，重驗官方 GUI 選位置、列舉與原生傳輸。帳號檔 `rclone.conf` 位於 [`rclone.user_directories`](rclone.py) 回傳的設定目錄；[資料同步指南〈同步紀錄和鎖〉](../../../../docs/data-sync.md#sync-state-and-lock)另列快取與同步紀錄的位置。

## 設定服務

[`rclone.gui_session`](rclone.py) 起官方 GUI 和 API，[`setup.select_remote_root`](setup.py) 提供設定 bridge。服務只綁 `127.0.0.1` 的動態 port。先確認認證與 HTML readiness，再開瀏覽器。Bridge 只轉送設定帳號與瀏覽所需的請求。在 Explorer 確認雲端根時，bridge 重查候選才回傳，不直接採用先前列出的結果。使用 `--no-browser` 時印出哪種連結，以及分享限制，見[初次設定](../../../../docs/data-sync.md#first-setup)。

## 驗證

執行 `pytest tests/utils/data_sync` 前，把 `DATA_SYNC_TEST_RCLONE` 指向已驗證的固定版 rclone。若只做離線檢查，先取消設定 `DATA_SYNC_LIVE_RCLONE_CONFIG` 和 `DATA_SYNC_LIVE_CLOUD_PARENT`，避免同一批測試連到 Drive。[測試 fixture](../../../../tests/utils/data_sync/conftest.py)提供暫存根和 rclone 本機 alias。[Drive 替身](../../../../tests/utils/data_sync/_support.py)用同一目錄的 inode 模擬穩定 ID，也回報逐項變動。[Drive client 測試](../../../../tests/utils/data_sync/test_drive.py)用本機 HTTP stub 與暫存設定檔。離線測試不連雲端，也不讀使用者的帳號、快取或歷史同步狀態。

### Google Drive 實機測試

每次執行前先取得使用者授權。指定有寫入權限、具自有 OAuth client 的個人 Drive remote 與已存在的測試父目錄。兩個環境變數缺一就略過。從 worktree 根目錄執行：

```bash
DATA_SYNC_LIVE_RCLONE_CONFIG=/absolute/path/to/rclone.conf \
DATA_SYNC_LIVE_CLOUD_PARENT='remote:path' \
uv run --directory "$PWD" --no-sync -- pytest -q -rs \
  tests/utils/data_sync/test_bisync_live_drive.py::test_bisync_renames_transfers_and_trashes_on_drive
```

[實機測試](../../../../tests/utils/data_sync/test_bisync_live_drive.py)只同步新建的 `data-sync-live-` 資料夾，使用帳號副本與暫存 checkout、LabData、快取和紀錄。它區分同步後立即重跑和等待外部 Drive 變動；最後一輪核對 Changes API 回報的改名是否免完整列舉、免傳檔。測試結束按 ID 把測試資料夾移到 Drive 垃圾桶，斷言失敗也會清理。
