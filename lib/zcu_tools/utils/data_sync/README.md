# 資料同步

**讀者：** framework-dev、agent。查找同步 CLI 的程式接縫、雙向同步的決策與驗證入口。

`zcu_tools.utils.data_sync` 是同步的程式 owner。`scripts/sync_data.py` 和套件如何分工，見 [ADR-0072〈分層〉](../../../../docs/adr/0072-module-boundaries.md#分層)。舊引擎的列舉與改名成本、以及偵測異動與傳輸的分工，見 [ADR-0087](../../../../docs/adr/0087-data-sync-change-detection.md)。

使用指令前，從[資料同步指南](../../../../docs/data-sync.md)查設定、操作和退出碼：

- [選同步範圍](../../../../docs/data-sync.md#choose-a-scope)說明 prefix 的預設值、明確覆寫、路徑層級與排除規則；名稱限制見 [`settings.validate_prefix`](settings.py)。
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
| 解析 Google Drive 根與 ID、讀取異動、改名或刪除 | [`drive.DriveClient`](drive.py)。access token 只留在記憶體，可重用尚未到更新時間且未被 Drive 拒絕的 token。 |
| 擷取可比對的本機與雲端項目 | [`local.scan_local`](local.py) 掃本機，[`cloud_index.read_cloud_scope`](cloud_index.py) 以完整根更新索引，再取所選 PATH。 |
| 判定動作與已收斂項目 | [`plan.plan_sync`](plan.py)。用兩側清單和上次基準產生計畫，不寫資料或快取。 |
| 套用計畫 | [`bisync.run_bisync`](bisync.py)。先改名與搬移，再建資料夾和傳檔，最後確認刪除。搬移等父目錄就緒，無可行順序則列為衝突。 |
| 保存基準與 Drive 索引 | [`state.StateStore`](state.py)。索引與頁面權杖同一交易提交；確認的 Drive 異動也和該批的同步基準一起提交，避免下一次同步等 Drive 回報自身寫入。 |
| 阻止同一狀態目錄的雙向同步重疊 | [`bisync_lock.hold_bisync_lock`](bisync_lock.py)。鎖定範圍見下列決策。 |

`bisync` 在建立雲端資料夾前批次查詢上層；如果前次已建資料夾卻沒保存基準，就沿用同名資料夾。上傳後只重查相關上層，為已上傳項目取得 Drive ID。Drive 延後送來本機已提交的異動時，索引依 ID 套用，結果不變。

## 雙向同步的決策

以下都是本模組的長期規則。命令、範圍與衝突／刪除處置也屬於 `scripts/sync_data.py` 的對外契約。

### 命令與第一次接管

**規則。** `cli` 以 `bisync` 作為雙向同步命令。[指南的雙向同步操作](../../../../docs/data-sync.md#sync-in-both-directions)說明首次接管兩邊已有資料時會怎麼處理。

**依據。** 使用者 2026-12-14 裁定。見[保留命令名的理由](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#命令與第一次接管)。

### 範圍與同步紀錄

**規則。** `bisync PATH` 以 LabData 根下的相對路徑指定同步範圍。每台電腦依 LabData 實際路徑和 Drive 根資料夾 ID 存一份紀錄；同一對根下的巢狀或重疊範圍共用該紀錄。同步只對所選範圍套用計畫，但 Drive 索引仍涵蓋整個雲端根。例如，只在雲端新增、未曾同步且未被排除的檔案，在範圍內會排入下載，在範圍外不傳輸。紀錄放在程式狀態目錄，不放快取目錄。

`bisync` 先取得鎖並寫入 `bisync.lock`，再讀同步紀錄。紀錄無法讀取時，以退出碼 1 停下，不修改兩端資料、同步基準或 Drive 索引，也不自動重新接管。[指南〈同步紀錄和鎖〉](../../../../docs/data-sync.md#sync-state-and-lock)列各平台目錄與手動重新接管的後果。

**依據。** 使用者 2026-12-14 裁定[範圍、存放位置與損壞復原](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#範圍與同步紀錄)，2026-12-15 [確認讀取失敗前會寫鎖檔](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#後記)。

### 本機檔案改名

**規則。** 本機項目出現在新路徑時，[`plan.plan_sync`](plan.py) 只在 inode 與類型都相同時當成改名；檔案還須內容未變，也就是大小相同，且 mtime 或 MD5 相同。檔案系統會重用 inode，只看 inode 會把無關的新檔當成舊檔改名，跳過刪除確認與 Drive 垃圾桶。同一次同步前既改名又改內容的檔案，按新增加刪除處理。資料夾改名不要求內容未變，其中的檔案仍各自同步內容變更。雲端改名按 Drive ID 辨識。

**依據。** 使用者 2026-12-15 裁定。

### 衝突與刪除

**規則。** `bisync` 不自動合併或選邊，也沒有專用的解衝突命令。若要新增指定保留哪一側的功能，另行裁定。[雙向同步指南](../../../../docs/data-sync.md#sync-in-both-directions)說明怎麼排解衝突、何時提示刪除及兩端如何刪除；[`plan.SyncPlan`](plan.py) 區分已收斂、可更新基準的項目與仍待套用的動作。

**依據。** 使用者 2026-12-14 裁定。見[不自動解衝突、逐次確認刪除和兩端不同刪法的理由](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#衝突與刪除)。

### 正在寫入的檔案

**規則。** `bisync` 不另加偵測正在寫入檔案的機制，不保證寫入中的資料一致。[指南〈雙向同步〉](../../../../docs/data-sync.md#sync-in-both-directions)列交接順序。

**依據。** 使用者 2026-12-14 裁定。見[不加檔案修改時間門檻的理由](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#正在寫入的檔案)。

### 完整列舉的時機

**規則。** 工具不在背景執行。每次執行 `bisync` 時，才依經過時間與索引狀態決定是否完整列舉。[指南〈雙向同步〉](../../../../docs/data-sync.md#sync-in-both-directions)列完整列舉和只讀 Changes API 的條件。

**依據。** 使用者 2026-12-14 裁定。見[不按人工要求或執行次數排程的理由](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#完整列舉的時機)。

### 一次只跑一個 bisync

**規則。** 同一狀態目錄同一時間最多執行一個 `bisync`。`cli` 先用作業系統的檔案鎖鎖住該目錄的 `bisync.lock`，才進入同步；`copy` 與 `sync` 不取這把鎖。取不到鎖時以退出碼 1 停下。等待持有者結束或停止該程序再重試，不要刪鎖檔來解除忙碌。程式當掉後不用刪鎖檔；鎖檔路徑在忙碌訊息與[指南〈同步紀錄和鎖〉](../../../../docs/data-sync.md#sync-state-and-lock)裡，指南也說明如何辨認持有者及刪檔的風險。

**依據。** 使用者 2026-12-14 裁定加鎖，2026-12-15 確認忙碌時的處置。見[為何不按根配對上鎖，也不建議刪鎖檔](../../../../docs/discussions/2026-12-14-labdata-bisync-rules.md#執行鎖)。

## 預設傳輸範圍的決策

**規則。** 由 `zcu_tools.utils.data_sync.settings` 持有 checkout 的預設傳輸範圍。[指南〈連結 checkout〉](../../../../docs/data-sync.md#link-a-checkout-or-open-another-source)說明連結與保存的順序以及如何處理衝突；[設定狀態](../../../../docs/data-sync.md#first-setup)說明 `status` 讀取什麼。

**依據。** 使用者 2026-12-01 裁定。見[為什麼讓連結與預設 prefix 共用設定](../../../../docs/discussions/2026-12-01-labdata-checkout-prefix.md)。

## 固定版工具

rclone 版號與六平台 checksum 由 [`rclone.VERSION` 和 `rclone.ARCHIVE_SHA256`](rclone.py) 指定；第一次安裝需能連 GitHub release。同檔的 `prepare_rclone` 區分可重建的執行檔和必須移除後重試的損壞 archive。固定版內含 Web GUI 1.1.11。不用系統 PATH 的 rclone、Node 或 Google Python SDK。升版時一起更新版本與六平台 checksum，重驗官方 GUI 選位置、列舉與原生傳輸。帳號檔 `rclone.conf` 位於 [`rclone.user_directories`](rclone.py) 回傳的設定目錄；[資料同步指南〈同步紀錄和鎖〉](../../../../docs/data-sync.md#sync-state-and-lock)另列快取與同步紀錄的位置。

## 設定服務

[`rclone.gui_session`](rclone.py) 起官方 GUI 和 API，[`setup.select_remote_root`](setup.py) 提供設定 bridge。服務只綁 `127.0.0.1` 的動態 port。先確認認證與 HTML readiness，再開瀏覽器。Bridge 只轉送設定帳號與瀏覽所需的請求。在 Explorer 選位並刷新後，到終端按 Enter 才確認；bridge 重查候選才回傳，不直接採用先前列出的結果。`--no-browser` 印出的連結含本機 session 憑證，不要貼到聊天或日誌。操作順序見[初次設定](../../../../docs/data-sync.md#first-setup)。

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
