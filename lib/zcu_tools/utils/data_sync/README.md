# Data sync

**讀者：** framework-dev、agent。查閱傳輸 CLI、rclone 與 checkout 設定的責任分工。

`scripts/sync_data.py` 把 checkout 交給 `cli.main(argv, checkout=...)`。套件不從安裝位置或 cwd 推導 checkout，也不匯入 scripts。傳輸不解讀資料格式，依 [ADR-0072](../../../../docs/adr/0072-module-boundaries.md#分層) 留在 `utils`。指令與初次操作見[資料同步指南](../../../../docs/data-sync.md)。

- `cli` 選擇傳輸範圍並驗證本機路徑。`copy`、`sync` 按 `push` 或 `pull` 排列來源與目的地後交給 rclone。`bisync` 先取得狀態目錄的鎖，再建立 Drive client 並呼叫雙向引擎。
- `settings` 在 checkout 的 `.data-sync/sync.json` 保存兩端根，在 `.data-sync/prefix` 保存預設 prefix。傳輸查核實體根、checkout 的資料與狀態目錄，但不跟隨 checkout 資料連結。選定的本機 prefix 不能經過連結，也不能用別名進入排除目錄。
- `cli` 的 `setup` 可以沿用已儲存的兩端根，不啟動 rclone。需要設定根時，`setup` 模組使用官方 GUI 授權並驗證選定的雲端根。設定 prefix 時，`cli` 先委派 `binding` 建立或確認 Windows junction 或目錄符號連結，再保存設定。`binding` 只驗證指定目標，不推導 prefix。
- `discovery` 從雲端列舉直接含 `result/` 或 `Database/` 的 GUI 專案來源。列舉檢查來源的路徑語法，不套用傳輸排除規則。
- `rclone` 驗證固定版工具，啟動並清理 GUI 和 CLI 程序。使用者層的 `rclone.conf` 與快取沿用 `qubit-measure/result-transfer` 路徑。
- `drive.DriveClient` 從指定的 `rclone.conf` 讀取個人 Google Drive remote 的自有 OAuth client 設定。它只在記憶體保存換得的 access token。它解析資料夾、列出帶穩定 ID 的 `CloudItem`、讀取帳號層級的 Changes API，並依 ID 改名、搬移或移到垃圾桶。解析設定的雲端根時跟隨指向資料夾的捷徑；雲端根下的 PATH 只認真正的資料夾。列舉保留原始名稱，另列略過的 Google 文件和捷徑。CLI 在雙向同步前建立這個 client，不在預覽時寫入兩側或快取。
- `local.scan_local` 掃描 PATH，不跟隨連結。`plan.plan_sync` 比對掃描、Drive 列表與上次同步狀態，回傳待套用的動作、已收斂的狀態更新、衝突及略過項目。計畫不改兩側或快取。
- `cloud_index.read_cloud_scope` 用 Changes API 更新整個雲端根的索引，再擷取所選 PATH 給比對器。它依解析後的根 ID 判斷歸屬，PATH 外的變動保留在索引中。資料夾移入根或從垃圾桶還原時，會列舉該資料夾以補齊子項。索引或頁面權杖缺失、權杖遭拒，或上次完整列舉超過 24 小時時，會重新列舉整個根。
- `state.StateStore` 依實體 LabData 與完整 Drive 根 ID 選用狀態目錄中的 SQLite。讀取 Changes API 後，索引與頁面權杖在同一個交易提交。每批套用的雲端寫入也和該批的同步基準一起提交：建立、上傳及搬移寫入最新的中繼資料，移到垃圾桶則從索引移除。同步基準只讀寫所選 PATH 下的項目。未提交的動作、衝突及略過項目保留舊基準。

## 傳輸契約

沒有明確指定 prefix 或 `--all` 時，命令讀取 checkout 保存的預設。預設缺失或無效時報錯；明確指定範圍時不讀預設。傳輸排除 `.data-sync`、`*.lock` 和其中的內容，也不跟隨或複製本機連結。

`copy` 與 `sync` 的預覽、確認、刪除及退出碼沿用 rclone 的契約。兩者預設加上 `--fast-list`，且不建立空來源目錄的副本。`sync` 預設加上 `--track-renames`，讓支援的後端依檔案雜湊在目的端改名。`copy` 不加此旗標。已設定 `RCLONE_FAST_LIST` 或 `RCLONE_TRACK_RENAMES` 時，包裝不另外指定對應旗標。

## 雙向同步

`bisync.run_bisync` 使用 `plan_sync` 的結果，先改名及搬移，再建資料夾及傳檔案，最後確認刪除。它依 Drive ID 操作雲端項目，在本機以 `os.rename` 搬移。兩端先搬外層，雲端可並行搬移同批互不相依的項目。新增及修改的檔案每個方向各用一次 `rclone copy --files-from-raw`，保留路徑原字串，不另設 `--transfers`。上傳後只重查相關上層資料夾，取得已上傳項目的 Drive ID。每批完成後寫入已收斂的狀態。重跑時比對現況和基準，不用先初始化或還原。

Drive 的變動紀錄可能晚於實際寫入。下一次同步直接從索引讀取本機這次已提交的雲端變動。之後收到同一變動時，依 ID 套用得到相同結果。其他來源的變動若尚未出現在紀錄中，由後續同步處理；引擎不等待也不輪詢。

計畫逐行列出動作、衝突與略過，最後列各類數量。`--dry-run` 仍取得鎖，但不改兩端資料、同步紀錄、設定或快取。正式執行時，要刪除才提示；若無終端機或回答否，保留刪除待下次執行。`--force` 略過確認。雲端移到 Drive 垃圾桶，本機直接刪除。一般衝突維持原狀；目錄有排除項時保留目錄，只刪已同步且獲准刪除的子項。衝突和拒絕刪除回傳 3，不阻擋無關動作。

雙向同步只支援有自有 OAuth client 的個人 Google Drive remote。名稱規則依賴固定版 rclone 的預設編碼，不接受 remote 的 `encoding` 或 `RCLONE_DRIVE_ENCODING`、`RCLONE_LOCAL_ENCODING`。本機只用讀取操作判定大小寫；找不到可用名稱時視為不分大小寫，避免覆寫。

`state.user_state_directory` 提供各平台的預設狀態目錄。Linux 放在 `$XDG_STATE_HOME/qubit-measure/result-transfer/bisync-state/`，未設定時從 `~/.local/state/` 起算。macOS 從 `~/Library/Application Support/` 起算，Windows 從 `%LOCALAPPDATA%\` 起算，不放在快取目錄。用 `bisync --state-dir DIR` 可同時改變 SQLite 和鎖檔的位置。紀錄無法讀取時，程式在改動兩端前停止並回報路徑。刪除資料庫會重新接管，另一端的舊副本可能被複製回來。

`bisync_lock.hold_bisync_lock` 在整段執行期間鎖住狀態目錄的 `bisync.lock`。第二個使用同一目錄的 bisync 在改動兩端前退出，並印出鎖檔路徑、持有者 PID 與開始時間。等持有者結束或終止該行程後再試。Linux 和 macOS 也可手動刪除鎖檔，但不會停止原行程。Windows 必須先結束持有者。作業系統在行程退出時自動放開鎖，`copy` 和 `sync` 不取鎖。

舊 rclone bisync 歷史及過濾檔留在 `<cache-dir>/.data-sync/runtime/bisync/`。現行程式不讀也不刪，操作員可手動刪除。操作方式見資料同步指南的[同步紀錄和鎖檔](../../../../docs/data-sync.md#sync-state-and-lock)。

傳輸測試透過 `cli.main` 使用暫存資料根，rclone 用本機 alias 傳檔，假 Drive 使用同一 alias 目錄的 inode 模擬穩定 ID，並提供逐項目的變動紀錄。執行 `pytest tests/utils/data_sync` 前，將 `DATA_SYNC_TEST_RCLONE` 指向已驗證的固定版 rclone。Drive client 測試使用本機 HTTP stub 與暫存設定檔。離線測試不連雲端，不讀使用者的帳號、快取狀態或舊歷史。

### Google Drive 實機測試

每次執行前先取得使用者授權。用有寫入權限、具自有 OAuth client 的個人 Google Drive remote，選擇已存在的測試父目錄。兩個環境變數缺一就略過。從 worktree 根目錄執行：

```bash
DATA_SYNC_LIVE_RCLONE_CONFIG=/absolute/path/to/rclone.conf \
DATA_SYNC_LIVE_CLOUD_PARENT='remote:path' \
uv run --directory "$PWD" --no-sync -- pytest -q -rs \
  tests/utils/data_sync/test_bisync_live_drive.py::test_bisync_renames_transfers_and_trashes_on_drive
```

測試先確認沒有同名項目，再於指定父目錄建立唯一的 `data-sync-live-` 資料夾。它用暫存 checkout、LabData、帳號副本、快取和狀態目錄執行雙向同步，不改原帳號檔。同步只寫入新建的資料夾。測試在自己的同步寫入後立刻再跑。由測試直接寫入 Drive 的變動，最多等 120 秒讓 Changes API 回報，再跑下一次同步。最後一輪確認雲端改名不需完整列舉或傳檔。測試結束時，包括斷言失敗時，會按 ID 將該資料夾移到 Drive 垃圾桶。

## 預設傳輸範圍的決策

`.data-sync/prefix` 是 `status` 和預設傳輸範圍的唯一來源。例如 `link alice/pc1/sim` 和 `setup --prefix alice/pc1/sim` 都先確立 checkout 連結，成功後才保存 `alice/pc1/sim`。連結衝突不改設定，手動變更連結也不會改傳輸範圍。明確指定的傳輸範圍不改 checkout 設定。使用者在 2026-12-01 確認「嗯， 同意。行为应该要简单一致」，見[討論紀錄](../../../../docs/discussions/2026-12-01-labdata-checkout-prefix.md)。

## 固定版工具

使用 rclone v1.75.2，內含 Web GUI 1.1.11。下載資產支援 Windows、macOS、Linux 的 x86-64 與 ARM64。不依賴系統 PATH 裡的 rclone、Node 或 Google Python SDK。

[rclone.py](rclone.py) 從官方 release 下載 archive，核對六平台的 SHA-256。每次啟動都核對快取 archive 與 executable；executable 損壞時用驗證過的 archive 修復。首次安裝需能連 GitHub release，授權與傳輸另外需要雲端服務。升版時更新版本和六平台 checksum，重新驗證官方 GUI 選位置、列舉與原生傳輸。

## 設定服務

官方 GUI、API 與設定 bridge 只綁 `127.0.0.1` 的動態 port。程式確認認證與 HTML readiness 才開瀏覽器。Bridge 只轉送帳號設定和瀏覽所需的請求。轉交選定路徑前會再讀一次，避免保存過期或載入失敗的候選。印出的連結含本機 session 憑證，不要貼到聊天或日誌。
