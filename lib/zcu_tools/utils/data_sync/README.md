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

`bisync.run_bisync` 使用 `plan_sync` 的結果，先改名及搬移，再建資料夾及傳檔案，最後確認刪除。它依 Drive ID 操作雲端項目，在本機以 `os.rename` 搬移。目的地的上層就緒後才搬移。雲端可並行搬移互不相依的項目。沒有可行順序的搬移列為衝突。新增及修改的檔案每個方向各用一次 `rclone copy --files-from-raw`，保留路徑原字串，不另設 `--transfers`。上傳後只重查相關上層資料夾，取得已上傳項目的 Drive ID。每批完成後寫入已收斂的狀態。建立雲端資料夾前，批次查詢上層的現有子項。若上次執行在建立後、寫入狀態前中斷，重跑時沿用同名資料夾。

Drive 的變動紀錄可能晚於實際寫入。下一次同步直接從索引讀取本機這次已提交的雲端變動。之後收到同一變動時，依 ID 套用得到相同結果。其他來源的變動若尚未出現在紀錄中，由後續同步處理；引擎不等待也不輪詢。

計畫逐行列出動作、衝突與略過，最後列各類數量。`--dry-run` 仍取得鎖，但不改兩端資料、同步紀錄、設定或快取。正式執行時，要刪除才提示；若無終端機或回答否，保留刪除待下次執行。`--force` 略過確認。雲端移到 Drive 垃圾桶，本機直接刪除。衝突會保留項目和舊基準，包括目錄底下的所有子項。要刪除的目錄若含排除項，整個目錄列為衝突。衝突和拒絕刪除回傳 3，不阻擋無關動作。

雙向同步只支援有自有 OAuth client 的個人 Google Drive remote。名稱規則依賴固定版 rclone 的預設編碼，不接受 remote 的 `encoding` 或 `RCLONE_DRIVE_ENCODING`、`RCLONE_LOCAL_ENCODING`。本機只用讀取操作判定大小寫；找不到可用名稱時視為不分大小寫，避免覆寫。

`state.user_state_directory` 提供預設狀態目錄。`bisync_lock.hold_bisync_lock` 在執行期間鎖住該目錄的 `bisync.lock`。`copy` 和 `sync` 不取鎖。各平台路徑、遇鎖的處置與舊 rclone 歷史的位置見[同步紀錄和鎖檔](../../../../docs/data-sync.md#sync-state-and-lock)。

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

## 雙向同步的決策

整體方向見 [ADR-0087](../../../../docs/adr/0087-data-sync-change-detection.md)。以下各條是本模組的行為取捨。

### 命令與第一次接管

**規則。** `bisync` 由本模組的引擎執行雙向同步。第一次同步自動接管兩邊已有的資料，不需要初始化，沒有 `--resync`、`--resync-mode` 與 `--interactive`。`copy push|pull` 與 `sync push|pull` 仍是 rclone 原生命令。

**例子。** 新電腦第一次執行 `bisync Axel/021-zcu216`，雲端有、本機沒有的檔案直接下載；兩邊都有但內容不同的檔案列為衝突。

**邊界。** 本模組與 `scripts/sync_data.py`，長期規則。

**否決的選項。**

- 換一個新命令名：舊的 bisync 行為本來就移除，換名字只會讓使用習慣與文件跟著改。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 範圍與同步紀錄

**規則。** 工具只認 LabData 根下的相對路徑。每台電腦對每組（LabData 實際路徑，雲端根資料夾 ID）存一份同步紀錄。一次 `bisync PATH` 只比對、也只更新 PATH 底下的部分，範圍巢狀或重疊時共用同一份紀錄。雲端有、本機沒同步過的路徑，在 PATH 底下就下載，不在 PATH 底下就不碰。紀錄放在各平台存放程式狀態的目錄，不放快取目錄；Windows 用 `%LOCALAPPDATA%`，不用 Roaming，避免網域漫遊把一台電腦的 inode 紀錄帶到另一台。紀錄讀不出來時，`bisync` 在改動任何東西前以退出碼 1 停下，訊息寫出路徑，並說明刪掉它會照第一次接管重來。

**例子。** 先跑 `bisync Axel/021-zcu216/Database`，再跑 `bisync --all`，後者只處理前者以外的變動。清理工具清掉快取目錄後，下一次同步仍沿用原本的紀錄。

**邊界。** 本模組與 `scripts/sync_data.py`，長期規則。各平台路徑見[同步紀錄和鎖檔](../../../../docs/data-sync.md#sync-state-and-lock)。

**否決的選項。**

- 每台都同步整個根：照資料成長速度，5 年後筆電放不下。
- 每台設定 prefix 清單或跟隨清單：工具會因此知道每台電腦的角色。
- 每個範圍各存一份紀錄：範圍重疊時互相干擾，這正是舊 rclone bisync 的問題。
- 紀錄放快取目錄：清快取後，刪過的檔案會被複製回來，改名的資料夾會在兩個名稱各出現一份。
- 紀錄損壞時自動照第一次接管重跑：會把刪過的檔案複製回來，這個後果應由使用者決定。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 本機檔案改名

**規則。** 本機項目出現在新路徑時，`plan.plan_sync` 只在 inode 與類型都相同時考慮改名。檔案還須內容未變：大小相同，且 mtime 或 MD5 相同。這可避免檔案系統重用 inode 時，把無關的新檔當成舊檔改名。

**例子。** 刪掉 `a.h5` 再新增無關的 `b.h5`，即使兩者 inode 相同，`bisync` 仍上傳 `b.h5` 並詢問是否刪除 `a.h5`。確認後，舊檔進 Drive 垃圾桶。若是把 `a.h5` 改成 `b.h5` 並在同一次同步前修改內容，也按新增與刪除處理。

**邊界。** 本模組，長期規則。資料夾改名不要求內容未變。子檔案留在資料夾改名後的對應路徑時，仍按原規則同步其內容變更。雲端改名仍按 Drive ID 辨識。

**否決的選項。**

- 保留只看 inode 的做法，只讓測試避開 inode 重用：同步仍可能以新檔覆蓋舊檔，跳過刪除確認與 Drive 垃圾桶。

**依據。** 使用者 2026-12-15 裁定。原始討論未入庫。

### 衝突與刪除

**規則。** 兩邊都改了同一項且結果不同時，該項（資料夾則連同底下全部）列為衝突，不動也不更新紀錄，其他項目照常同步。要刪除的資料夾若含排除項，也整個列為衝突。工具不提供解決衝突的命令：使用者自己讓兩邊一致，下一次同步看到結果相同就記為已同步。會刪除任何檔案時，先列出並問 `[y/N]`；回答否、直接按 Enter 或沒有終端機時一個都不刪，下次再問；`--force` 不問。雲端的刪除進 Drive 垃圾桶，本機直接刪除。改名本身不算刪除；本機檔案若同時改名與修改內容，則按[本機檔案改名](#本機檔案改名)的規則處理。

**例子。** 本機和雲端都改了 `a.h5`，同步列出衝突並以退出碼 3 結束。使用者把其中一份複製到另一邊後再同步，`a.h5` 記為已同步。

**邊界。** 本模組與 `scripts/sync_data.py`，長期規則。之後若需要指定保留哪一邊，另行裁決方式。

**否決的選項。**

- 自動合併或自動選一邊：使用者希望衝突機制先保持簡單。
- 專用的解決衝突命令：使用者選擇自己讓兩邊一致。
- 依比例的刪除門檻：改成每次刪除前直接確認。
- 本機垃圾桶資料夾：使用者會忘了清。
- 兩邊都永久刪除：救不回來。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 正在寫入的檔案

**規則。** 不另加偵測正在寫入檔案的機制。`.data-sync`、`*.lock` 及其內容不同步；交接到另一台電腦前，先結束量測與存檔。

**例子。** 量測還在寫某個 run 時不同步它，存檔結束後再執行 `bisync`。

**邊界。** 本模組，長期規則。

**否決的選項。**

- 略過最近修改過的檔案：沿用現有規則已足夠，不值得多一個時間門檻。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 完整列舉的時機

**規則。** 工具不在背景執行任何東西。執行 `bisync` 時，若距上次完整列舉超過 24 小時，或索引、page token 不存在或被 Drive 拒絕，該次完整列舉並重建索引；否則只讀 Changes API。

**例子。** 早上第一次同步做完整列舉，當天之後的同步只讀變動紀錄。

**邊界。** 本模組，長期規則。

**否決的選項。**

- 只在使用者手動要求時完整列舉：要使用者自己記得。
- 每 N 次同步完整列舉一次：間隔取決於同步次數而不是經過的時間，安全網不穩定。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

### 一次只跑一個 bisync

**規則。** 同一使用者同時只能有一個 `bisync`。它整段執行期間以作業系統的檔案鎖持有狀態目錄裡的鎖檔，程式當掉或被終止時自動放開。第二個 `bisync` 在改動任何東西前以退出碼 1 結束，訊息寫出鎖檔完整路徑、持有者 PID 與開始時間，以及等它結束、結束那個行程或刪掉鎖檔的處置。手動刪掉鎖檔後，下一次一定能開始；Windows 上持有者還在執行時檔案刪不掉，要先結束那個行程。`copy`、`sync` 不取鎖；不同 `--state-dir` 各有各的鎖。

**例子。** repo X 正在跑 `bisync` 時，repo Y 的 `bisync` 立刻結束並印出鎖檔路徑與 X 的 PID；X 結束後重跑即可。

**邊界。** 本模組，長期規則。

**否決的選項。**

- 每組（LabData，雲端根）一把鎖：共用同一個 LabData 的兩組擋不住。
- 不加鎖，只寫在文件裡：擋不住 agent 與使用者同時操作，後果要手動收拾。

**依據。** 使用者 2026-12-14 裁定。原始討論未入庫。

## 預設傳輸範圍的決策

`.data-sync/prefix` 是 `status` 和預設傳輸範圍的唯一來源。例如 `link alice/pc1/sim` 和 `setup --prefix alice/pc1/sim` 都先確立 checkout 連結，成功後才保存 `alice/pc1/sim`。連結衝突不改設定，手動變更連結也不會改傳輸範圍。明確指定的傳輸範圍不改 checkout 設定。使用者在 2026-12-01 確認「嗯， 同意。行为应该要简单一致」，見[討論紀錄](../../../../docs/discussions/2026-12-01-labdata-checkout-prefix.md)。

## 固定版工具

使用 rclone v1.75.2，內含 Web GUI 1.1.11。下載資產支援 Windows、macOS、Linux 的 x86-64 與 ARM64。不依賴系統 PATH 裡的 rclone、Node 或 Google Python SDK。

[rclone.py](rclone.py) 從官方 release 下載 archive，核對六平台的 SHA-256。每次啟動都核對快取 archive 與 executable；executable 損壞時用驗證過的 archive 修復。首次安裝需能連 GitHub release，授權與傳輸另外需要雲端服務。升版時更新版本和六平台 checksum，重新驗證官方 GUI 選位置、列舉與原生傳輸。

## 設定服務

官方 GUI、API 與設定 bridge 只綁 `127.0.0.1` 的動態 port。程式確認認證與 HTML readiness 才開瀏覽器。Bridge 只轉送帳號設定和瀏覽所需的請求。轉交選定路徑前會再讀一次，避免保存過期或載入失敗的候選。印出的連結含本機 session 憑證，不要貼到聊天或日誌。
