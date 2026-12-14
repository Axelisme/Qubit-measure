# Data sync

**讀者：** framework-dev、agent。查閱傳輸 CLI、rclone 與 checkout 設定的責任分工。

`scripts/sync_data.py` 把 checkout 交給 `cli.main(argv, checkout=...)`。套件不從安裝位置或 cwd 推導 checkout，也不匯入 scripts。傳輸不解讀資料格式，依 [ADR-0072](../../../../docs/adr/0072-module-boundaries.md#分層) 留在 `utils`。指令與初次操作見[資料同步指南](../../../../docs/data-sync.md)。

- `cli` 選擇傳輸範圍，把 `bisync`、`copy`、`sync` 各交給同名的 rclone 命令。單向命令按 `push` 或 `pull` 排列來源與目的地。
- `settings` 在 checkout 的 `.data-sync/sync.json` 保存兩端根，在 `.data-sync/prefix` 保存預設 prefix。傳輸查核實體根、checkout 的資料與狀態目錄，但不跟隨 checkout 資料連結。選定的本機 prefix 不能經過連結，也不能用別名進入排除目錄。
- `cli` 的 `setup` 可以沿用已儲存的兩端根，不啟動 rclone。需要設定根時，`setup` 模組使用官方 GUI 授權並驗證選定的雲端根。設定 prefix 時，`cli` 先委派 `binding` 建立或確認 Windows junction 或目錄符號連結，再保存設定。`binding` 只驗證指定目標，不推導 prefix。
- `discovery` 從雲端列舉直接含 `result/` 或 `Database/` 的 GUI 專案來源。列舉檢查來源的路徑語法，不套用傳輸排除規則。
- `rclone` 驗證固定版工具，啟動並清理 GUI 和 CLI 程序。使用者層的 `rclone.conf` 與快取沿用 `qubit-measure/result-transfer` 路徑。
- `drive.DriveClient` 從指定的 `rclone.conf` 讀取個人 Google Drive remote 的自有 OAuth client 設定。它只在記憶體保存換得的 access token。它解析資料夾、列出帶穩定 ID 的 `CloudItem`，並依 ID 改名、搬移或移到垃圾桶。列舉保留原始名稱，另列略過的 Google 文件和捷徑。目前 CLI 不呼叫這個 client。
- `local.scan_local` 掃描 PATH，不跟隨連結。`plan.plan_sync` 比對掃描、Drive 列表與上次同步狀態，回傳待套用的動作、已收斂的狀態更新、衝突及略過項目。計畫不改兩側或快取。
- `state.StateStore` 依實體 LabData 與完整 Drive 根 ID 選用工具快取下 `bisync-state/` 的 SQLite。重疊的 PATH 共用這份基準。讀寫只涵蓋 PATH 下的項目，未提交的動作、衝突及略過項目保留舊基準。

## 傳輸契約

沒有明確指定 prefix 或 `--all` 時，傳輸讀取 checkout 保存的預設。預設缺失或無效時，命令在呼叫 rclone 前報錯。明確指定 prefix 或 `--all` 時不讀預設。命令排除 `.data-sync`、`*.lock` 和其中的內容，不跟隨或複製本機連結，也不建立空來源目錄的副本。目前 CLI 未接上新的計畫與狀態。預覽、確認、衝突、刪除與退出碼仍由 rclone 處理。所有傳輸命令預設加上 `--fast-list`；若環境已指定 `RCLONE_FAST_LIST`，則由 rclone 讀取該值。

`sync` 與一般 `bisync` 預設加上 `--track-renames`。rclone 依檔案雜湊配對，讓支援的後端（例如 Google Drive）在目的端改名，不重傳配對到的檔案。`copy`、`bisync --resync` 和 `bisync --resync-mode` 不加此旗標，因為固定版 rclone 會忽略它並記錄錯誤。若環境已指定 `RCLONE_TRACK_RENAMES`，包裝不加旗標，由 rclone 讀取該值；設為 `false` 可關閉追蹤。

操作方式見資料同步指南的[改名後同步](../../../../docs/data-sync.md#改名後同步)。

Bisync 的 Path1 固定是本機根或本機 prefix。rclone 在 `<cache-dir>/.data-sync/runtime/bisync/` 保存原生歷史，包裝不讀取這些清單。每個路徑對有固定的 `--filters-file`，以免重同步一對路徑時更新另一對的原生過濾校驗。rclone 負責辨識過濾內容是否改變，並要求重同步。舊 Python 紀錄不匯入新歷史。

傳輸測試透過 `cli.main` 使用暫存資料根和 rclone 本機 alias。執行 `pytest tests/utils/data_sync` 前，將 `DATA_SYNC_TEST_RCLONE` 指向 `rclone.prepare_rclone` 在隔離快取中驗證的執行檔。Drive client 測試使用本機 HTTP stub 與暫存設定檔。測試不連雲端，不讀使用者的帳號或 bisync 歷史。

## 預設傳輸範圍的決策

`.data-sync/prefix` 是 `status` 和預設傳輸範圍的唯一來源。例如 `link alice/pc1/sim` 和 `setup --prefix alice/pc1/sim` 都先確立 checkout 連結，成功後才保存 `alice/pc1/sim`。連結衝突不改設定，手動變更連結也不會改傳輸範圍。明確指定的傳輸範圍不改 checkout 設定。使用者在 2026-12-01 確認「嗯， 同意。行为应该要简单一致」，見[討論紀錄](../../../../docs/discussions/2026-12-01-labdata-checkout-prefix.md)。

## 固定版工具

使用 rclone v1.75.2，內含 Web GUI 1.1.11。下載資產支援 Windows、macOS、Linux 的 x86-64 與 ARM64。不依賴系統 PATH 裡的 rclone、Node 或 Google Python SDK。

[rclone.py](rclone.py) 從官方 release 下載 archive，核對六平台的 SHA-256。每次啟動都核對快取 archive 與 executable；executable 損壞時用驗證過的 archive 修復。首次安裝需能連 GitHub release，授權與傳輸另外需要雲端服務。升版時更新版本和六平台 checksum，重新驗證官方 GUI 選位置、列舉與原生傳輸。

## 設定服務

官方 GUI、API 與設定 bridge 只綁 `127.0.0.1` 的動態 port。程式確認認證與 HTML readiness 才開瀏覽器。Bridge 只轉送帳號設定和瀏覽所需的請求。轉交選定路徑前會再讀一次，避免保存過期或載入失敗的候選。印出的連結含本機 session 憑證，不要貼到聊天或日誌。
