# 多台電腦的資料同步

**讀者：** operator、agent。在本機 LabData 與雲端間複製、鏡像或雙向同步資料。

## 沿用或修改已儲存的根

每次同步不需要重跑 `setup`。用 `sync_data.py status` 查看已保存的兩端根與 prefix。

重新執行不帶旗標的 `setup` 時，若本機根仍可用且已有 `rclone.conf`，終端機會印出已儲存的兩端根。按 Enter 沿用，不開瀏覽器、不連雲端，也不重寫兩端根。接著可輸入 prefix，建立 checkout 的資料連結並保存傳輸預設。若已有 prefix，按 Enter 沿用；否則按 Enter 略過。

要改根目錄時輸入 `change`，再走下方的 Web GUI 流程。指定 `--labdata`、首次設定、已存路徑無法沿用或缺少 `rclone.conf` 時，也會進入該流程。存有 prefix 時，資料連結必須能指向新本機根下的該 prefix，否則不保存新設定。

## 第一次設定

先備妥一個已存在的本機 LabData 目錄，再從 repo root 執行：

```bash
mkdir -p ../QubitData
uv run --directory . --no-sync -- python scripts/sync_data.py setup --labdata ../QubitData
```

1. 若指定的本機根不是既存目錄，或與下述 checkout 保護路徑重疊，`setup` 會在開啟 GUI 前報錯。首次啟動會下載並驗證固定版 rclone，再開啟官方 Web GUI。`setup --no-browser` 只印網址。網址含本機登入憑證，不要分享。
2. 在 **Remotes → Add New Remote** 選雲端服務並完成授權。已有 rclone remote 可直接重用。Google Drive 的共用 OAuth client 有 2026 年停用警告。若無法授權，請用[自有 client](https://rclone.org/drive/#making-your-own-client-id)。只需下載的帳號可設定 `drive.readonly`。
3. 在 **Explorer** 進入要作為雲端資料根的目錄，例如 `lab-drive:QubitData`，按 **Refresh**。回終端機核對印出的路徑，按 Enter 確認。
4. 未給 `--labdata` 時，終端機會提示本機根。預設是家目錄下的雲端資料根同名目錄。若選的是整個 remote，則預設以 remote 名稱命名。相對路徑以命令執行時的工作目錄為準。輸入和輸出都接到終端機時，若本機路徑無法解碼，程式會保留已選的雲端根，只重問本機路徑。若輸入或輸出經過重導，程式遇到解碼錯誤就會退出。
5. 核對兩端根目錄後按 Enter，再輸入這個 checkout 的 prefix，例如 `alice/pc1/sim`。工具先建立或確認 `result/` 和 `Database/` 連結，再保存設定。首次設定可留空，只保存兩端根。`setup` 不傳資料。開始建立連結和寫入前可按 Ctrl+C 取消；rclone 已保存的帳號變更不會還原。

![官方 Google Drive 連線表單](images/data-sync/drive-form.jpg)

本機 LabData 可以是 checkout 裡的獨立目錄，也可以在外面。不要選 checkout 本身、其祖先目錄、checkout 的 `result/`、`Database/`、`.data-sync/` 或它們的內容。請把帳號設定和工具快取放在 LabData 之外。

`.data-sync/sync.json` 保存兩端根，`.data-sync/prefix` 保存一行 prefix。兩份檔案都在 checkout 內，不進 Git。若已有可沿用的根，下例與 `link alice/pc1/sim` 一樣，先建立或確認資料連結，再保存 prefix。不開瀏覽器，也不改兩端根。

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py setup --prefix alice/pc1/sim
```

舊版根設定需重跑 `setup`，不必重建已正確的連結，也不搬移既有資料。`rclone.conf` 在使用者層級共用，重跑 setup 可重用它。它含帳號憑證，不要提交或分享。

`status --json` 的 `prefix` 只讀已保存的值。未設定時為 `null`，即使 checkout 已有資料連結。命令不檢查連結，也不連雲端。`configured` 表示已保存根設定且有本機 `rclone.conf`；沒有設定讀取錯誤時，`configured` 為真就回傳 0。

## 選擇傳輸範圍

`copy`、`sync` 和 `bisync` 省略 prefix 時使用 `.data-sync/prefix`。沒設定預設就報錯，不會跑整根。傳輸不依賴 checkout 連結，也不要求子目錄內有 `result/` 或 `Database/`。

在命令列明確指定相對子目錄時，兩端根加上同樣的 suffix，不讀預設。例如 `copy pull alice/pc1/sim` 從 `lab-drive:QubitData/alice/pc1/sim` 複製到 `../QubitData/alice/pc1/sim`。要操作兩端根下所有未排除檔案，改用 `--all`。不能同時指定 prefix 和 `--all`。原本靠省略 prefix 操作整根的命令都需要加 `--all`。

Prefix 用 `/` 分隔，不能含空段、`.`、`..` 或反斜線。本機 prefix 不能經過 symlink 或 junction。傳輸不跟隨或複製本機連結，也不額外建立空目錄。`.data-sync` 和 `*.lock` 以及它們下面的內容都排除，不分大小寫。不能指定這些目錄或它們的別名（例如 Windows 短檔名）來繞過排除。普通備份仍是資料。若不想傳 `alice/pc1/sim-backup/`，把備份放在 LabData 外，或只選 `alice/pc1/sim`。

本機設定根必須存在。雲端根或選定的 prefix 不存在或無法存取時，rclone 按原生命令處理，例如 `copy` 和 `sync` 能建立不存在的目的地。工具不先探測雲端，也不把盤點失敗視為空樹。傳輸命令回傳 rclone 的退出碼；非零時先檢查兩端與錯誤訊息。

`copy`、`sync` 和 `bisync` 都會自動顯示 rclone 的即時進度，包含 `--dry-run` 預覽。

這三個命令預設使用 rclone 的 `--fast-list`，包含一般 `bisync` 和重同步。Google Drive 等支援遞迴列舉的後端會批次查詢目錄，以減少請求次數，但會使用更多記憶體。設定 `RCLONE_FAST_LIST=false` 可關閉，Windows CMD 用 `set "RCLONE_FAST_LIST=false"`。

如果預覽沒列出共用雲端硬碟上剛上傳的檔案，或出現意外的刪除，先不要正式執行。等檔案可列出後再預覽，或關閉 `--fast-list` 重跑預覽並核對兩端。

## 單向複製與鏡像

| 命令 | 效果 |
|---|---|
| `copy push [prefix]` | 從本機複製到雲端，保留目的端獨有的檔案。 |
| `copy pull [prefix]` | 從雲端複製到本機，保留目的端獨有的檔案。 |
| `sync push [prefix]` | 將雲端變成本機鏡像，刪除雲端獨有且未排除的檔案。 |
| `sync pull [prefix]` | 將本機變成雲端鏡像，刪除本機獨有且未排除的檔案。 |

`copy` 仍可能覆寫同名檔案，是否需要傳輸由 rclone 判斷。`sync` 與 `copy` 都不合併檔案內容。以下依序示範預覽整根上傳、下載指定 prefix，以及預覽指定 prefix 的雲端鏡像：

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py copy push --all --dry-run
uv run --directory . --no-sync -- python scripts/sync_data.py copy pull alice/pc1/sim
uv run --directory . --no-sync -- python scripts/sync_data.py sync push alice/pc1/sim --dry-run
```

`--dry-run` 預覽而不傳檔或刪檔。正式執行時可加 `--interactive` 讓 rclone 詢問。不帶這個旗標時，工具不另問就執行 rclone 的傳輸與刪除。命令參數見 `scripts/sync_data.py --help` 與各子命令的 `--help`。

## 改名後同步

`sync` 和一般 `bisync` 預設用 rclone 的 `--track-renames`。檔案內容不變時，rclone 可用雜湊配對新舊路徑，在 Google Drive 等支援的後端直接改名，不重傳配對到的檔案。`copy` 與用 `--resync` 或 `--resync-mode` 的重同步不加此旗標。要關閉改名追蹤，設定 `RCLONE_TRACK_RENAMES=false`；Windows CMD 用 `set "RCLONE_TRACK_RENAMES=false"`。

改名仍計入 bisync 的 `--max-delete`（預設 50%）。要改大量檔案時，先改一小批，預覽並同步這批後再改下一批。`bisync --dry-run` 的計畫行仍可能寫 `Queue delete` 和 `Queue copy`。核對摘要的 `Renamed:` 是否符合這批改名的檔案數，並確認沒有預期外的傳輸或刪除，再正式同步。

## 兩台電腦輪流接手

要雙向同步就用 `bisync`。在每台電腦各自設定同一個雲端根，並在每個要用的路徑對上初始化。**本機是 Path1，雲端是 Path2。** 一整棵樹和任何具名 prefix 都有不同的 rclone 歷史。若交替操作重疊的範圍，其中一組的修改會在另一組看到；交接同一批資料時，請用同一個範圍。

首次先用 `bisync --resync --dry-run`，核對預覽後才去掉 `--dry-run`。下例初始化 `alice/pc1/sim`。若要為兩端整根初始化，將該 prefix 換成 `--all`。

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py bisync alice/pc1/sim --resync --dry-run
uv run --directory . --no-sync -- python scripts/sync_data.py bisync alice/pc1/sim --resync
uv run --directory . --no-sync -- python scripts/sync_data.py bisync alice/pc1/sim
```

`--resync` 會把單邊檔案複製到另一端。若同一路徑兩份檔案有差異，預設本機 Path1 優先，即使雲端版本較新。`--resync-mode path2` 可改選雲端，`--resync-mode newer` 可按修改時間選版本。指定 `--resync-mode` 即執行重同步，請先搭配 `--dry-run`。初始化後沿用同一範圍，不再加 `--resync`。只有預設 prefix 就是該範圍時，才可省略命令列上的 prefix。

後續由 rclone 比較各端與上一輪清單的差異。衝突處理與刪除傳播遵循 [rclone bisync](https://github.com/rclone/rclone/blob/v1.75.2/docs/content/bisync.md)；舊 Python 基準不會匯入。若 rclone 要求重同步，先備份並核對兩端，再預覽 `--resync`。不要用它略過失敗或消除尚未核對的差異。刪除工具快取也會失去這台電腦的 bisync 歷史。

**交接前請結束量測和存檔。** 傳輸可能讀到尚未寫完的檔案。不要讓兩台電腦同時修改同一批資料。

## 連結 checkout 與開啟其他來源

要連結 checkout 的 `result/` 和 `Database/` 並把該 prefix 設為預設傳輸範圍，執行：

```bash
uv run --directory . --no-sync -- python scripts/sync_data.py link alice/pc1/sim
uv run --directory . --no-sync -- python scripts/sync_data.py status --json
```

`link` 和設定 prefix 的 `setup` 都在 Windows 建立本機 NTFS junction，在 Linux 和 macOS 建立目錄符號連結。它們保留正確的現有連結。若 checkout 有實體檔案、目錄、指向別處或失效的連結，命令列出衝突和預期目標，不覆寫資料，也不保存新 prefix。若建立第二個連結時失敗，請檢查留下的目錄或第一個連結再重跑。`link` 不改兩端根或 bisync 歷史。

要搬移 checkout 裡的舊資料，先備份並關閉使用中的 GUI 與工具。核對 `<labdata>/<prefix>/` 是否已有同名目錄，自行整理、移入 `result/` 與 `Database/`，再執行 `link <prefix>`。不要用 `setup` 或 `link` 取代資料核對。

Measure 的 [Results Browser](adr/0067-gui-application.md#results-browser-唯讀檢視) 可瀏覽 checkout 的 `result/` 和 `Database/` 目錄連結，無須為了連結改用 `--project-root`。
若 `Database` 在掃描後改指，或原目錄換成普通檔案，舊清單會拒絕讀檔和開啟分析 tab。看到「Restart Measure GUI」時，請重啟 Measure GUI 重新索引。只關掉再開 Results Browser 仍會沿用舊清單。
如果索引指出 `Database` 連結無效，請先確認目標是可讀目錄再重啟。只有 `result` 無效時，仍能瀏覽 Database runs，但無法讀取 ledger。若 Database 可讀但沒有 run，問題會顯示為「Cannot index: result」。

若要明確選擇另一個來源，用 `sources` 查找雲端直接含有 `result/` 或 `Database/` 的來源 prefix。
下載後，在彙整機用實體 prefix 目錄當作 `--project-root`；不要傳 LabData 根或 `Database/` 本身。

```bash
uv run --directory . --no-sync -- python -m apps.measure \
  --project-root "$HOME/QubitData/alice/pc1/sim"
```

`apps.fluxdep`、`apps.dispersive` 也用 `--project-root`。Measure MCP 開新 Measure GUI 時填 `project_root`，已開啟的 GUI 不會因 attach 改根。從外來來源執行 Save 會改本機副本，下一次涵蓋該 prefix 的上傳或雙向同步可能傳回變更。

固定版 rclone、快取與設定服務的維護方式見[同步模組說明](../lib/zcu_tools/utils/data_sync/README.md)。
