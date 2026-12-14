# Scripts

**讀者：** operator。工作站 GUI、板端 server 與資料工具的啟動方式。

這裡只放使用者自己執行的入口。三個 GUI 的 Python 腳本只呼叫 [apps/ 組合根](../apps/README.md) 的 `main(argv)`。Agent MCP 組合根在 [mcp_servers/](../mcp_servers/README.md)，repo 品質檢查在 [tools/](../tools/README.md)。
工作站腳本請使用該 worktree 的 interpreter，例如
`uv run --directory <worktree> --no-sync -- python scripts/<name>.py`。
板端入口使用獨立的 PYNQ Python 3.8 環境，依賴須在板端安裝。
下表只列主要用途；實際參數請用各腳本的說明或閱讀程式確認。

## GUI 與板端 server

- `app/run_measure_gui.py`：工作站 Python 3.13 GUI profile 的主要量測 GUI。Workflow tabs 與 Experiment tabs 共用這個入口及 session，切換只改 GUI 呈現。啟動後在背景執行選定的 `startup(ctx)`，預設在 repo `logs/gui/measure/` 建立 session log。遠端控制預設只接受本機連線，允許外部連線的選項會擴大網路曝露範圍。`--clean` 以空白 session 開啟，略過全部啟動腳本。未給 `--script` 時使用框架的 `lib/zcu_tools/gui/app/measure/default_startup.py`；給了就只跑指定腳本，且不能與 `--clean` 並用。量測 GUI 可透過 QICK 連接硬體。入口見 `app/run_measure_gui.py`，GUI 責任見 [gui README](../lib/zcu_tools/gui/README.md)。
- `app/run_fluxdep_gui.py`、`app/run_dispersive_gui.py`：工作站 Python 3.13 GUI profile，分別啟動 fluxonium flux-dependence 與 dispersive-shift 分析 GUI。使用 `--project-root`、`--entry` 與可選的 `--component` 開啟分析對象。兩個 app 都是本機工具，不開啟控制 socket。分析與存檔由各自 app 執行。見 [fluxdep](../lib/zcu_tools/gui/app/fluxdep/README.md) 與 [dispersive](../lib/zcu_tools/gui/app/dispersive/README.md)。
- 三個 GUI 的 `.bat` 檔放在 `app/`，使用 `uv run --directory . --extra gui -- python -m apps.<app>` 啟動對應組合根，並把收到的參數轉交給 app。`<app>` 為 `measure`、`fluxdep` 或 `dispersive`。Measure MCP 也用 `apps.measure` 啟動量測 GUI。
  - cmd：在 repo root 執行 `scripts\app\run_measure_gui.bat --script zcu_lab\simulation_envs\FTF\startup.py`。
  - Windows 捷徑：為 `run_measure_gui.bat` 建立捷徑，在捷徑內容的「目標」欄最後加上參數，例如 `--script zcu_lab\kickstart\FTF\startup.py`。

  `.bat` 會先切換至 repo root，所以 `--script` 等相對路徑以 repo root 為準。`--project-root` 仍須是既存目錄的絕對路徑。
- `start_server.py`、`start_server.ipynb`：ZCU 板端 PYNQ Python 3.8 啟動 QICK Pyro nameserver 與 proxy server。Python 腳本接收 daemon port、nameserver port、SoC 版本與網卡；板端環境須能 import repo-root [`bitfiles`](../bitfiles/README.md) 與 [`zcu_tools.qick_remote`](../lib/zcu_tools/qick_remote/README.md)，會開網路服務並連接板端 SoC；板端需自行安裝或放置 QICK。板端部署、啟動與資產版本相容性**待核實**，尚未在硬體上測試。請使用板端 PYNQ Python 執行。

## 量測 GUI 啟動腳本

`--script` 接可信 Python 檔案，檔案提供 `startup(ctx)`。腳本可建立資源、
開 entry／point、設定 aliases 及建立 tab。FTF 範例在一份新資料專案中執行：

```bash
cp zcu_lab/simulation_envs/FTF/default.yaml zcu_lab/simulation_envs/FTF/ftf.yaml
mkdir -p /absolute/new-ftf-project
uv run --directory . --no-sync -- python -m apps.measure \
  --project-root /absolute/new-ftf-project \
  --script zcu_lab/simulation_envs/FTF/startup.py
```

`--project-root` 必須是絕對路徑且為既存目錄，否則 launcher 在 GUI 組裝前報錯。
省略時使用 repo root。Entry owner 按需建立 `result/` 與 `Database/`。
這個選項不改 code、lab catalog、log 或腳本路徑的解析。

[FTF 範例](../zcu_lab/simulation_envs/FTF/README.md) 從相鄰 entry template 建立
`ftf-demo/initial` 並安裝離線資源，不需先執行 entry CLI 或手動開啟 Entry 視窗。
Entry 已存在時直接重開並選 `initial`，不覆寫。它使用一個 worker，且不預編譯數值路徑。
一般腳本可以連硬體，執行前須審閱並取得授權。
腳本失敗保留已完成部分，GUI 顯示錯誤後仍可使用，不改跑其他腳本。

## 資料作業

升級工具的備份放在資料專案旁的 `<專案根>-backup/`，不寫進資料項目。來源最近的 `result`／`Database` 決定專案根；`--backup-root` 可覆寫，standalone 來源必須指定它。四類工具共用的鏡像與安全拒絕規則見 [備份位置](../docs/parameter-upgrades.md#備份位置)。

舊 Fluxdep spectrum collection 的[離線升級](../docs/storage-format-history/fluxdep-spectrums-v2.md#明確升級)改用 `python -m migrations.upgrade_spectrums`。

- `upgrade_parameters.py`：長期 component YAML、entry predictor JSON 與 record JSONL 升級入口。Entry 目錄會一併預覽／升級 `predictors/*.json` 的 v1→v2，規則與還原見 [Predictor v2](../docs/storage-format-history/predictor-v2.md)。預設 component 範圍逐欄位 dry-run；`--scope records --device-name <name>` 由 operator 宣告舊值的 device 歸屬，逐列報四類形狀。兩者皆由 `--apply` 先備份原 bytes 再替換，不依賴 migrations。Component 版本、未標版分類的限制與還原見 [參數文件升級](../docs/parameter-upgrades.md)；record 保留範圍、flat-frame fallback 與改名改接線見 [Record device 升級](../docs/record-device-upgrades.md)。

- `sync_data.py`：`setup` 預設沿用已儲存的根；首次設定或修改時，用 rclone GUI 選雲端根並保存兩端設定。用 `setup --prefix <prefix>` 或 `link <prefix>` 建立 checkout 資料連結並保存預設 prefix。`copy push|pull` 保留目的端獨有檔案，`sync push|pull` 鏡像並刪除目的端獨有檔案，`bisync [PATH | --all] [--dry-run] [--force] [--state-dir DIR]` 雙向同步個人 Google Drive。首次執行自動接管，之後用 Drive Changes API 更新索引，距上次完整列舉超過 24 小時時重建索引。改名不重傳，遇衝突保留兩端，刪除預設需確認。省略路徑時使用 `.data-sync/prefix`，沒有預設就報錯。只有 `--all` 操作整根。見[資料同步指南](../docs/data-sync.md)和各子命令的 `--help`。

  SQLite 紀錄和 `bisync.lock` 預設放在使用者的 `qubit-measure/result-transfer/bisync-state/`。Linux 從 `$XDG_STATE_HOME` 或 `~/.local/state` 起算，macOS 從 `~/Library/Application Support` 起算，Windows 從 `%LOCALAPPDATA%` 起算。`--state-dir DIR` 可改用其他目錄。遇鎖時按訊息上的 PID 與開始時間確認持有者，等它結束或終止該行程後再試。Linux 和 macOS 可刪除鎖檔，但不會停止原行程；Windows 必須先結束持有者再刪。見[同步紀錄和鎖檔](../docs/data-sync.md#sync-state-and-lock)。
- `sync.py`：**用途待確認**。觀察到 `md2nb` 在 `notebook_md/` 到 `notebook/` 間同步，`nb2md` 反向同步；使用 Jupytext、Git 與工作站環境。會建立或覆寫對應檔案，`md2nb` 不同步時可互動詢問，`nb2md` 直接覆寫。未確認此流程是否仍為正式的 notebook 發布程序。

## 模擬資料庫產生

- `generate_fluxonium_sample.py`：工作站有 NumPy、h5py 與 fluxonium 數值依賴的環境；依參數邊界或 preset、樣本數、flux 網格與能階數計算 sample HDF5，供數值搜尋使用。`--output` 指定輸出檔；已存在時預設拒絕，`--overwrite` 才可覆寫；`--dry-run` 使用 `_dryrun.h5` 輸出。可能耗用大量 CPU 與磁碟，不連接量測硬體。資料庫使用方式見 [fluxdep notebook README](../lib/zcu_tools/notebook/analysis/fluxdep/README.md)。
