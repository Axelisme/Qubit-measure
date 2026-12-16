**讀者：** operator。選擇工作站 GUI、板端 server 或資料作業的入口，先確認它會寫什麼、連到哪裡。

# Scripts

先依[工作站環境](../README.md#其他執行環境)安裝需要的 extra。從 repo 根目錄用 `uv run --directory . --no-sync -- python scripts/<name>.py` 執行工作站腳本。參數見各入口的 `--help` 或程式說明。

## GUI 與板端 server

| 要啟動 | 入口 | 寫入或連線 |
| --- | --- | --- |
| 量測 GUI | [`app/run_measure_gui.py`](app/run_measure_gui.py)、[`app/run_measure_gui.bat`](app/run_measure_gui.bat) | 預設在 `logs/gui/measure/` 寫 session log，開本機控制 socket。允許外部連線會擴大可連線範圍。量測或自訂啟動腳本可連 QICK 硬體。 |
| Fluxonium flux-dependence 分析 | [`app/run_fluxdep_gui.py`](app/run_fluxdep_gui.py)、[`.bat`](app/run_fluxdep_gui.bat) | 本機分析，匯出與工作檔見 [Fluxdep](../lib/zcu_tools/gui/app/fluxdep/README.md)。 |
| Dispersive-shift 分析 | [`app/run_dispersive_gui.py`](app/run_dispersive_gui.py)、[`.bat`](app/run_dispersive_gui.bat) | 本機分析，匯出目標見 [Dispersive](../lib/zcu_tools/gui/app/dispersive/README.md)。 |
| ZCU 板端 server | [`start_server.py`](start_server.py)、[`start_server.ipynb`](start_server.ipynb) | 開 QICK Pyro nameserver 與 proxy server，並載入板端 SoC。 |

工作站 GUI 腳本委派給 [apps 組合根](../apps/README.md)。Fluxdep 和 Dispersive 可用 `--project-root`、`--entry` 與可選的 `--component` 指定啟動時的分析目標；見表中的 app README。

Windows 的 `.bat` 切換到 repo 根目錄，使用 `gui` extra 啟動對應 app，並轉交參數。以下可在 repo 根目錄的 cmd 使用；也可把 `--script` 和路徑加在捷徑「目標」欄末尾。相對腳本路徑以 repo 根目錄為準。

```bat
scripts\app\run_measure_gui.bat --script zcu_lab\kickstart\FTF\startup.py
```

板端使用 PYNQ Python 3.8，不使用工作站的 GUI 環境。在板端 repo 根目錄執行 `python scripts/start_server.py`；先加 `--help` 可查 SoC 版本、port 與網卡選項。腳本按自身位置加入 repo 根，讓 server 啟動時可匯入 [bitfiles](../bitfiles/README.md)。部署時也要讓 `lib/` 中的 [`zcu_tools.qick_remote`](../lib/zcu_tools/qick_remote/README.md) 與板端 QICK 可匯入。

若改用 Notebook，工作目錄設為 `scripts/`。它有一格安裝 `typing_extensions`，並依相對路徑加入 repo 根和 `lib/`。板端部署與實機啟動**待核實**。

## 量測 GUI 啟動腳本

`--script` 接受提供 `startup(ctx)` 的可信 Python 檔案。腳本可開 entry／point、設 alias、建立 tab 或接硬體，執行前先審閱並取得授權。[ADR-0064〈Measure 啟動腳本〉](../docs/adr/0064-process-startup.md#measure-啟動腳本)說明腳本選擇、背景執行和失敗後保留哪些效果。[Measure〈Composition root〉](../lib/zcu_tools/gui/app/measure/README.md#composition-root)說明 clean 啟動的畫面和程式如何呈現腳本失敗。寫腳本看 [startup 教學](../zcu_lab/tutorial/02-startup-and-entry.md)。

[FTF 建立 entry 與啟動](../zcu_lab/simulation_envs/FTF/README.md#建立-entry-與啟動)有完整命令。它用離線資源在資料專案建立 `ftf-demo/initial` 或重開既有 entry，不必先用 entry CLI。用既存的絕對路徑選資料根；[Measure launcher](../apps/measure.py) 在開窗前拒絕不合規的路徑。`result/` 與 `Database/` 由 entry owner 按需建立，這不改變程式或腳本的路徑。

## 資料作業

| 腳本 | 何時用 | 寫入或連線 |
| --- | --- | --- |
| [`upgrade_parameters.py`](upgrade_parameters.py) | 長期升級 Native 檔名、component YAML、predictor JSON 或 record JSONL；整樹匯入不走此入口。 | 先預覽，正式套用先備份再改檔。見 [參數文件升級](../docs/parameter-upgrades.md)、[Record device 升級](../docs/record-device-upgrades.md)。 |
| [`sync_data.py`](sync_data.py) | 設定 LabData 兩端、連結 checkout，或向雲端複製、鏡像與雙向同步。 | 寫本機設定或連結；傳輸可更改兩端檔案，鏡像或雙向同步可刪資料。見 [資料同步指南](../docs/data-sync.md)。 |
| [`sync.py`](sync.py) | 以 Jupytext、Git 同步 `notebook_md/` 與 `notebook/`。**是否為正式發布流程待確認。** | `md2nb` 建立或互動確認覆寫 ipynb；`nb2md` 反向建立或直接覆寫 Markdown。 |
| [`generate_fluxonium_sample.py`](generate_fluxonium_sample.py) | 用數值依賴和指定參數範圍產生 Fluxonium 樣本供搜尋。 | 寫 HDF5，可能占大量 CPU 與磁碟，不連硬體。預演也會寫一份 HDF5。資料庫如何使用見 [Fluxdep Notebook](../lib/zcu_tools/notebook/analysis/fluxdep/README.md)。 |

要選擇舊 spectrum 或其他歷史檔案的轉換工具，見[離線遷移工具](../migrations/README.md#資料狀態--工具--結果)。

[ADR-0072〈可執行投影〉](../docs/adr/0072-module-boundaries.md#可執行投影)說明腳本和共用模組的邊界。[ADR-0068〈分層與連線〉](../docs/adr/0068-remote-transport.md#分層與連線)區分 Measure 遠端控制與 [MCP 組合根](../mcp_servers/README.md)。同步工具如何偵測變更而不讓 rclone 決定覆寫，見 [ADR-0087](../docs/adr/0087-data-sync-change-detection.md)。
