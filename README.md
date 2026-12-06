# ZCU-Tools

**讀者：** operator、lab-author、framework-dev、agent。查找 ZCU-Tools 的執行環境和文件入口。

ZCU-Tools 是 ZCU216/QICK 的量子量測工具集。工作站執行量測 GUI、Notebook、分析與模擬；ZCU 板端提供 QICK Pyro server。連接硬體前，先確認板端環境與資產版本。

**Last updated:** 2026-11-27

## 執行環境

- 工作站預設 Python 3.13，供 GUI、量測 runtime 與 MCP 使用；`design` / `quantum-metal` / Ansys stack 使用 Python 3.12。
- ZCU 板端獨立使用 PYNQ Python 3.8，不共用工作站的 uv 環境。

工作站在目標 worktree 安裝所需 profile；例如量測 GUI 使用 `uv sync --directory <worktree> --extra gui`。`client` extra 會從 upstream Git 安裝 QICK。其他環境要求依 [repo 操作指引](CLAUDE.md) 和 [腳本入口](scripts/README.md) 確認。

若要在 Windows 或 Linux 的工作站讓 GUI 模擬使用 OpenCL GPU，先安裝提供 `cl_khr_fp64` 的 GPU 驅動，再執行 `uv sync --directory <worktree> --locked --no-dev --extra gui --extra gpu`。`gpu` extra 安裝 lockfile 中的 `pyopencl`，不安裝驅動。沒裝 extra 或找不到可用 GPU 時，模擬照常使用 CPU。適用的脈衝與選路方式見 [GPU backend](lib/zcu_tools/simulate/evolution/README.md#gpu-backend)。

板端以其 Python 3.8 啟動 [`scripts/start_server.py`](scripts/README.md#gui-與板端-server) 或 [`scripts/start_server.ipynb`](scripts/start_server.ipynb)；需要 repo-root 的 [`bitfiles/`](bitfiles/README.md) 與 `lib/`，不能用工作站的 GUI 啟動命令代跑。其餘使用者 GUI 與資料處理入口，以及網路和資料寫入副作用，見 [scripts/README.md](scripts/README.md)。Workflow 在 measure GUI 的 Workflow tabs 執行，與 Experiment tabs 共用 session 與 RUN lease。離線驗證使用同一 measure GUI 與合成註冊清單。

## 操作與量測

第一次使用 measure GUI 時，先依上方說明安裝 `gui` extra，再啟動：

```bash
uv run --directory <worktree> --no-sync -- python -m apps.measure
```

依[操作員共用流程](zcu_lab/v2/operator-workflow.md)開啟實驗、設定表單和保存結果。

- [量測領域詞彙](docs/CONTEXT.md) 說明參數、量測成果與分析交接用語。
- [FAST-DRAG 設計指南](docs/fast-drag-guide.md) 說明如何設計及註冊 CZ 起始波形，再接到 CZ 校準路線。
- [多台電腦的資料同步](docs/data-sync.md)：用 `scripts/sync_data.py` 設定本機 LabData 與雲端根，選擇複製、單向鏡像或雙向同步。設定 checkout 的 prefix 時，工具會一併建立資料連結。
- [Notebook 用途入口](notebook_md/README.md) 指向量測、分析與電路設計主題；執行流程由各 Notebook 說明。

## 資料遷移與升級

- [舊資料遷移](docs/storage-migration.md) 說明 dry-run、正式執行、備份與中斷後重跑。
- [Component flux 升級](docs/flux-migration.md) 說明 v1→v2→v3 的來源宣告、診斷與重新校準。
- [Component 參數升級](docs/parameter-upgrades.md) 說明文件版本、預覽、套用與還原。
- [Record device 升級與改名改接線](docs/record-device-upgrades.md) 說明歷史 record 的分類、修復與備份。

## 實驗與 lab 擴充

第一次擴充 `zcu_lab/` 時，先依[教學](zcu_lab/tutorial/README.md)新增 component、experiment 或 recipe。從 [zcu_lab 入口](zcu_lab/README.md)查各類定義的位置。

## 量測 agent

接到量測任務時，先讀[量測任務 skill](.agents/skills/measure-task/SKILL.md)建立任務地圖。使用 GUI 前，依 [GUI 操作 skill](.agents/skills/run-measure-gui/SKILL.md)核對連線與操作授權。[Measure MCP README](lib/zcu_tools/mcp/measure/README.md)說明啟動方式與工具契約。

## 框架開發

- [文件規範](docs/documentation.md) 說明文件語言、讀者宣告、連結與決策紀錄的規則。
- [實驗層](lib/zcu_tools/experiment/README.md) 與 [GUI](lib/zcu_tools/gui/README.md) 的 README 說明模組責任與介面；跨模組決策見 [ADR](docs/adr/README.md)。
- [測試目錄與 fixture](tests/README.md) 說明案例歸屬；[程式碼品質](docs/code-quality.md) 說明 review 判準。
- [Measure MCP workflow 工具](lib/zcu_tools/mcp/measure/README.md#workflow-tools) 使用明確的 workflow 名稱、tab_id 與 native run_id，不受 GUI toggle 或選中 tab 影響。
- [GUI 組合根](apps/README.md) 提供 `python -m apps.measure`、`apps.fluxdep`、`apps.dispersive`，使用者薄殼仍在 `scripts/app/`。
- [Agent MCP 組合根](mcp_servers/README.md) 使用工作站 GUI/MCP profile，注入 lab 定義與 repo 啟動設定。使用者入口放在 `scripts/`，框架仍在 lib。
- [品質工具](tools/README.md) 說明 gate、ratchet 與報表的執行及判讀。開發操作與環境仍依 [repo 操作指引](CLAUDE.md)。
