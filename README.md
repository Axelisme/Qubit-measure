**讀者：** operator、lab-author、framework-dev、agent。安裝 ZCU-Tools、啟動量測 GUI，或按工作找文件。

# ZCU-Tools

ZCU-Tools 用於 ZCU216／QICK 的量子量測。工作站執行 GUI、Notebook、分析與模擬。實機量測由工作站連到 ZCU 板端的 QICK Pyro server。

## 安裝並啟動量測 GUI

在工作站的 checkout 根目錄安裝。預設 Python 是 3.13，只需要指定 `gui` extra。

```bash
uv sync --directory . --locked --no-dev --extra gui
```

安裝後選一種方式啟動：

- **離線 GUI**：從[模擬環境](zcu_lab/simulation_envs/README.md)選有 GUI startup 的物理模型，照該頁的工作副本和 `--script` 步驟啟動，不必連板。自訂腳本見[量測 GUI 啟動腳本](scripts/README.md#量測-gui-啟動腳本)。
- **實機量測**：預設啟動可能自動重連上次的 SoC。先核對[板端 server](scripts/README.md#gui-與板端-server)與 [bitfile 版本](bitfiles/README.md)，再執行以下命令。開發者查 Python 連線介面，見 [QICK proxy](lib/zcu_tools/qick_remote/README.md)。

```bash
uv run --directory . --no-sync -- python -m apps.measure
```

開窗後，依[操作員共用流程](zcu_lab/v2/operator-workflow.md)選實驗、填表單並保存結果。

## 其他執行環境

| 要做什麼 | 環境或安裝方式 |
| --- | --- |
| 量測 GUI 或 Measure MCP | 工作站 Python 3.13，`gui` extra |
| 不用 GUI 的 FTF 量測練習 | `uv sync --directory . --locked --no-dev --extra client`；QICK 版本見 [套件設定](pyproject.toml) |
| 使用 Quantum Metal／Ansys 做電路設計 | `uv sync --directory . --locked --no-dev --python 3.12 --extra design` |
| 讓 Windows 或 Linux 工作站上的 GUI 模擬使用 OpenCL GPU | 執行 `uv sync --directory . --locked --no-dev --extra gui --extra gpu`。驅動要求與 CPU fallback 見 [GPU backend](lib/zcu_tools/simulate/evolution/README.md#gpu-backend)。 |
| 啟動板端 server | [板端 server 入口](scripts/README.md#gui-與板端-server)說明板端環境和啟動方式。 |
| 開發框架或 lab | 依 [開發環境規則](CLAUDE.md#3-使用正確環境)安裝含 `quality` 的環境。 |

## 按工作找文件

| 需求 | 從哪裡開始 |
| --- | --- |
| 啟動其他 GUI 或使用資料工具 | [Scripts](scripts/README.md) 列入口、設定與副作用；[GUI 組合根](apps/README.md) 列查詢啟動選項的命令。 |
| 用 Notebook 量測、分析或設計電路 | [Notebook 用途入口](notebook_md/README.md)；設計及註冊 CZ 起始波形則看 [FAST-DRAG 指南](docs/fast-drag-guide.md)。 |
| 同步不同電腦的 LabData | [資料同步指南](docs/data-sync.md) 說明本機與雲端設定，以及複製、鏡像與雙向同步的差別。 |
| 開啟或搬移舊資料 | [離線遷移工具](migrations/README.md#choose-a-migration) 區分現行參數升級、歷史工具與封存 Run。 |
| 新增 component、experiment 或 recipe | 從 [lab 教學](zcu_lab/tutorial/README.md) 動手；[zcu_lab 入口](zcu_lab/README.md) 列各類定義的位置。 |
| 派 agent 操作量測 | 先用 [量測任務 skill](.agents/skills/measure-task/SKILL.md) 規劃，再依 [GUI 操作 skill](.agents/skills/run-measure-gui/SKILL.md) 核對連線與授權。 |
| 設定 Measure MCP 的 stdio 程序 | [MCP 組合根](mcp_servers/README.md) 說明如何啟動與注入 lab。 |
| 查量測經驗 | 先[核對知識庫入口](.agents/skills/measure-task/references/knowledge.md#核對入口)，再查[經驗的適用性](.agents/skills/measure-task/references/knowledge.md#查找與適用性)。 |
| 釐清量測和分析用語 | [量測領域詞彙](docs/CONTEXT.md) 說明參數、量測成果與分析交接。 |
| 維護框架 | 從 [實驗層](lib/zcu_tools/experiment/README.md) 或 [GUI](lib/zcu_tools/gui/README.md) 找介面。跨模組決策見 [ADR 索引](docs/adr/README.md)。 |
| 新增或審查程式與文件 | [測試目錄與 fixture](tests/README.md) 指出測試歸屬；[品質工具](tools/README.md) 說明 gate 與報表；[程式碼品質](docs/code-quality.md) 與 [文件規範](docs/documentation.md) 列審查判準。 |
