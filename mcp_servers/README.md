**讀者：** agent、framework-dev。設定 Measure MCP 的 stdio 程序，並查 lab 與 GUI 的注入位置。

# MCP 組合根

## 啟動 Measure MCP

用[工作站 GUI 環境](../README.md#安裝並啟動量測-gui)，從 repo 根目錄啟動：

```bash
uv run --directory . --no-sync -- python mcp_servers/measure.py
```

Repo 的 [Claude](../.mcp.json)、[Codex](../.codex/config.toml) 和 [Pi](../.pi/mcp.json) 設定指向這支程式。它在 stdio 等待工具呼叫，不自行開 GUI 或連儀器。用 [Measure MCP〈連線與觀察〉](../lib/zcu_tools/mcp/measure/operations.md#連線與觀察)選擇 attach 或 launch；量測與硬體操作仍須取得當次授權。EOF 清理 MCP session 並斷線，不關閉 GUI 或硬體。

## 注入 lab 和 GUI 入口

[`mcp_servers.measure.main()`](measure.py) 不另解析 CLI。它將 [`zcu_lab.assembly.lab_definitions()`](../zcu_lab/README.md#lab-組裝與註冊)、`gui_module="apps.measure"` 和 `lab_package="zcu_lab"` 傳給 [`zcu_tools.mcp.measure.server.main`](../lib/zcu_tools/mcp/measure/server.py)。[`Bridge`](../lib/zcu_tools/mcp/core/bridge.py) 以目前的 interpreter 從 repo 根目錄執行 `python -m apps.measure`，不經 `scripts/app/` 的啟動檔。`lab_package` 指出每次 [`recipe_run`](../lib/zcu_tools/mcp/measure/execution.md#執行-recipe-檔) 要重新載入的套件。

[ADR-0072〈Lab 定義與組合根〉](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)列注入的 Protocol；[〈分層〉](../docs/adr/0072-module-boundaries.md#分層)與[〈可執行投影〉](../docs/adr/0072-module-boundaries.md#可執行投影)列組合根的匯入方向及檢查它的 contracts。[ADR-0068〈分層與連線〉](../docs/adr/0068-remote-transport.md#分層與連線)說明 Bridge 與 GUI 的責任，[〈Workflow 使用同一 measure owner〉](../docs/adr/0068-remote-transport.md#workflow-使用同一-measure-owner)說明為何不另開 workflow server。[ADR-0075〈L3 跨實驗整合分析〉](../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)說明何時跳過 MCP，直接用 Python 做分析。要找 workflow 合成驗證接縫，見[測試 README 的 owner 對照](../tests/README.md#跨接縫時找哪個-owner)。
