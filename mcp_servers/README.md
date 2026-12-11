# mcp_servers

**讀者：** framework-dev、agent。啟動並維護注入實驗室定義與 GUI module 的 MCP 組合根。

這裡放 measure-gui MCP 的組合根，使用工作站 Python 3.13 GUI/MCP profile。
`measure.py` 呼叫唯一的 `zcu_lab.assembly.lab_definitions()`，將 frozen lab 描述與 `gui_module="apps.measure"` 交給
`zcu_tools.mcp.measure.server.main(lab, *, gui_module)`。
Server 依自己的 `MeasureMcpLab` Protocol 註冊 components 並取得 recipes，不逐項接收 registrar 或 recipe 清單。
Workflow 工具由同一 measure server 提供。GUI behavior 從 lab 取得 workflow attachments，MCP 不組裝 workflow Engine。

Agent 做獨立分析時直接在腳本呼叫 lib 工具，不經 MCP。見 [ADR-0075](../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。
四個 lab 消費入口與 C13／C16 的理由見 [ADR-0072](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。
公開 `main()` 委派 lib server，不另解析 CLI 參數。

```bash
uv run --directory <worktree> --no-sync -- python mcp_servers/measure.py
```

Repo 的 `.mcp.json`、`.codex/config.toml` 與 `.pi/mcp.json` 都使用這個入口，不另開 workflow server。
啟動 stdio server 不自行連接儀器或啟動 GUI。Agent 必須明確呼叫 lifecycle tools；量測與硬體操作仍須取得當次授權。
Bridge 在 repo root 以目前 interpreter 執行 `python -m apps.measure`，不讀取 `scripts/` 路徑。
EOF 只清理 MCP session 並斷線，不關閉 GUI 或硬體。工具與回覆見 [Measure MCP](../lib/zcu_tools/mcp/measure/README.md)。

`apps/` 與 `mcp_servers/` 同層，可 import lab 定義與 framework，兩者互不 import。
Framework 與 lab 不反向 import 組合根，由 `.importlinter` 的 `composition-roots-above-framework-and-lab` 保護，依據見 [ADR-0068](../docs/adr/0068-remote-transport.md)。
使用者 GUI 薄殼、板端與資料入口放在 [scripts/](../scripts/README.md)，品質檢查放在 [tools/](../tools/README.md)。
Agent 的 workflow 行為驗證使用 measure 的 headless facet、RPC 與 MCP 合成案例，不啟動第二份 session。
