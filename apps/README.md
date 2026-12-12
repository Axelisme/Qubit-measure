# GUI 組合根

**讀者：** operator、framework-dev、agent。查詢 GUI 啟動選項，以及 lab 定義如何交給各 app。

## 查詢啟動選項

在工作站的 repo root 先執行 `uv sync --directory . --extra gui` 安裝 GUI profile，再用 `--help` 查選項。這三個命令只解析 CLI，不會開啟 GUI：

```bash
uv run --directory . --no-sync -- python -m apps.measure --help
uv run --directory . --no-sync -- python -m apps.fluxdep --help
uv run --directory . --no-sync -- python -m apps.dispersive --help
```

去掉 `--help` 才會開啟 GUI。`--project-root` 只改資料根目錄，程式碼和預設 log 仍以 repo root 定位。三個 app 都提供 logging 選項，只有 Measure 提供遠端控制與 startup 腳本選項。這些值屬於本次程序，不寫進 lab 描述。參數範例見 [scripts README](../scripts/README.md#量測-gui-啟動腳本)，初始化 entry 見 [startup 教學](../zcu_lab/tutorial/02-startup-and-entry.md)。

## 從 CLI 組裝 app

[`apps.measure`](measure.py)、[`apps.fluxdep`](fluxdep.py) 與 [`apps.dispersive`](dispersive.py) 都提供 `main(argv: list[str] | None = None) -> int`。各組合根解析 CLI，依套件位置定位 repo root，再呼叫 [`zcu_lab.assembly.lab_definitions()`](../zcu_lab/README.md#lab-組裝與註冊) 取得 frozen `LabDefinitions`。組合根不重組 lab 欄位。

各根用 `functools.partial` 把 lab 描述與程序選項綁到 app 的 behavior，再把所得的零參數 factory 交給 [`zcu_tools.gui.runtime.launch_gui_runtime(spec, options, *, behavior_factory, logging_namespaces)`](../lib/zcu_tools/gui/README.md#process-runtime-runtimepy)。`logging_namespaces` 直接取自 lab。Runtime 先設定 logging，再呼叫 factory，讓註冊和建構的錯誤能寫進 session log。

- Measure 根選擇預設、自訂或 clean startup，並傳入 project root。[`MeasureGuiBehavior`](../lib/zcu_tools/gui/app/measure/app.py) 使用 lab registrar 註冊元件，以 lab 範本建立 experiment registry，再接收 reload policy 與 workflow attachments。
- Fluxdep 與 dispersive 根把 CLI 轉成 [`AnalysisSelection(project_root, entry, component)`](../lib/zcu_tools/gui/app/analysis_project/selection.py)。這一步不開 entry。[`FluxDepGuiBehavior`](../lib/zcu_tools/gui/app/fluxdep/app.py) 與 [`DispersiveGuiBehavior`](../lib/zcu_tools/gui/app/dispersive/app.py) 先註冊 lab 元件，再依選項呼叫 [`AnalysisTarget.open(selection)`](../lib/zcu_tools/gui/app/analysis_project/entry.py)。沒有指定 entry 時不開目標；只給 component 會報錯。兩個入口都不使用 project callback 或舊的 `project` keyword。

只有組合根知道要把哪份 lab 定義交給哪個 app。共用的 [lab 欄位與各入口 Protocol](../docs/adr/0072-module-boundaries.md#lab-定義與組合根) 由 owner 模組定義。Fluxdep 的 planner 與 flux context provider 由 [`zcu_tools.gui.app.fluxdep.core`](../lib/zcu_tools/gui/app/fluxdep/core.py) 宣告型別，根不從 GUI state 重建其輸入。實驗室的接法見 [fluxdep 注入欄位](../zcu_lab/README.md#fluxdep-的寫回與元件-flux)。

## 其他程序入口

`scripts/app/run_*_gui.py` 只呼叫對應的 `main(sys.argv[1:])`；Windows 的 `.bat` 直接以 module 指令啟動。[Measure MCP 組合根](../mcp_servers/README.md) 注入同一種 lab 描述和 GUI module 名稱。Bridge 不依賴使用者啟動腳本的路徑。

框架和 lab 不反向 import `apps` 或 `mcp_servers`。[`.importlinter`](../.importlinter) 的 `composition-roots-above-framework-and-lab` contract 檢查這個依賴方向。遠端程序的分工見 [ADR-0068](../docs/adr/0068-remote-transport.md)。
