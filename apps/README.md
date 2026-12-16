**讀者：** operator、framework-dev、agent。查 GUI 啟動選項，或從 CLI 追到 lab 和框架的接縫。

# GUI 組合根

## 查詢啟動選項

先依[工作站安裝步驟](../README.md#安裝並啟動量測-gui)安裝 GUI 環境，再在 repo 根目錄執行。這些命令只印出選項，不開窗。

```bash
uv run --directory . --no-sync -- python -m apps.measure --help
uv run --directory . --no-sync -- python -m apps.fluxdep --help
uv run --directory . --no-sync -- python -m apps.dispersive --help
```

去掉 `--help` 就會啟動該 GUI。Measure 可設定檔案記錄與遠端控制；啟動時選用的資源、資料根和腳本範例見[量測 GUI 啟動腳本](../scripts/README.md#量測-gui-啟動腳本)。

Fluxdep 與 Dispersive 是本機分析 GUI，不開控制 socket。兩者接受 `--project-root`、`--entry`、`--component`；未指定 entry 不開目標，只給 component 會報錯。分析及匯出方式見 [Fluxdep](../lib/zcu_tools/gui/app/fluxdep/README.md) 與 [Dispersive](../lib/zcu_tools/gui/app/dispersive/README.md)。

## 從 CLI 組裝 app

[`apps.measure`](measure.py)、[`apps.fluxdep`](fluxdep.py) 與 [`apps.dispersive`](dispersive.py) 的 `main(argv)` 先解析 CLI，再呼叫 [`zcu_lab.assembly.lab_definitions()`](../zcu_lab/README.md#lab-組裝與註冊)。各根將 frozen lab 描述與本次程序設定綁入零參數 behavior factory，把 lab 的 `logging_namespaces` 和 factory 交給 [`launch_gui_runtime`](../lib/zcu_tools/gui/runtime.py)。Runtime 先設定 logging，再建立 behavior，讓註冊與建構失敗也能記錄。預設 log 位置以 checkout 為根，不隨資料根移動。

[ADR-0064〈GUI 啟動組裝與資源交接〉](../docs/adr/0064-process-startup.md)說明組合根、runtime 與 app 如何交接。[ADR-0072〈Lab 定義與組合根〉](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)說明共用的 lab 欄位、各入口的 Protocol 與匯入方向。Measure 的控制 socket 與 MCP 如何分工，見 [ADR-0068〈分層與連線〉](../docs/adr/0068-remote-transport.md#分層與連線)。
