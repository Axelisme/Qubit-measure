**讀者：** lab-author、agent。只建立或重開 FTF entry 與 initial point，不載入模擬或連接儀器。

# FTF entry kickstart

1. 在 repo root 用可信的 [startup.py](startup.py) 啟動 Measure：

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --script zcu_lab/kickstart/FTF/startup.py
   ```

   Windows 的參數見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)；MCP 開新程序的選項見 [Startup scripts](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)。

2. 確認選到 `FTF/initial`。第一次以 [entry-template.yaml](entry-template.yaml) 建 Q1、Q2、coupler、R1、R2、MG12 與 point aliases；重開不覆寫。缺 initial 或 entry 不完整時報錯。舊版元件須[明確升級](../../../docs/parameter-upgrades.md)，不在 startup 轉檔。
## 建檔後的量測準備

只需建檔時，到選定 `FTF/initial` 即可。要量測時，核對接線並連線所需儀器，補齊有效的頻率、時序及其他必填值。Qubit `freq` 留空，量測後再填。範本不預填快磁通 channel 或 module library；Mux 接線查範本的 `MG12.wiring`，對照 [Components〈Wiring〉](../../components/README.md#wiring)。缺 slot 的通道、gain 與其他初值見 [Mux readout 與表單初值](../../v2/mux/README.md#mux-readout-與表單初值)。

Scalar Form 從綁定的 resonator 讀取 slot。既有 point 不自動重綁；手動設定 resonator slot，或照 [OneTone guide](../../v2/onetone/freq/guide.md#use-the-one-pole-fit) 取得並 Apply 模組與 slot。缺 slot 用 readout 範本，不用 qubit 上的舊 slot。

要安裝模擬 SoC、裝置和 demo library，改用 [FTF（fluxonium／transmon／fluxonium）模擬 startup](../../simulation_envs/FTF/README.md#建立-entry-與啟動)，不要把這份接線當成模擬板子的接線。腳本執行與失敗處置依 [ADR-0064](../../../docs/adr/0064-process-startup.md)，startup 與 kickstart 各自維護範本的理由見 [ADR-0097](../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。
