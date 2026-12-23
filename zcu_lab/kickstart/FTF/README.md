**讀者：** lab-author、agent。只建立或重開 FTF entry 與 initial point，不載入模擬或連接儀器。

# FTF entry kickstart

1. 在 repo root 用可信的 [startup.py](startup.py) 啟動 Measure：

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --script zcu_lab/kickstart/FTF/startup.py
   ```

   Windows 的參數見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)；MCP 開新程序的選項見 [Startup scripts](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)。

2. 確認選到 `FTF/initial`。第一次以 [entry-template.yaml](entry-template.yaml) 建 Q1、Q2、coupler、R1、R2、MG12 與 point aliases；重開不覆寫。缺 initial 或 entry 不完整時報錯。舊版元件須[明確升級](../../../docs/parameter-upgrades.md)，不在 startup 轉檔。只需建檔時，到這一步即可。

## 建檔後的量測準備

範本只放元件、彼此的對應關係與 aliases，不填未知的數值。通道、頻率、`mixer_freq`、飛行時間、電路能量與 `flux_dev` 都留空，知道後在 GUI 填：

1. 開 Inspect 的 Parameters 頁，Destination 選 `initial`。元件樹會列出每個可填的欄位，未填的顯示 `null` 或 `(unset)`。
2. 雙擊 Value 填值。通道各欄的意義見 [Components〈Wiring〉](../../components/README.md#wiring)，mux 的 `ro_ch` 依 `resonators` 順序填，例如 `[1, 2]`。
3. 重新開啟 tab 或按 Defaults，表單才帶入新值。之後的 point 用 `Clone point` 從 `initial` 複製；`Inherit Global` 只複製 global，不含填在 `initial` 的值。

`flux_dev` 要先連上 DC 電源，再填它的裝置名稱。填了 GUI 沒有的裝置，flux 表單會打不開。

範本也不含 module library。缺 slot 的通道、gain 與其他初值見 [Mux readout 與表單初值](../../v2/mux/README.md#mux-readout-與表單初值)。

Scalar Form 從綁定的 resonator 讀取 slot。既有 point 不自動重綁；手動設定 resonator slot，或照 [OneTone guide](../../v2/onetone/freq/guide.md#use-the-one-pole-fit) 取得並 Apply 模組與 slot。缺 slot 用 readout 範本，不用 qubit 上的舊 slot。

要安裝模擬 SoC、裝置和 demo library，改用 [FTF（fluxonium／transmon／fluxonium）模擬 startup](../../simulation_envs/FTF/README.md#建立-entry-與啟動)。腳本執行與失敗處置依 [ADR-0064](../../../docs/adr/0064-process-startup.md)，startup 與 kickstart 各自維護範本的理由見 [ADR-0097](../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。
