**讀者：** lab-author、agent。為六顆 fluxonium 建立 entry 與 initial point，不安裝 SoC 或註冊 live device。

# Six-fluxonium entry kickstart

1. 在 repo root 用可信的 [startup.py](startup.py) 啟動 Measure。如果要隔離資料，加 `--project-root /absolute/path/to/existing-directory`。

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --script zcu_lab/kickstart/six_fluxonium/startup.py
   ```

   Windows 的參數見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)；MCP 開新程序的選項見 [Startup scripts](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)。

2. 確認選到 `six-fluxonium/initial`。首次用 [entry-template.yaml](entry-template.yaml) 建 qubits、resonators、MG123456 及 aliases。重開保留元件與 aliases；缺 point 或 entry 不完整時報錯。舊版元件文件須[明確升級](../../../docs/parameter-upgrades.md)。只需建檔時，到這一步即可。

## 建檔後的量測準備

範本只放元件、彼此的對應關係與 aliases，不填未知的數值。通道、頻率、`mixer_freq`、飛行時間、電路能量與 `flux_dev` 都留空，知道後在 GUI 填：

1. 開 Inspect 的 Parameters 頁，Destination 選 `initial`。元件樹會列出每個可填的欄位，未填的顯示 `null` 或 `(unset)`。
2. 雙擊 Value 填值。通道各欄的意義見 [Components〈Wiring〉](../../components/README.md#wiring)，mux 的 `ro_ch` 依 `resonators` 順序填，例如 `[0, 1, 2, 3, 4, 5]`。
3. 重新開啟 tab 或按 Defaults，表單才帶入新值。之後的 point 用 `Clone point` 從 `initial` 複製；`Inherit Global` 只複製 global，不含填在 `initial` 的值。

`flux_dev` 要先連上 DC 電源，再填它的裝置名稱。填了 GUI 沒有的裝置，flux 表單會打不開。每顆 qubit 的 `flux_dev` 填局部線，MG123456 填共用 coil。

Scalar `qubit` alias 不改 mux 的順序。範本不含 library 或量測校準。

可從 [Lookback](../../v2/lookback/guide.md) 找讀出時序，再由 [Range Find](../../v2/onetone/range_find/guide.md) 定位共振、[Mux OneTone](../../v2/mux/onetone/guide.md) 細掃。後續頻譜、Rabi 與 coherence 入口見 [Mux guide](../../recipes/mux-guide.md)；實際 Run 前先填好接線、連線所需儀器，再補有效的量測輸入。`mux/onetone` 若沒有 readout slot，其 trigger 與 pulse length 仍要補。哪些欄位會自動帶入、哪些須補，見 [Mux readout 與表單初值](../../v2/mux/README.md#mux-readout-與表單初值)。Flux 掃描後的 period、offset 與原始擬合保存見 [ADR-0082](../../../docs/adr/0082-component-flux-frame.md)。

要用離線 SoC 及 mock devices，另選 [six-fluxonium 模擬 startup](../../simulation_envs/six_fluxonium/README.md)。腳本選擇和失敗處置見 [ADR-0064](../../../docs/adr/0064-process-startup.md)；兩種範本的分工見 [ADR-0097](../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。
