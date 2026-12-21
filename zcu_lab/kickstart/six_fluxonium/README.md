**讀者：** lab-author、agent。為六顆 fluxonium 建立 entry 與 initial point，不安裝 SoC 或註冊 live device。

# Six-fluxonium entry kickstart

1. 在 repo root 用可信的 [startup.py](startup.py) 啟動 Measure。如果要隔離資料，加 `--project-root /absolute/path/to/existing-directory`。

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --script zcu_lab/kickstart/six_fluxonium/startup.py
   ```

   Windows 的參數見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)；MCP 開新程序的選項見 [Startup scripts](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)。

2. 確認選到 `six-fluxonium/initial`。首次用 [entry-template.yaml](entry-template.yaml) 建 qubits、resonators、局部和共用 DC 線、MG123456 及 aliases。電源元件只是記錄，並未連線。重開保留元件與 aliases；缺 point 或 entry 不完整時報錯。舊版元件文件須[明確升級](../../../docs/parameter-upgrades.md)。
## 建檔後的量測準備

只需建檔時，到選定 `six-fluxonium/initial` 即可。要量測時，核對範本中的 drive、pulse readout 與 mux wiring，再填實測參數。Scalar `qubit` alias 不改 mux 的順序；每顆 qubit 的 `flux_dev` 指向局部線，MG123456 指向共用 coil。範本不含 library 或量測校準，頻率、LO 與時序初值不可當成實測。相同欄位如何對應通道與裝置，見 [Components](../../components/README.md#wiring)。

可從 [Lookback](../../v2/lookback/guide.md) 找讀出時序，再由 [Range Find](../../v2/onetone/range_find/guide.md) 定位共振、[Mux OneTone](../../v2/mux/onetone/guide.md) 細掃。後續頻譜、Rabi 與 coherence 入口見 [Mux guide](../../recipes/mux-guide.md)；實際 Run 前先核對接線、連線所需儀器，再補有效的量測輸入。範本不填飛行時間，`mux/onetone` 若沒有 readout slot，其 trigger 與 pulse length 仍要補。哪些欄位會自動帶入、哪些須補，見 [Mux readout 與表單初值](../../v2/mux/README.md#mux-readout-與表單初值)。Flux 掃描後的 period、offset 與原始擬合保存見 [ADR-0082](../../../docs/adr/0082-component-flux-frame.md)。

要用離線 SoC 及 mock devices，另選 [six-fluxonium 模擬 startup](../../simulation_envs/six_fluxonium/README.md)，不要沿用 kickstart 的通道設定。腳本選擇和失敗處置見 [ADR-0064](../../../docs/adr/0064-process-startup.md)；兩種範本的分工見 [ADR-0097](../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。
