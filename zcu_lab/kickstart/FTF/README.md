# FTF entry kickstart

**讀者：** lab-author、agent。用 startup 腳本建立或重開 FTF entry 與 initial point。

此腳本只建立或重開 FTF entry，不連線 SoC 或 device，也不載入模擬環境。
在 repo root 執行 `uv run --directory . --no-sync -- python -m apps.measure --script zcu_lab/kickstart/FTF/startup.py`，或在 MCP 呼叫 `connect(launch="new", script="/absolute/path/to/zcu_lab/kickstart/FTF/startup.py")`。
Windows 也可將相同的 `--script` 參數傳給 [`run_measure_gui.bat`](../../../scripts/README.md#gui-與板端-server)。
首次執行會按相鄰的 `entry-template.yaml` 建立 Q1、Q2、coupler、R1、R2、MG12 的 global 參數，建立並選取 `initial` point，再保存該 point 的 aliases。
Component 範本使用 `schema_version: 3`，每顆 qubit 的 `flux` 初始為 `{offset: null, period: {}}`。既有 v1／v2 文件須先經[長期升級入口](../../../docs/parameter-upgrades.md)轉換，startup 不自動升級。
FTF 已存在時只重開並選取 `initial`，不覆寫元件或 aliases；缺少該 point 或 entry 不完整時會報錯，已完成的操作不會自動回滾。
Kickstart 範本預填示意 qubit energies 與 R1／R2 頻率 7190／7080 MHz；模擬用 entry 範本則省略這些值，由 FTF YAML 定義物理模型。兩份範本都不含 module library 或校準完成的量測參數。使用 kickstart 量測前須自行確認接線、填入有效參數並連線所需硬體。
範本的 `wiring.ch: 2/3` 是 Q1／Q2 charge drive，`flux_dev` 是 DC 裝置名稱，不是快速磁通 generator。範本不預填 flux pulse channel。FTF 模擬器另支援 `flux_lines.f1/coupler/f2`，要使用時先在自己的模擬 YAML 宣告獨立 generator 與 Phi0/gain 校準，再讓 program 的 pulse 使用相同 channel。不要把 `DriveLine.operator: flux` 的 DC 小訊號校準當成這項設定。此 startup 仍只建 entry，不載入這些模擬設定。欄位、`t4`／`adiabatic_map`／`flux_dop853` 路由及 ramp 期間不做 population 弛豫的限制見 [Flux lines 指南](../../simulation_envs/FTF/field-guide.md#flux-lines序列內磁通校準與濾波)。

單音讀出由 resonator 擁有。使用 `onetone/freq` 的 One pole Analyze 並 Apply module 與 slot 後，`R1.module.readout` 指向 `R1.readout.readout_rf`，R2 同理。單 qubit 表單透過 `resonator: $qubit.resonator` alias 讀取綁定 resonator 的 slot。既有 point 不自動遷移，需用 One pole Analyze 取得提案或手動設定 resonator 的 slot，否則使用 readout 範本，不讀 qubit 上的舊 readout slot。

R1／R2 wiring 保留 pulse ch 0／ro_ch 0。MG12 另填 mux `wiring.gen_ch: 1`、`wiring.ro_ch: [1, 2]`，依序對應 R1／R2。八張 mux 表單缺 readout slot 時，Open／Defaults 從 group wiring 補通道，tone gain 補 0.1；頻率與 timing 等其餘必填值仍須確認。Qubit `freq` 保留 null，待量測後再填。若要使用校準過的完整 readout，可按[接線步驟](../../simulation_envs/FTF/field-guide.md#generatoradc-與-entry-接線對照)建立 library 模組並綁定 `MG12.module.readout`。
