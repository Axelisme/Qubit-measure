**讀者：** framework-dev、lab-author。驗證六顆 fluxonium 的局部偏壓、共用線圈與通道配置。

# Six-fluxonium YAML

從 [`zcu_tools.simulators.six_fluxonium.config`](__init__.py) 使用 `load_six_fluxonium(path)` 或 `parse_six_fluxonium(document)`。前者讀 YAML，後者驗證已解碼的值。回傳不可變的 `SixFluxoniumSettings`，不建立裝置或數值模型。函式 docstring 列檔案錯誤與 dotted field diagnostics。格式為 `zcu.six-fluxonium`，版本是嚴格的整數 `1`。佈線案例見 [Lab 預設模型](../../../../../zcu_lab/simulation_envs/six_fluxonium/default.yaml)與[設定指南](../../../../../zcu_lab/simulation_envs/six_fluxonium/field-guide.md)。

依 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)及 [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)，模型指定通道身分，caller 另給 board profile。Schema 先驗證模型接線，環境組裝時才檢查 board 能力。

## 六個電路與接線

`qubits.Q1` 至 `Q6` 是固定角色，`qubits.ordered()` 依電路順序回傳，不依 YAML 的 key 順序。每個 `dc_bias.source` 名為 `Q1_bias` 至 `Q6_bias`；頂層 `dc_source` 是 `coil_bias`。兩種 source 都用 A。各電路有獨立的 local 和 coil 零磁通電流與帶符號的週期；負週期反轉磁通方向。單位、界限及 driver 初值見 [`CurrentSource`、`CircuitBias`](schema.py)，取數時的組合見 [Six 的偏壓快照](../environment/README.md)。

`mux_gen_ch` 和 `pulse_gen_ch` 不可相同。每顆 qubit 的 `readout.drive.gen_ch` 都指共用 mux generator。微波 `drive_line.gen_ch` 各自獨立，不可重用任一讀出 generator；每個 `readout.adc.ro_ch` 也要不同，並和 `pulse_ro_ch` 分開。沒有 fast-flux 欄位。驗證見 [`SixFluxoniumSettings`](schema.py)，頻率路由見 [Six〈Routing and acquisition〉](../environment/README.md#routing-and-acquisition)。

## 共用與逐電路設定

| 位置 | 用途 |
| --- | --- |
| 頂層 `numerics` | `routing_cache_bytes` 選[六腔合計的 routing 預算](../environment/README.md#cache-budgets)。`slow_envelope_segments_per_period` 在組裝時覆用到所有六腔；兩項都須填。詳見 [`SixFluxoniumNumerics`](schema.py)。 |
| 頂層 `numerics.telemetry`、`numerics.debug_capture` | 開關、摘要與 buffer 範圍見 [Six〈Acquire telemetry〉](../environment/README.md#acquire-telemetry)和 [Six〈Debug capture〉](../environment/README.md#debug-capture)。 |
| 各 `qubits.Qn` | 電路、接收器、solver 及截斷各自設定。巢狀必要數值、可為 null 的 seed 與 occupation、receiver 背景形狀，依 [Single 的欄位契約](../../single_fluxonium/config/README.md#驗證入口)。 |
| 各 `qubits.Qn.drift` | 適用 [Single 的損耗漂移 schema](../../single_fluxonium/config/README.md#驗證入口)。怎樣派生獨立 RNG 與寫逐 qubit 真值，見 [Six〈Independent coherence drift〉](../environment/README.md#independent-coherence-drift)。 |
