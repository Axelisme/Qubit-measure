**讀者：** framework-dev、lab-author。載入單電路模型 YAML，查驗證和欄位的物理單位。

# Single-fluxonium YAML

從 [`zcu_tools.simulators.single_fluxonium.config`](__init__.py) 匯入 `load_single_fluxonium(path)`；若已解碼，呼叫 `parse_single_fluxonium(document)`。兩者回傳不可變的 `SingleFluxoniumSettings`，不建立模型或裝置。函式 docstring 列 YAML、檔案與欄位錯誤。格式是 `zcu.single-fluxonium`，版本是整數 `1`。可對照 [Lab 預設模型](../../../../../zcu_lab/simulation_envs/single_fluxonium/default.yaml)和[欄位指南](../../../../../zcu_lab/simulation_envs/single_fluxonium/field-guide.md)。

依 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)及 [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)，模型 YAML 不是 board profile 或 entry template。操作用的初值與 aliases 另見 [Lab 的 entry template](../../../../../zcu_lab/simulation_envs/single_fluxonium/entry-template.yaml)。

## 驗證入口

| 設定 | 如何選或查契約 |
| --- | --- |
| `chip`、`dc_bias` | 一個電路、一個 A/V DC source。從 [schema 的 `Chip`、`DCBias`](schema.py) 查能量、溫度和 DC 換算。 |
| `drive_lines`、`flux_line` | 至少一條微波線，每條以自己的複數係數驅動同一 charge operator。無 fast flux 就省略 `flux_line` 或給 null。來源名稱與 generator 不可撞名或重疊；ADC 是另一個 namespace。讀取單條 `drive_line` 時會正規化成 `drive_lines`，不能同時給兩種欄位。 |
| `readout` | 一個物理腔與一個 receiver。依 [ADR-0094 的固定訊號契約](../../../../../docs/adr/0094-simulation-readout.md#固定訊號契約與重現)，模型的 receiver 用一個純量等向白噪音 PSD，不填樣本 covariance。欄位見 [共用 `Receiver` 型別](../../../resources/simulation_schema.py)。 |
| `drift` | 省略或 null 保持固定損耗。選 `q_cap`、`xqp`、`aphi` 中要漂移且目前為正的項；[`DriftParameter`、`CoherenceDrift`](schema.py) 定義 `sigma`、`tau_s` 和驗證。生效時機見 [Single 的漂移接線](../environment/README.md#coherence-drift-and-simulated-time)。 |
| `numerics` | [`Truncation`、`Numerics`](schema.py) 定義截斷、solver 與投影欄位；選 pruning floor 前先看[近似與誤差上界](../environment/README.md#complete-timelines)。輸出開關見[共用 telemetry](../../README.md#acquire-telemetry)與[debug capture](../../README.md#debug-capture)。 |

YAML 要明填 `numerics.seed`、`numerics.slow_envelope_segments_per_period`、`numerics.projection_prune_floor` 及 `readout.resonator.thermal_occupation`。Seed 為 null 時在組裝時選定一次；occupation 為 null 時取模型溫度的 Bose 平衡。Receiver 即使停用背景 ripple 和 slope，也要填 `background.ripple_period_mhz` 與 `background.pivot_ghz`；停用用零 depth 和 slope，而非省略這兩個形狀欄。單位與驗證以 [`Receiver` 和背景型別](../../../resources/simulation_schema.py)為準。
