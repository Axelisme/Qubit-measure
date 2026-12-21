**讀者：** framework-dev、lab-author。載入 FTF 模型 YAML，定位欄位及接線驗證錯誤。

# FTF 模型設定

用 [`load_ftf(path)`](__init__.py) 讀 UTF-8 YAML；已有解碼結果時用 [`parse_ftf(document)`](__init__.py)。兩者回傳不可變的 `FTFSettings`，不建立裝置或求解物理模型。文件頂層使用 `format: zcu.ftf` 和整數 `version: 2`。載入錯誤指出檔案和欄位路徑；`parse_ftf` 沒有檔案路徑可報。YAML 的 key 與 merge 語意由 [`resources.yaml.load_yaml`](../../../resources/yaml.py) 定義。

填欄位、看單位與範例，讀 [FTF YAML 欄位指南](../../../../../zcu_lab/simulation_envs/FTF/field-guide.md)。建立工作副本與 entry，讀 [FTF 啟動方式](../../../../../zcu_lab/simulation_envs/FTF/README.md#建立-entry-與啟動)。模型接線和獨立板卡的責任見 [ADR-0097〈Python 是環境入口，preset 的 YAML 是參數〉](../../../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。模型設定為何與數值機制分開，見 [ADR-0072 的 simulate 與 simulators 邊界](../../../../../docs/adr/0072-module-boundaries.md)。

設定通過後，從 [FTF 環境](../environment/README.md) 查如何接上板卡、Program 控制與 ADC。模型的基底與截斷限制見 [FTF physics](../physics/README.md)。

## 欄位與驗證入口

| 要查的設定 | 契約 |
| --- | --- |
| `chip`、`dc_bias` | [`Chip`、`DCBias`、`DCSource`、`LoopMap`](schema.py) 定義電路、具名 A/V 電源、限值與三迴路的校準。 |
| `design` | [`FluxoniumDesign`](schema.py) 定義按 entry qubit 名稱給定的獨立初猜；缺欄位不從 `chip` 或 `dc_bias` 補。 |
| `drift` | [`FTFDrift`、`SquidDrift`、`FTFSettings.drift_losses`](schema.py) 定義可漂移的損耗和正初值前提；時鐘與 truth 檔在[環境的損耗漂移](../environment/README.md#acquisition-clock-and-loss-drift)。 |
| `drive_lines`、`flux_lines` | [`DriveLine`、`FTFFluxLines`](schema.py) 分開固定 DC 的微波校準與序列內的時變磁通校準。 |
| `readout` | [`Readout`、`MuxReadoutSource`、`Resonator`](schema.py) 分開 pulse、選填 mux、接收校準與物理共用線路。`Readout.receivers` 的順序是 pulse 接著 mux 設定順序，不是取數輸出順序。 |
| `numerics` | [`Truncation`、`Numerics`](schema.py) 定義截斷、seed、投影門檻及診斷開關。`retained_levels` 的執行期用途見[維度選擇](../environment/README.md#dimension-selection)。 |

共用的物理純量、接收器與 solver 欄位見 [`resources.simulation_schema`](../../../resources/simulation_schema.py)。共用的快磁通線路與漂移參數見 [`FluxLine` 和 `DriftParameter`](../../single_fluxonium/config/schema.py)。

## 查接線錯誤

- `drive_lines.<name>.operator` 和校準欄位要成對，見 [`DriveLine` 的 operator 驗證](schema.py)。兩種磁通輸入的數值差別見 [FTF 控制算符](../physics/README.md#控制算符與損耗)和[快磁通脈衝](../environment/README.md#flux-pulses)。
- 一個 generator 不可同時綁 drive、快磁通、pulse 讀出或 mux 讀出，也不可綁兩條同類線路。快磁通碰撞會指出雙方欄位及 channel，例如 `flux_lines.f1.gen_ch: channel 2 is also bound to drive_lines.mw.gen_ch`。快磁通的 key 是 `f1`、`coupler` 或 `f2`；不同迴路可用相同的線路顯示名稱。
- Mux 的 `ro_ch` 不可重複，也不可和 pulse 的 ADC 重複。`readout.mux: null` 只關閉 mux。板卡通道能力和同次取數的路徑限制在 [FTF 環境的讀出與取樣](../environment/README.md#readout-and-sampling)，不由 schema 推定。

若缺 ADC 的 `noise_psd_adc2_ns` 或 `background` 內的 `ripple_period_mhz`、`pivot_ghz`，查共用的 [`Receiver` 與 `ReceiverBackground` 必填欄位](../../../resources/simulation_schema.py)。取樣方差見[環境的接收雜訊換算](../environment/README.md#readout-and-sampling)。`numerics.seed` 和各 resonator 的 `thermal_occupation` 須明填；`null` 分別表示啟動時選一次 seed，以及依共同溫度計算熱佔據。

## 不改工作副本的診斷設定

用 [`FTFSettings.with_telemetry`](schema.py) 取得只變更 telemetry 的設定副本。這個方法不碰磁碟；目錄預設與記錄內容見[環境的 routing telemetry](../environment/README.md#routing-telemetry)。要跳過補等，測試呼叫端可用 [`ftf` 的 `time_scale` 覆寫](../environment/README.md#round-pacing)，不用改 YAML。
