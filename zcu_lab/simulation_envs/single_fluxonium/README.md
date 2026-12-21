**讀者：** operator、lab-author。啟動單顆 fluxonium 的離線環境，再準備單點 twotone 輸入。

# Single-fluxonium 模擬環境

模型有一顆 fluxonium、一條 DC 線、一條微波線、一條快磁通線及一顆讀出腔，沒有 coupler 或 mux。參數、單位和接線見 [default.yaml](default.yaml) 及[欄位指南](field-guide.md)；編譯用通道型別與時脈查[共用板子 profile](../profiles/qick_216_v2.yaml)。支援格與機制見 [ADR-0086](../../../docs/adr/0086-simulator-charter.md#支援格與模擬器邊界)，腳本及模型設定的分工見 [ADR-0097](../../../docs/adr/0097-simulation-environment.md)。

<a id="trusted-startup"></a>

## 啟動與 entry

1. 初次在 repo root 建立工作副本。只改副本；更改後重啟。Startup 不讀 preset 代替缺失的工作副本，也不隨樣板更新副本。

   ```bash
   cp zcu_lab/simulation_envs/single_fluxonium/default.yaml zcu_lab/simulation_envs/single_fluxonium/single_fluxonium.yaml
   ```

2. 用可信的 [startup.py](startup.py) 啟動 Measure。可用 `--project-root` 將離線資料放到另一個已存在的目錄，選項見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)。

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --project-root /absolute/path/to/existing-project \
     --script zcu_lab/simulation_envs/single_fluxonium/startup.py
   ```

   MCP 啟動新 GUI 時可指定同一腳本，見 [Startup scripts](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts)。

3. 確認選到 `single-fluxonium-demo/initial`，再[查核模擬來源](../README.md#查核目前的模擬來源)。首次從 [entry template](entry-template.yaml) 建 Q1、R1 和 `flux_bias`，不含已校準的 pulse library。Startup 重開時保留修改和 aliases；缺檔、無效設定或 entry 不完整會報錯。舊版元件文件須[明確升級](../../../docs/parameter-upgrades.md)。

資源交接見 [ADR-0064](../../../docs/adr/0064-process-startup.md)。若要把 preset 的接收背景用於自己的工作副本，核對 [ADC 背景契約](../../../lib/zcu_tools/simulate/adc/README.md) 的欄位和重現條件，再把要用的設定複製到 receiver。

## 單點 twotone 輸入

開 `twotone/freq` 時 Q1 頻率和線寬尚未校準。在 GUI 手填 sweep，或把相同輸入交給 [離線 experiment probe](../../../lib/zcu_tools/experiment/README.md#offline-experiment-probe) 跑 core。下列是 [`FreqCfg`](../../v2/twotone/freq/core.py) 的完整輸入，不是 GUI Form 的欄位路徑。頻率用 MHz，長度與延遲用 µs；這個例子把 [preset](default.yaml) 的 `readout.adc.time_of_flight_ns`（400 ns）換成 `trig_offset: 0.4` µs，不再加其他等待。參數只供走查，不是實測初值。

```json
{
  "reps": 100,
  "rounds": 1,
  "relax_delay": 1.0,
  "reset": null,
  "init_pulse": null,
  "qub_pulse": {
    "type": "pulse", "ch": 1, "nqz": 1,
    "freq": 580.0, "gain": 0.01,
    "waveform": {"style": "const", "length": 0.5}
  },
  "readout": {
    "type": "readout/pulse", "gen_ch": 0, "ro_ch": 0, "nqz": 1,
    "freq": 7000.0, "gain": 0.1,
    "waveform": {"style": "const", "length": 1.0},
    "ro_length": 1.0, "trig_offset": 0.4
  },
  "freq": {"start": 580.0, "stop": 580.0, "expts": 1, "step": 0.0}
}
```

單點取數只產生一個平均 IQ，不代替[實驗定義的 GUI／MCP 驗收](../../../tests/gui-validation.md#實驗定義)。要找躍遷或擬合線形，請依 [Twotone spectroscopy guide](../../v2/twotone/freq/guide.md) 選一段掃描。投影觸發及未配對腔驅動的限制見 [Single-fluxonium〈Complete timelines〉](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#complete-timelines)。遇 [ADC 殘場警告](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads) 時增加 `post_delay`。

## 除錯

設定 `numerics.debug_capture: true` 後重建環境、再取數。依 [Single-fluxonium〈Debug capture〉](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#debug-capture) 用當次 manifest 查有效設定及 per-round routing。模型真值不進一般 GUI／RPC 量測流程，見 [ADR-0097〈每輪輸入〉](../../../docs/adr/0097-simulation-environment.md#每輪輸入)。
