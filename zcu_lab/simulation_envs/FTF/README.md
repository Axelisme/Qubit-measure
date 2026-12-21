**讀者：** operator、lab-author、agent。選擇 FTF 設定，建立離線 demo entry，並核對接線或取數診斷。

# 模擬環境

用這個目錄的樣板與 GUI startup 建立可從 New Tab 操作的 fluxonium／transmon／fluxonium（FTF）demo。模擬用途與支援邊界見 [ADR-0086](../../../docs/adr/0086-simulator-charter.md)，讀出投影與訊號見 [ADR-0094](../../../docs/adr/0094-simulation-readout.md)。

| 檔案 | 用途 |
| --- | --- |
| [default.yaml](default.yaml) | 標準 preset，包含 pulse 和 mux 路徑；電路來源與示意值的界線見 [FTF 欄位指南](field-guide.md)。 |
| [entry-template.yaml](entry-template.yaml) | Demo 元件、校準初值與接線。 |
| [entry-library.yaml](entry-library.yaml) | Demo 讀出、qubit pulse 與 CZ library，供新 entry 使用。 |
| [共用板子 profile](../profiles/qick_216_v2.yaml) | Startup 使用的 compile profile；何時選板子設定見[模擬環境入口](../README.md#選擇板子設定)。 |

## 建立 entry 與啟動

1. 在 repo root 複製標準 preset。已有工作副本就不重做此步。

   ```bash
   cp zcu_lab/simulation_envs/FTF/default.yaml zcu_lab/simulation_envs/FTF/ftf.yaml
   ```

2. 依 [Measure 啟動規則](../../../docs/adr/0064-process-startup.md#measure-啟動腳本)選用 [FTF startup.py](startup.py)。用獨立專案目錄隔離模擬資料；路徑規則見 [Measure launcher](../../../scripts/README.md#量測-gui-啟動腳本)。Startup 按腳本位置找相鄰三個檔案 `ftf.yaml`、`entry-template.yaml` 與 `entry-library.yaml`，缺檔不退回樣板。

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --project-root /absolute/path/to/existing-project \
     --script zcu_lab/simulation_envs/FTF/startup.py
   ```

   Windows 的參數見 [GUI 啟動腳本](../../../scripts/README.md#量測-gui-啟動腳本)；MCP 請依 [Startup scripts](../../../lib/zcu_tools/mcp/measure/operations.md#startup-scripts) 在 launch 時指定同一腳本。指令選擇和資源交接依 [ADR-0064](../../../docs/adr/0064-process-startup.md)。

3. 確認目前選了 `ftf-demo/initial`，再從 New Tab 開實驗。Startup 安裝離線 SoC 與 DC 裝置；可依[來源查核步驟](../README.md#查核目前的模擬來源)比對 session log。首次啟動以範本建立 global 元件與 library，再保存 initial 的 aliases。既有 entry 只重開、不覆寫；缺 `initial` 或 Result 文件不完整時會報錯，不自動修補。Entry 在 `result/`；`Database/` 供後續 Save，缺該目錄不妨礙開 entry。儲存位置見 [Entry〈Result entry 的身分〉](../../../lib/zcu_tools/resources/entry/README.md#result-entry-的身分)。舊元件文件須[明確升級](../../../docs/parameter-upgrades.md)。

選 `qubit` 切換 scalar 目標，`resonator` 隨之解析；`mux` 綁定 MG12，順序仍是 Q1/R1、Q2/R2。Pulse 與 mux 的實際通道到 [FTF 欄位指南〈Generator／ADC 與 entry 接線對照〉](field-guide.md#generatoradc-與-entry-接線對照) 查，不從另一種路徑複製。Demo 頻率與線寬是模型推導的表單初值，不是量測校準；掃描範圍按[校準初值政策](../../v2/measure-authoring.md#校準初值政策)審閱。切換 qubit 後重新 Open／Defaults，讓 scalar flux 表單從新目標的 `$qubit.flux_dev` 取初值，不另綁裝置 alias。要重綁舊 point 的 CZ module，見 [Two-qubit guide](../../v2/two_qubit/guide.md#rebind-an-old-point)。

GUI startup 和 [single_qubit Notebook 範例](../../../notebook_md/demo/single_qubit.md) 都用 `zcu_tools.simulators.ftf.environment.ftf` 建立環境。要單獨呼叫工廠做效能診斷，見[關閉補等與 telemetry](#關閉補等與-telemetry)。

## 工作副本與調參

`ftf.yaml` 不納入 Git；更新樣板不會改工作副本、已保存的模組或元件。改樣本設定後重啟 GUI，Notebook 則重建環境。複製 startup 到別處時，連同相鄰三個設定檔一起複製，並把 `PROFILE_PATH` 改成實際的板子 YAML。變更 entry、point 或 tab 名稱也在自己的腳本處理。Notebook 如何明填路徑見 [single_qubit 範例](../../../notebook_md/demo/single_qubit.md)。

- 先用 [欄位指南的調參順序](field-guide.md#採用-v2-與調參順序) 核對 YAML、接線與 v2 格式。既有 entry 的 resonator 和 mux group 若還用 `ext.time_of_fly`，須手動搬到頂層 `time_of_fly`，再核對已保存的模組和表單。
- Receiver 雜訊用純量 PSD；舊矩陣不能載入。要沿用舊工作副本時，兩個對角相同可保留其值，否則須選一個共用值。變更後以 `singleshot/ge` 重查 SNR。模型原因見 [等向接收雜訊的選擇](../../../docs/discussions/2026-11-22-isotropic-receiver-noise.md)，欄位見 [ADC 設定](field-guide.md#adc)。
- 沿用舊副本而要換新背景時，把新版 `background` 套到所用的 pulse／mux receivers；不要只添 `extra_ripples`、`roughness` 或 `band_edges` 而保留舊的 ripple、slope。各值見 preset，背景 seed 與量測 seed 的分工見 [ADC 背景契約](../../../lib/zcu_tools/simulate/adc/README.md)。要改投影剪枝則核對 [FTF config 的 `projection_weight_floor`](../../../lib/zcu_tools/simulators/ftf/config/README.md)。小訊號 drive 和序列內快磁通是不同設定，見 [Drive lines](field-guide.md#drive-linescharge-與小訊號-flux-校準) 與 [Flux lines](field-guide.md#flux-lines序列內磁通校準與濾波)。動了接線也要核對 entry。
- 要跨 acquisition 漂移，在工作副本啟用 [drift 區塊](field-guide.md#drift跨-acquisition-損耗漂移) 並重啟；只選正的損耗，省略或 null 不啟用。時間、truth log 與失敗政策見 [FTF acquisition 契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)。真值存取依 [ADR-0097〈每輪輸入〉](../../../docs/adr/0097-simulation-environment.md#每輪輸入)。

### 設計初猜與 predictor

用 [design 欄位](field-guide.md#design設計初猜) 填標稱值，不從 `chip` 或現有元件補值。Startup 驗證 qubit 名稱及 DC 裝置單位，只建立缺少的 `predictors/<qubit>.json`。省略 design 或留空不建立檔案，也不刪既有 predictor。MCP 從 [Measure MCP〈日常與細部操作〉](../../../lib/zcu_tools/mcp/measure/operations.md#日常與細部操作) 查可用檔案，再以裝置原生單位求初猜；頻率仍須量測確認。

### 整數 fluxonium 的三態參考驗收

按 [Qutrit population guide](../../v2/singleshot/qutrit_population/guide.md) 取得三態參考。這個案例用 [integer-fluxonium 環境](../integer_fluxonium/README.md) 的兩條 charge drive，不是 FTF 標準 preset。讀出設定、準備標記誤差及矩陣驗收值見 [integer field guide〈Readout settings and five checks〉](../integer_fluxonium/field-guide.md#readout-settings-and-five-checks)；以獨立 seed 驗證。歷史 separation 的距離不同，不當作 shared-σ 門檻，也不把參考門檻外推到強 STIRAP／Raman drive。每個 shot 重新準備初態的設計見 [ADR-0097〈每輪輸入〉](../../../docs/adr/0097-simulation-environment.md#每輪輸入)，不驗證硬體 reset。

## 演化與除錯

### 關閉補等與 telemetry

Profiling 可用 `ftf(..., time_scale=0)` 關掉 round 補等，不改工作 YAML。開了漂移時，關閉補等不會凍結模擬時鐘；見 [FTF 漂移契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)。下列範例從 repo root 只建立環境，不取數；正式調參請改用自己的工作副本。按 [FTF telemetry 契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)，也可停用事件計時與寫檔。

```python
from pathlib import Path

from zcu_tools.program import load_soccfg
from zcu_tools.simulators.ftf.config import load_ftf
from zcu_tools.simulators.ftf.environment import ftf

root = Path("zcu_lab/simulation_envs")
settings = load_ftf(root / "FTF/default.yaml").with_telemetry(enabled=False)
soccfg = load_soccfg(root / "profiles/qick_216_v2.yaml")
env = ftf(settings, soccfg=soccfg, time_scale=0)
env.close()
```

參數覆寫與 YAML 等效設定見 [FTF config](../../../lib/zcu_tools/simulators/ftf/config/README.md)，釋放資源與 GUI 接手差異見 [Simulators〈Environment ownership〉](../../../lib/zcu_tools/simulators/README.md#environment-ownership)。

### 查演化與讀出限制

遇 [ADC 殘場警告](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads) 時增加 `post_delay`；模擬會由真空開始下一次讀出，不將殘場納入 IQ。遇[光子數上限警告](../../../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit) 時按警告降低讀出 gain；例如[原單音 R2 案例的讀出條件與量測紀錄](https://github.com/Axelisme/Qubit-measure/blob/941f3113112be6d8c12719ca2917a4802dd1a575/zcu_lab/simulation_envs/FTF/README.md)的同頻率與電路設定下，gain 降至 0.040 以下。這不是其他條件的上限。

要查演化維度，見 [FTF〈Dimension selection〉](../../../lib/zcu_tools/simulators/ftf/environment/README.md#dimension-selection)；要分開背景編譯等待和取數時間，見 [Workers 與 startup preparation](../README.md#workers-與-startup-preparation)。除錯時可在工作副本設定 `numerics.debug_capture: true` 並重建、再取數。用 [`capture_directory()`](../../../lib/zcu_tools/simulate/evolution/README.md#capture-persistence) 找 manifest，依 [FTF〈Debug capture〉](../../../lib/zcu_tools/simulators/ftf/environment/README.md#debug-capture) 用 manifest 的 round 身分核對生效設定與 telemetry。Debug 檔不交給一般量測流程。
