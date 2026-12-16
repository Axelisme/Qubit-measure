**讀者：** lab-author、agent。選擇離線模擬環境、載入板子設定，或核對目前 GUI 的模擬來源。

# 模擬環境

| 環境 | 何時使用 |
| --- | --- |
| [FTF](FTF/README.md) | 兩顆 fluxonium 與可調 coupler；提供快磁通、單音與 mux 讀出範例。 |
| [Single fluxonium](single_fluxonium/README.md) | 單顆 fluxonium 的微波與快磁通量測。 |
| [Integer fluxonium](integer_fluxonium/README.md) | 零磁通的單顆 fluxonium；用兩條 charge drive 量高能態躍遷。 |
| [Six fluxonium](six_fluxonium/README.md) | 六顆無耦合 fluxonium；用局部與共用 DC 線及 mux 讀出。 |
| [White noise](white_noise/README.md) | 不需要電路或物理響應，只需要離線 IQ 輸入。 |

GUI 用各環境的可信 startup 安裝資源；[Notebook](../../notebook_md/demo/single_qubit.md) 或 [離線 experiment probe](../../lib/zcu_tools/experiment/README.md#offline-experiment-probe) 可直接建環境。只要建立 entry，請選 [FTF kickstart](../kickstart/FTF/README.md) 或 [six-fluxonium kickstart](../kickstart/six_fluxonium/README.md)，不要執行模擬 startup。檔案與工作副本的分工見 [ADR-0097〈Python 是環境入口，preset 的 YAML 是參數〉](../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)，腳本選擇與失敗處置見 [ADR-0064〈Measure 啟動腳本〉](../../docs/adr/0064-process-startup.md#measure-啟動腳本)。數值機制的支援與准入見 [ADR-0086](../../docs/adr/0086-simulator-charter.md)。

## 選擇板子設定

物理模型的 startup 讀共用的 [QICK 216 v2 profile](profiles/qick_216_v2.yaml)。它供編譯使用，不是板上驗證過的接線清單；能力佔位值見 YAML 註解。另有 [ordinary](profiles/ordinary.yaml) 與 [mux](profiles/mux.yaml) 最小範例，白噪音使用[自己的 profile](white_noise/profile.yaml)。比對模型接線時，以 profile 的 `readouts` 列表位置為 QICK readout index，不用該列的 `adc` converter 標記。

獨立呼叫端用 `zcu_tools.program.load_soccfg` 載入 profile，再經 `soccfg=` 交給工廠。只編譯時的能力、時脈推導與錯誤見 [Program〈YAML compile profiles〉](../../lib/zcu_tools/program/README.md#yaml-compile-profiles)，數值與通道路由填在各環境的模型 YAML。更改任一設定後，重建環境。

曾在舊 envelope 刻度校過的 pulse，重用前請依 [Simulation〈Output amplitude scale〉](../../lib/zcu_tools/program/v2/simulation/README.md#output-amplitude-scale) 核對 product 模式與 gain 上限；不要改模型的 DDS 校準補償。Integer 的 [envelope 變更紀錄](integer_fluxonium/field-guide.md#envelope-amplitude-revision) 說明哪些 STIRAP／Raman 數字不可直接沿用。

## 查核目前的模擬來源

向啟動方取得這次 GUI 的 session log 絕對路徑。啟動時會印出 `Logging DEBUG output to:`；多程序可用 `--log-file` 分開。以目前 GUI 的 PID 和啟動時間核對，不用 MCP server 的 log 或從 port 猜路徑。

1. 依檔案行序找 `zcu_tools.gui.session.services.connection` 最後一筆 `SoC installed`、`SoC replaced` 或 `SoC uninstalled`。卸載後沒有目前的 SoC 可核對。
2. 若是安裝或替換，找它後面由 `zcu_lab.simulation_envs` 寫出的 `Simulation SoC source:`。核對 `pid`，並把記錄唯一對上這次安裝。`source` 是環境名；`model_yaml`、`profile_yaml` 是當次讀取的絕對路徑，JSON `null` 表示沒有來源檔。
3. 後續安裝、替換或卸載會使舊紀錄失效。缺 log、缺紀錄或無法對上同一次安裝時，回報「來源未知」。

Log 不證明檔案尚未變更或裝置已就緒。來源未知不等於實機，見 [ADR-0067〈SoC 連線與模擬來源〉](../../docs/adr/0067-gui-application.md#soc-連線與模擬來源)。取得路徑不授權讀真值或操作儀器，見 [ADR-0097〈每輪輸入〉](../../docs/adr/0097-simulation-environment.md#每輪輸入)。

## FTF startup 與 YAML 設定

用 [FTF startup](FTF/README.md#建立-entry-與啟動) 開 GUI，或用 [single_qubit Notebook 範例](../../notebook_md/demo/single_qubit.md) 獨立組裝。兩者都使用公開的 `zcu_tools.simulators.ftf.environment.ftf`。如何取工作副本、核對欄位與 entry 接線，見 [FTF〈工作副本與調參〉](FTF/README.md#工作副本與調參)。

### 關閉補等與 telemetry

Profiling 可用 `ftf(..., time_scale=0)` 關掉 round 補等，不改工作 YAML。開了漂移時，關閉補等不會凍結模擬時鐘；見 [FTF 漂移契約](../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)。下列範例從 repo root 只建立環境，不取數；正式調參請改用自己的工作副本。按 [FTF telemetry 契約](../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)，也可停用事件計時與寫檔。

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

參數覆寫與 YAML 等效設定見 [FTF config](../../lib/zcu_tools/simulators/ftf/config/README.md)，釋放資源與 GUI 接手差異見 [Simulators〈Environment ownership〉](../../lib/zcu_tools/simulators/README.md#environment-ownership)。

### Workers 與 startup preparation

本目錄的 GUI startup 呼叫 `zcu_tools.gui.app.measure.startup_context.simulation_workers`：有餘裕時留一核給主機，至少用一個 worker。FTF Notebook 留兩核；直接呼叫工廠不套 GUI 策略。分工與理由見 [ADR-0097〈GUI simulation workers〉](../../docs/adr/0097-simulation-environment.md#gui-simulation-workers)。

GUI startup 與 FTF Notebook 主動呼叫 `env.start_warmup()`，工廠不自行開始。計時若要排除編譯等待，見 [Simulators〈Background compilation〉](../../lib/zcu_tools/simulators/README.md#background-compilation) 的等待、失敗與取消契約，以及 [FTF〈Startup preparation〉](../../lib/zcu_tools/simulators/ftf/environment/README.md#startup-preparation) 的 OpenCL 條件。
