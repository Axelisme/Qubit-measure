# Simulation environments

**Last updated:** 2026-12-04，板子載入、環境清理與模擬來源交接

**讀者：** lab-author、agent。查找 GUI／Notebook 模擬環境、參數與 compile profile 的入口。

物理模型環境包括 [FTF](FTF/README.md)、
[single_fluxonium](single_fluxonium/README.md)、
[integer_fluxonium](integer_fluxonium/README.md) 與
[six_fluxonium](six_fluxonium/README.md)。各目錄提供 startup 與模型參數，
執行 startup 才會組裝環境與資源。[white_noise](white_noise/README.md)
另提供沒有物理模型參數的白噪音範例。
三個物理模型的 builder 位於 `zcu_tools.simulators.<model>.environment`，
YAML loader 位於對應的 `config` package。框架不 import 這些模型。

Startup 或範例呼叫端選定板子 YAML，用 `program.load_soccfg` 建立 compile config。
各環境目前使用的來源如下。

- single_fluxonium、integer_fluxonium、FTF 與 six_fluxonium 的 startup 共讀
  `profiles/qick_216_v2.yaml`，不在各環境目錄複製它。Generator／readout 型別與
  時脈公式依 `bitfiles/qick_216_v2.hwh` 與 QICK 0.2.436 driver 規則填寫。
  Channel 數量、位置與接線依模擬環境需要配置，不複製實機 inventory。
- white_noise 範例保留相鄰的 `white_noise/profile.yaml`，提供兩個一般 generator
  與一個 ADC，不切到 v2。呼叫時另填 `std_adc`、`seed` 與明確接線或 `routes="all"`。

板子設定獨立於物理模型 YAML。修改 profile 後須重建環境。
模型 YAML 必填 seed、thermal occupation、pruning floor 及既有 numerical controls。
Seed 與 occupation 可以明填 `null`，分別表示 startup 選一次與使用 Bose equilibrium。
每個 receiver 都必填 background period 與 pivot，零 depth／slope 仍關閉效果。
模型 YAML 明填接線，channel 必須存在於 caller 的 board profile。
下表的 ro 是 QICK readout channel，不是 RF converter 名稱。

| 環境 | 模型使用的 generator | 模型使用的 readout |
| --- | --- | --- |
| single_fluxonium | gen0 pulse readout、gen1 charge、gen2 fast flux，皆為 v6 | dyn ro0 |
| integer_fluxonium | gen0 pulse readout、gen1 pump、gen2 Stokes，皆為 v6 | dyn ro0 |
| FTF | gen0 pulse readout、gen1／4 fast flux、gen2／3 charge、gen7 mux | dyn ro0、PFB ro2／3，依 resonator 順序 |
| six_fluxonium | gen0 pulse readout、gen1..6 charge，七個皆為 v6；gen7 mux | dyn ro0、PFB ro2..7，依 Q1..Q6 順序 |

FTF 的 [canonical preset](FTF/default.yaml) 啟用 F1/gen1 與 F2/gen4 快磁通線，[demo entry 範本](FTF/entry-template.yaml) 的 Q1／Q2 對應到這兩路。接線係數是模型示意值，不是實機校準。
Six 的 v6 drive 不要求額外填 `mixer_freq`；既有 mux mixer 設定保持不變。

共用 v2 YAML 的 gen7 與 dyn ro0／1 共用 tProc wave-output port 7，分別以
`tmux_ch` 0／1／2 分派。Gen0..6 各用 wave port 0..6。
Dyn ro0／1 分別使用 ADC "20"／"22"，PFB ro2..9 共用 ADC "21"。
所有 readout 使用 `tport`，ro0..9 分別接 trigger port 10..19、bit 0。
PFB readout 的 `tproc_ctrl` 與 `tmux_ch` 明填 `null`，不接動態 control port。
Ro0..7 的 readback `tproc_ch` 為 0..7，ro8／9 明填 -1 表示沒有 readback。
各 readout 明填 `b_phase: 32`。

PFB 使用 `axis_pfb_readout_v4`，`decimation: 2` 已由使用者確認，對應
hwh 的 `C_ADC_Decimation_Mode21=2`。Builder 依這些設定推導時脈與 PFB channel 間距。
這份 YAML 不代表已完成板上驗證。tProc pins、`rf.clk_groups` 與 mux generator
的部分必填能力欄位仍保留 compile 佔位值，詳見 YAML 註解。

`profiles/ordinary.yaml` 與 `profiles/mux.yaml` 是獨立板子格式的範例。
前者提供兩個一般 generator 與一個 ADC。後者提供兩個 generator 與五個 ADC，
其中 generator 1 使用 mixmux8，ADC 4、1 依序連到同一 PFB 的 output 0、1。
兩份設定均使用 MHz，明填 QICK 0.2.436 metadata 與 tProc revision 27。
更換 QICK 或板子能力時，由環境作者更新對應 YAML，不由 builder 查環境補值。
Tests 在 `tests/program/profiles/` 自備資料，不讀這裡的設定。

選定 YAML 路徑後載入板子：

```python
from pathlib import Path

from zcu_tools.program import load_soccfg

profile_path = Path("zcu_lab/simulation_envs/profiles/mux.yaml")
soccfg = load_soccfg(profile_path)
```

這只產生 compile config，不建立 SoC、不提供 IQ，也不操作硬體。
欄位、時脈推導與失敗契約見 [program README](../../lib/zcu_tools/program/README.md#yaml-compile-profiles)。

## Envelope gain 刻度

Compiled frontend 的 product 模式將 I/Q table samples 除以 65536。
在這些環境的 v6 generator 上，滿刻度 envelope 的峰值是同 gain DDS 輸出的
`32766/65536 = 0.499969482421875`。
Const、flat-top 平坦段與 mux tone 的 compiled gain 不變。
Gauss、cosine、drag、arb 與 flat-top 兩端使用 product 刻度。
完整係數與韌體出處見 [frontend 契約](../../lib/zcu_tools/program/v2/simulation/README.md#output-amplitude-scale)。

模型 YAML 的 charge、flux 與 incident-field 係數仍以 DDS 輸出為基準，不加補償。
FTF 的 [demo library](FTF/entry-library.yaml) 提供 Q1／Q2 的 cosine π 與 π/2 pulse。表單從 library 取得 program gain，不調整模型 YAML 的物理係數。這些模組提供示範初值，不表示本次重新量測或校準。
舊版模擬中用 envelope 校過的 program gain，等效新值約為舊值的
`65536/32766 = 2.0001220777635353` 倍，另受 gain-word 取整影響。
重新檢查 library pulse 的 gain、waveform 與是否超過 gain 上限。
以 const 校過的 gain 不變；single/six guide 的 const 記錄不受此振幅修正影響。

Integer 環境 field guide 的 STIRAP 與 Raman 是舊 envelope 刻度的歷史量測，
不是目前設定的驗證結果。
STIRAP Pump/Stokes gain `0.015/0.05` 的連續刻度等效值約為
`0.030001831166453/0.100006103888177`。
Raman arb gain 0.9 的等效值約為 1.800109869987182，超過 gain 上限 1。
目前 0.1 us 的設定無法在新刻度重現該 Raman 記錄，不能沿用它的轉移率結論。
詳見 [integer 歷史記錄說明](integer_fluxonium/field-guide.md#envelope-amplitude-revision)。

## 查核目前的模擬來源

啟動方交付目前 GUI 的 session log 絕對路徑。啟動時會印出
`Logging DEBUG output to:`。若同時啟動多個 GUI，CLI 可用既有 `--log-file`
為各程序指定不同檔案。核對目前 GUI 的 PID 和啟動時間，確認交付的檔案只屬於這次啟動。
無法確認時向啟動方查證。不要使用 MCP server 的 log 或依 port 猜路徑。

1. 讀交付的 log，依檔案行序找 `zcu_tools.gui.session.services.connection` 最後一筆
   `SoC installed`、`SoC replaced` 或 `SoC uninstalled`。最後一筆若是卸載，沒有目前的 SoC 可核對。
2. 若最後一筆是安裝或替換，找它之後的 `zcu_lab.simulation_envs` 記錄
   `Simulation SoC source:`。它須是同一程序的成功安裝紀錄，且 `pid` 要符合啟動方確認的 GUI PID。
   `source` 是環境名稱，`model_yaml` 和 `profile_yaml` 分別是當次讀取的模型與板子 YAML 絕對路徑。
   任一欄是 JSON `null` 表示該設定沒有來源檔。
3. 後來若有安裝、替換或卸載，先前的來源紀錄不再適用。若缺紀錄、缺 log、程序對不上，
   或不能把來源唯一對上最後一次成功安裝，回報「來源未知」。未知不表示實機。

紀錄只證明讀 log 時最近一次成功安裝的來源，不證明檔案內容未變或裝置已就緒。
知道 YAML 路徑不授權讀取模型真值，也不授權操作儀器。

## FTF startup 與 YAML 設定

GUI 使用 [FTF startup 與 entry 流程](FTF/README.md#建立-entry-與啟動)，Notebook 使用
[single_qubit](../../notebook_md/single_qubit.md)，兩者都直接呼叫公開 `ftf(...)`。
先將 [default.yaml](FTF/default.yaml) 複製為自己的 `ftf.yaml`，再明確指定模型 YAML 與共用的 `profiles/qick_216_v2.yaml`。
工作副本、欄位單位與接線對照由 [FTF README](FTF/README.md#工作副本與調參) 及
[field guide](FTF/field-guide.md) 擁有，schema 與診斷見 [FTF config](../../lib/zcu_tools/simulators/ftf/config/README.md)。
修改 startup 或 YAML 後須重建環境，GUI 操作步驟仍以 FTF leaf 為準。

### 關閉補等與 telemetry

Profiling 時可明確覆寫 `time_scale=0`，不改 numeric settings、RNG、density、readout 或 routes。
以下片段從 repo root 讀取已準備的工作副本與共用 v2 板子 YAML：

```python
from pathlib import Path

from zcu_tools.program import load_soccfg
from zcu_tools.simulators.ftf.environment import ftf

configuration = Path("zcu_lab/simulation_envs/FTF/ftf.yaml")
board_yaml = configuration.parent.parent / "profiles" / "qick_216_v2.yaml"
soccfg = load_soccfg(board_yaml)
env = ftf(configuration, soccfg=soccfg, time_scale=0)
```

取數完成後呼叫 `env.close()` 釋放引擎，另用 `finally` 關閉自己持有的裝置。
若要排除 startup preparation 的計時，先呼叫 `env.wait_ready()` 再啟動 timer。
也可在工作副本設定 `numerics.time_scale: 0`。預設 `time_scale=None` 時 builder 使用 YAML 值。

要一併停用 telemetry，先以 `from zcu_tools.simulators.ftf.config import load_ftf` 匯入 loader，
讀取 `settings = load_ftf(configuration)`，再將上面的建立呼叫改成
`ftf(settings.with_telemetry(enabled=False), soccfg=soccfg, time_scale=0)`。
它回傳設定副本，不改原設定、不建立 telemetry 目錄，並關閉 routing timers 與 telemetry I/O。
YAML 的等效設定是 `numerics: {telemetry: {enabled: false}}`。
`settings.with_telemetry(enabled=True, directory=Path(...))` 選另一個目錄，省略 directory 保留目前設定。
Routing 與 density／readout 數值不變。欄位契約見 [FTF config](../../lib/zcu_tools/simulators/ftf/config/README.md)，
輸出、輪替與失敗政策見 [routing telemetry](../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)。

### Workers 與 startup preparation

single_fluxonium、integer_fluxonium、six_fluxonium 與 FTF 的 GUI startup 呼叫共用的
`zcu_tools.gui.app.measure.startup_context.simulation_workers(os.cpu_count())`。
策略選擇 `max(1, (cpu_count or 1) - 1)`，保留一核，至少使用 1 個 worker。
核心數未知時使用 1 個 worker，八核主機使用 7 個 GUI workers。
FTF GUI startup 傳 `warmup=True`，在背景準備常用 CPU 路徑，並預編譯可用的 OpenCL 程式。
工廠與 Engine 的預設仍為 `workers=1`，測試、benchmark、研究與直接呼叫不套用 GUI 策略。
Engine 只在多條 timeline 間平行，單條 timeline 或單 worker 串行；演化期間 native BLAS 使用 1 個執行緒。

FTF Notebook 保留兩核，傳 `warmup=True` 同時啟用 CPU 與可用的 GPU 預編譯。等待 ready 後再計時的操作，見
[FTF 演化與除錯](FTF/README.md#演化與除錯)。
Framework 的 `EnvironmentWarmup` 介面與 coverage 邊界見
[FTF startup preparation](../../lib/zcu_tools/simulators/ftf/environment/README.md#startup-preparation)。
