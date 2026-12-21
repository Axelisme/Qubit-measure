**讀者：** framework-dev、lab-author、agent。選離線模型，組裝 SoC，查共用的讀出、背景編譯與診斷契約。

# 物理模擬環境

| 模型 | 模型設定 | Python 組裝與取數 | 操作指引 |
| --- | --- | --- | --- |
| FTF，耦合的 fluxonium 與 tunable coupler | [FTF YAML](ftf/config/README.md) | [FTF 環境](ftf/environment/README.md)、[耦合電路與耗散](ftf/physics/README.md) | [FTF preset](../../../zcu_lab/simulation_envs/FTF/README.md) |
| Single fluxonium，單電路與單腔 | [Single YAML](single_fluxonium/config/README.md) | [Single 環境](single_fluxonium/environment/README.md)、[共用 fluxonium 數值模型](../simulate/fluxonium/README.md) | [Single preset](../../../zcu_lab/simulation_envs/single_fluxonium/README.md)、[Integer preset](../../../zcu_lab/simulation_envs/integer_fluxonium/README.md)，後者用同一工廠 |
| Six fluxonium，共用線圈的六個獨立電路 | [Six YAML](six_fluxonium/config/README.md) | [Six 環境](six_fluxonium/environment/README.md) | [Six preset](../../../zcu_lab/simulation_envs/six_fluxonium/README.md) |

先用模型的 `config` loader 驗證物理 YAML，再用 `environment` 工廠組裝。直接把 YAML 路徑傳給工廠也可以。板卡設定另交 `zcu_tools.program.load_soccfg` 讀取，傳為 `soccfg=`。只有解碼後的 board mapping 時，用 `zcu_tools.program.build_soccfg`。板卡能力與物理接線的分界見 [ADR-0097 的 Python 與 YAML 分工](../../../docs/adr/0097-simulation-environment.md#python-是環境入口preset-的-yaml-是參數)。要安裝到 GUI，從 [Lab 環境入口](../../../zcu_lab/simulation_envs/README.md)選 startup。

## Framework boundary

`zcu_tools.simulators` 把物理設定和裝置組成可取數的環境，並維護本頁的共用接線。哪些層能 import 具體環境，見 [ADR-0072 的模組方向](../../../docs/adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)。模型 schema 可單獨載入，不先匯入環境工廠。共用值型別與 YAML 解碼在 `zcu_tools.resources.simulation_schema` 和 `zcu_tools.resources.yaml`。演化、採樣和線路數值從 [simulate 工具索引](../simulate/README.md)找；呼叫數值引擎的邊界見 [ADR-0078](../../../docs/adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)。

## Environment ownership

[`SimulationEnvironment`](environment.py) 組合 `soc`、相符的 `soccfg`、唯一的 `devices` manager 和公開的 `description`。`create_device` 只能重接有明示位址的 startup `FakeDevice`，不重設值。不認得的型別或位址直接拒絕，不開啟硬體；匿名裝置不能重接。

跨 Notebook cells 可沿用同一環境。需要在同一程序重建大模型並立即釋放原資源時，先等取數結束，再呼叫 `env.close()`，之後不再用它取數。它不取消取數。若不顯式關閉，記憶體與 OpenCL 資源由持有它們的物件釋放；環境、SoC 或 binding 仍被引用時，不以丟掉 bundle 或結束 acquire 觸發回收。後端釋放失敗時的 driver 清理，以及程序外資源該在哪裡登記 finalizer，見 [ADR-0097 的獨立組裝與清理](../../../docs/adr/0097-simulation-environment.md#獨立模擬的組裝與清理)。

GUI 安裝以 `release=env.close` 交付 SoC。每個 driver 成功註冊後才從 `env.devices` 移出；到哪一步失敗，就按 [ADR-0064 的 startup 所有權](../../../docs/adr/0064-process-startup.md#啟動腳本交付的資源歸-gui)分辨哪些資源已交付，沒有通用 rollback。環境工廠不寫 GUI 來源 log；[`zcu_tools.simulators.startup.install_simulation_soc`](startup.py) 接呼叫端的安裝參數與 logger。查 [Lab 來源紀錄與核對方式](../../../zcu_lab/simulation_envs/README.md#查核目前的模擬來源)。

- [`load_environment(path)`](environment.py) 執行一份信任的 Python 檔，再呼叫一次無參數的 `build_environment()`。它要求回傳 `SimulationEnvironment`，不搜尋入口、不做 sandbox。
- [`white_noise`](environment.py) 只做獨立 Gaussian I/Q 噪音，不模擬脈衝響應。參數與 route 格式見 docstring；可從 [White-noise builder](../../../zcu_lab/simulation_envs/white_noise/README.md)開始驗證取數格式。

## Background compilation

工廠不自行啟動編譯。要在取數前填入快取，明示呼叫 `env.start_warmup()`。每個 Python 程序只有第一次呼叫啟動獨立 interpreter，呼叫立即返回。子程序把[宣告的編譯目標](../simulate/README.md#declare-background-compilation-targets)寫入父程序也會使用的快取。[FTF 的背景編譯](ftf/environment/README.md#startup-preparation)另列何時預編 OpenCL。

`env.wait_warmup()` 在未啟動時回 `None`；否則等到 `WarmupStatus` 為 `ready` 或 `failed`，失敗原因也寫 log。想把編譯等待排除在 caller timer 之外才手動等。一般取數已在 admission 後、分配 RNG 序號前等待。Stop 放棄本次等待，不消耗序號，也不停 worker。編譯失敗仍可 Run，未編譯的部分按需編譯。GUI 的啟動政策及這個順序見 [ADR-0097〈背景編譯〉](../../../docs/adr/0097-simulation-environment.md#背景編譯)。

關環境不等待或終止 worker。Linux、Windows 的子程序監聽父程序持有寫端的私用 pipe；父程序正常或強制退出後，作業系統關閉寫端，子程序讀到 EOF 後退出。GUI 與 Notebook 不必在退出前等它。測試涵蓋 Linux 正常與強制退出；本文沒有 Windows 實測。

## Preparation cache

**規則。** FTF、單比特（含 integer）與六比特的每個腔都使用 [`PreparationCache`](preparation_cache.py)。每筆保存無噪音準備和它的選路紀錄。重用前重新比價，無法確認原選路仍適用就重算該筆。選路紀錄和準備一起保存與淘汰，避免準備還在卻已無法驗證重用。每輪仍抽新樣本。

預設容量是 4 GiB。六比特的六腔合計使用這個預算，各腔獨立分配六分之一。超過容量時先淘汰最久沒用的一筆。容量為正時保留最近用過的一筆，即使該筆單獨超出預算。剛放入也算用過，命中會更新使用順序。設為 0 不保留準備；建構時給非整數或負值拋 `ValueError`。

各 source 的 `preparation_cache` 可讀取 `builds`（查無準備的次數）、`hits`（找到準備的次數，含重新比價未通過的命中）、`resident_bytes`（目前占用位元組），並可在呼叫之間調整 `max_bytes`。快取容量不限制程序總記憶體。

選路紀錄怎麼產生和重驗，見 [Evolution〈Evolve-local preparations and caller reuse〉](../simulate/evolution/README.md#evolve-local-preparations-and-caller-reuse)；呼叫端與 Engine 的所有權分界見 [ADR-0078〈損耗漂移下的結構與 preparation lifetime〉](../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。

**依據。** 使用者 2026-12-17 裁定三個環境共用同一套快取，預設容量都是 4 GiB，六比特以六腔合計。這項裁定長期有效。

## Shared readout planning

[`zcu_tools.simulators.readout_plan`](readout_plan.py) 從編譯後的 template 轉換驅動與讀出，不決定電路、receiver 綁定或演化。傳入原 request 的 `time_base`。`drive_track` 保留來源 tick、相位及精確參考，交給 [Evolution](../simulate/evolution/README.md#public-entry-points)。`classify_readout` 用絕對 start、end 和 receiver 窗配對。兩者都不重新對齊 2 ns。轉換與 phase 的輸入單位見各函式 docstring；共用時基見 [ADR-0084](../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)。

`classify_readout` 把同時開始的 tones 歸成一個 block。最後一個 block 是 terminal，之前有自己 trigger 的 block 是 projective read，未觸發者是 `cavity_drives`。Terminal tones 即使沒有 ADC 觀察仍保留。裝置時間的跨窗配對、最後相交 block 的 owner state、同 ADC 同 owner 的脈衝聯集及不移動取樣 grid 的規則，見 [ADR-0094〈ADC plan〉](../../../docs/adr/0094-simulation-readout.md#adc-plan)。

完全早於第一個 block 的 ADC 窗只收 receiver baseline。規劃先用早窗填齊其他點的固定 event grid 數量，同一 ADC 在同一點的 event 不混用 field 與 baseline grids。還有早窗時，選所有點都沒有 field grids 的事件，優先用 terminal。放不下就以 ADC、trigger 與原因報錯，不補投影。例：某事件在兩個點分別有 2 個和 1 個有場 grid，不能從早窗補到 2 個，因為同一點、同一事件不能混用兩類 grid。支援 `allow_receiver_only` 的呼叫端可收完全沒有活動讀出脈衝的 template；只有部分點缺 terminal 仍是錯誤。[FTF 讀出與取樣](ftf/environment/README.md#readout-and-sampling)說明這類 template 的演化終點、載波篩選和交付順序。

`logical_event_contents` 與 `map_readout_events` 把配好的窗轉成 ADC 所需的 event 與 grid，保留原 trigger 欄、解調頻率和相位，並給輸出重排。`read_event_contents` 可取單一讀出事件的脈衝與 grids；`readout_contents` 取 terminal tones 與 ADC grids，不作逐窗配對。各 ADC 保留同一邏輯事件軸，未觀察的 event 以空 grids 表示。每個 ADC 至少觀察一個事件，不必觀察 terminal。

一起準備同一物理來源的讀出時，各 template 的 projective count 與每 ADC/event 的 grid count 須相容。不要求不同來源的腔有相同 layout。準備如何重用另見 [Single 的壽命](single_fluxonium/environment/README.md#reuse-and-lifetime)與 [FTF 的壽命](ftf/environment/README.md#preparation-reuse)。物理線路準備後的 [ADC 殘場診斷](../simulate/adc/README.md#residual-field-between-reads)用原 acquire 點號，包含有發射但該 ADC 未取樣的前次讀出。事件取樣、投影、raw 與 compact 統計的分工見 [ADR-0094](../../../docs/adr/0094-simulation-readout.md#projective-chain)。FTF 的[腔驅動與投影續算](ftf/environment/README.md#cavity-drives)說明無 trigger 的腔脈衝、Stark 警告及續算的起始條件。

## Mechanism catalog

這張表列能使用的物理效果與已知限制，不是個別脈衝或工作點的驗收表。Integer fluxonium 使用 single 後端。[ADR-0086 的標籤與支援格](../../../docs/adr/0086-simulator-charter.md#機制標籤)決定哪些機制列入範圍；[ADR-0096 的場景與完整 Run 驗證](../../../docs/adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)說明怎樣比較精度和耗時。表內的估計只適用所標的版本與輸入，不代表目前 Run 成本。要判定一份編譯序列能否取數，先查該工廠的通道路由及讀出限制。

使用者 2026-12-05 選擇 FTF 的相干轉移、四環境的 Purcell 與有條件支援 MIST，並排除靜態 TLS、顯式腔 Fock 態及需要外部輸入的板卡響應。各列連固定版本的歷史 README 時，只用該版本所記的比較，不把它當目前的量測或獨立收據。

| 機制與狀態 | 可用效果、估計與限制 |
| --- | --- |
| 支援：Markov 浴、退相干、數值漂移、源線響應、投影與 ADC CTMC | 物理組裝見上方環境入口。中段觸發讀出投影至 rank-1 DC 能態，不依 IQ 群集，也不做資料相依的 active reset。White noise 沒有脈衝響應。 |
| 支援：FTF secular coherence transfer | 歷史無驅動比較 `e13f88081` 的四個預設模型中，拿掉 pair-complete transfer，FTF Q1/Q2 的 Ramsey T₂ 改變約 29%，其餘環境小於 10⁻⁵%。這不是現行路由或其他輸入的誤差界。見[無驅動量測](../../../docs/discussions/2026-12-06-secular-coherence-transfer.md#後記2026-12-07-重量與速度驗收)及下方驅動證據。 |
| 支援：各環境保留躍遷的 Purcell 損耗 | 預設 DC 點的 0→3 linewidth 相對本徵值增加 12.54%（FTF F2，`e357af4e6`）、21.83%（Six Q6，`0499d6a14`）、1046.72%（Integer，`5944106ba`）。[FTF 雙腔模型](ftf/physics/README.md)不含共線交叉阻尼，二階估計要求耦合遠小於 detuning。[Fluxonium 模型](../simulate/fluxonium/README.md)為強混合能態也指派不同的 dressed state；Fock 截斷只在預設 DC 檢查過。見[DC／STIRAP 輸入與 Run 計時條件](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#purcell-measurement-inputs)。 |
| 支援：FTF 的 MIST | MIST 是量測誘發態轉移（measurement-induced state transitions）。以 `3b51c35` 的 F2 `chain_power` 工作點為例（7.079687937 GHz、2100.801 ns、n̄ 約 450）。以 `f1e8d8f1b` 為基準的 Colab 原型讓腔場按線寬升降，估計每次讀出額外離開機率約 2 個百分點。突開突關的定幅場會把暫時混態的成分算成離開，不能用來估實際讀出。見 [FTF 讀出 MIST 的做法與界線](ftf/environment/README.md#讀出的-mist)。 |
| 支援：Single、integer、Six 的 MIST | Six 的單腔與 mux 按物理腔計算，同腔接收器共用投影。見[單腔投影與近似](single_fluxonium/environment/README.md#投影近似)。`469abf47a` 的[預設 Q3 校準掃描](../../../tools/data/simulator_measurement/mist-calibration-20261222.json)中，650 ns、增益 0.10 的三態單發錯判率由無 MIST 的 0.72% 升至 6.77%。[六腔 mux 11 點完整 Run](../../../tools/data/experiment_wall_time/baselines/mist-readout-20261222.json)在同機第二輪由 `6f5ed88d5` 的 1.348 秒增至 `7bacdaa81` 的 4.549 秒。使用者 2026-12-22 接受此例外，不代表其他場景通過。機制清單以[最後接入的落地版本](../../../docs/adr/0086-simulator-charter.md#機制清單的凍結)為準。 |
| 不帶入下一讀的腔場 | 在 n̄=1、間隔 5/κ 的 toy，加入殘場使第二讀 assignment 降約 10%（FTF、single、six）或 0.5%（integer）；FTF `55fd73d2`，其餘 `de076f5488`。不外推至別的脈衝。前一讀的殘場在續接段仍可引起 MIST，但下一讀從真空開始；[ADC 警告](../simulate/adc/README.md#residual-field-between-reads)不改 IQ。將殘場納入 IQ 不是主要需求，還會增加前後狀態配對類別，見[撤回的理由](../../../docs/simulator-attempts/2026-12-09-readout-residual-field-carry.md#為何採用或否決)和[歷史 toy 輸入與 A/B/C 計時](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。 |
| 支援：逐發讀出跳躍續接 | FTF、single、integer 和 six 的 raw 與 decimated 沿用前一讀抽到的態。Compact bins 不帶逐發的前後讀配對。見 [ADR-0094 的續接規則與近似](../../../docs/adr/0094-simulation-readout.md#projective-chain)及[下方的量測與磁通邊界](#讀出續接的量測與磁通邊界)。 |
| 不建模：靜態 TLS | `3b51c35` 的預設 FTF，對每 qubit 做 100,000 次 prior 抽樣，T1 相對改變中位數約 16%，第 5 至第 95 百分位約 2%–72%。單點可用既有 bath 損耗吸收，不能再現隨 flux 的 T1 凹陷；非指數 T1、向上率未估，其餘環境缺裝置 TLS 輸入。見[分位數與 T1 計時](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。 |
| 放棄：顯式腔 Fock 態 | `43b169f` 的 Six 100,000-shot 原型，每 qubit/branch 共用一份 Fock response，完整耗時中位比為 14.729×。這是原型成本，不是現行警告成本。保留色散模型與[逐腔光子數上限](#dispersive-readout-photon-limit)，超限不重算 IQ。見[原型成本](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。 |
| 不建模：理想 DAC response；實板 response 不支援 | `83b5f404` 的分別校正脈衝，ideal 與 box-ZOH 的 transfer error 相對差約 −6.83% 至 +0.36%（single 32 ns、six 50 ns、integer 100 ns）。FTF 的 400/480 ns cosine 只有形狀 proxy，不是 gate 演化。缺高功率讀出、mux 和實板類比響應輸入，不能以 box-ZOH 代表硬體。見[各脈衝與缺少的板卡輸入](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。 |
| 放棄：準靜態 1/f 與其他低頻噪音 | 使用者 2026-12-04 排除，未估影響。無驅動相位演化只保證 Markov dephasing T₂，不保證 Ramsey、echo、CPMG 的差異或 Gaussian Ramsey envelope。 |
| 不建模：其他未列機制與支援格 | 需要但缺少外部物理輸入的機制不納入。依 [ADR-0086 的機制標籤](../../../docs/adr/0086-simulator-charter.md#機制標籤)標明缺什麼，不把未估當零。 |

### 讀出續接的量測與磁通邊界

在 CPU High-RAM Colab 比較 `d920d23db`（改前）與 `cd4f70edf`（改後）。每列的四次量測都用同一台 VM、同一份輸入、每輪 1,000 發、10 輪。每次在新程序先跑一次完整 Run 暖機，再量同程序第二次完整 Run 的牆鐘。峰值 RSS 是**整個程序**的峰值，包含暖機與計時兩次 Run，不是讀出階段的峰值。表中的比值與 RSS 均以第三次改前量測 A 對改後量測 B；前兩次改前量測 A1、A2 是同版波動對照。

| 場景 | 點數與每點中途投影段數 | A1／A2／A → B 牆鐘（s） | B/A | A → B 峰值 RSS（KiB） |
| --- | --- | --- | ---: | --- |
| FTF `readout_chain_t1` | 31 點 × 15 段 | 13.530／13.358／13.622 → 4.886 | 0.359 | 1,115,596 → 1,080,876 |
| Single `readout_chain_t1` | 11 點 × 15 段 | 3.525／3.561／3.577 → 2.705 | 0.756 | 746,048 → 737,336 |
| Integer `readout_chain_t1` | 11 點 × 15 段 | 2.578／2.651／2.592 → 2.220 | 0.856 | 676,896 → 673,268 |
| Six `readout_chain_t1` | 11 點 × 15 段 | 9.052／8.959／8.870 → 8.255 | 0.931 | 741,056 → 734,212 |
| FTF `two_qubit/conditional_spectroscopy_heralded` | 2 點 × 1 段 | 262.746／261.825／265.904 → 262.618 | 0.988 | 685,120 → 685,196 |

FTF 使用[入庫場景](../../../tools/data/experiment_wall_time/case-inputs.json)的 `readout_chain_t1`，以及同名 heralded 頻譜縮為一個 DC 值、兩個頻率的輸入。Single、integer、six 用各自 preset 的脈衝讀出，掃 0 至 30 µs 的附加等待。Chain 的讀出間隔沒有控制，不把它的比值外推至有控制的流程。

在 `cd4f70edf` 的合成三讀模型中，相鄰讀出起點相隔 3.5 µs，每次用 2 µs、6 GHz 的脈衝，以 8 ns 間距取 125 點。用四個環境各自預設 DC 的方向率（Six 取 Q5），初始布居前四態為 0.4、0.3、0.2、0.1。每種情境抽 200 萬發，從 seed 230 派生亂數；有控制的情境在兩段間隔各自的 2.5 µs 處翻轉前兩態。基準是獨立抽樣、跨三讀不中斷的 CTMC 路徑。保留整段轉移但不續接逐發跳躍時，跨讀分類事件機率相對基準最大差為 FTF 1.63、single 2.05、integer 0.62、six 2.08 個百分點。續接後，跨讀 I/Q 與分類統計最大差為 2.517 個標準誤（FTF 有翻轉）。這是無接收雜訊的模型，不估硬體的分類差。

FTF heralded 頻譜的加權轉移表總變差最多 `2.289e-5`。編譯雙讀 template 最多 `4.721e-6`，出現在 FTF 間隔內有未觸發讀出音的場景。含快磁通時 FTF 與 single 都走 `adiabatic_map`，最大差分別為 `3.936e-6` 與 `2.550e-11`。

讀出開始時若磁通尚未回到 DC，就從讀出起點演化，不續接該間隔的逐發跳躍。FTF 的 [`flux_waveform`](ftf/physics/flux.py) 在濾波尾巴上界低於 `5e-4 Φ₀` 時補 DC 終點。Single 的 [`_point_flux`](single_fluxonium/environment/template.py) 不截尾。預設濾波下，single 在脈衝後數 µs 仍可能判為未回 DC，不續接的時間比 FTF 長。

### Coherence transfer 的驗證入口

各 family 如何取用共用浴，見 [Evolution kernel 的算法 owner](../simulate/evolution/kernels/README.md#算法-owner)。

- 固定 flux 或連續 flux：見[取樣及常振幅驅動的密度與 Run 比較](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#driven-coherence-transfer-measurements)及[連續 flux 的場景與 Run 比較](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#continuous-flux-coherence-transfer-measurements)。
- Floquet：[B2c 前後密度、關閉 transfer 與舊路徑步數的對照](../../../tools/data/family_pareto/README.md#單音-b2c-的機制診斷)、[單音完整 Run](../../../tools/data/family_pareto/README.md#單音完整-run)、[雙音 Floquet 重驗](../../../tools/data/family_pareto/README.md#雙音-floquet-重驗)及[雙音完整 Run 的覆蓋限制](../../../tools/data/family_pareto/README.md#雙音完整-run-覆蓋)分開判讀。

### Shaped-drive coherence transfer measurements

[成形驅動歷史比較](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#shaped-drive-coherence-transfer-measurements)保留 51 點 `singleshot/len_rabi` 完整 Run 的前後秒數及同版波動，也保留兩個 Gaussian 場景在同一獨立參考解下的誤差與耗時。完整 Run 未覆蓋 `period_table`；它的證據來自固定族的短 Gaussian 場景。

### Gate and common-frame coherence transfer measurements

[B4 固定族的相干轉移](../../../tools/data/family_pareto/README.md#b4-固定族的相干轉移)列 `single_tone_gate`、`common_frame` 和 `multitone_gate` 的 FTF 末態誤差與演化時間，不含完整 Run。

#### Gate and common-frame full Runs

[B4 完整 Run 與單體控制](../../../tools/data/family_pareto/README.md#b4-完整-run-與單體控制)列 FTF 縮小掃描、三個 11 點控制組、同版波動，以及尚未覆蓋 `common_frame` 的限制。

### Dispersive readout photon limit

[`readout_limits`](readout_limits.py) 以目前 DC 點的保留能態計算 `n_crit,k = min_(j≠k, ±) (E_j − E_k ± f_r)² / (4 |G_jk|²)`。頻率用 GHz，`f_r` 是裸腔頻率，`G_jk` 是耦合矩陣元；取正負兩項，略過零耦合。Single、integer 與 six 用完整 charge 矩陣元乘該腔耦合強度；FTF 用[各腔的加權電荷矩陣](ftf/environment/README.md#physical-applicability)。

使用者 2026-12-15 裁定改為每次依現行參數計算，不再存比例；程式尚未改，以下是目前行為。每腔每階的上限為 `n_max,k = c_k × n_crit,k`。`c_k` 不是 YAML 選項。Fock toy 以 Poisson 加權的腔體 pull（含 Stark shift）與色散值之差，首度超過 5% 腔線寬時的平均光子數除以 `n_crit,k` 定係數。比較 GHz 時，線寬用 `(κ_ext + κ_int)/(2π)`。若掃至 `min(1000, n_crit,k)` 還無 crossing，用 `1`，並保留先前已驗證的更高 crossing；掃到 1000 未到臨界值時，中間區間未驗證。`k ≥ 3` 用 `1`。原掃描版本與參數見[歷史 README 的光子上限校準](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit)。

| 環境／腔 | `c_0` | `c_1` | `c_2` |
| --- | --- | --- | --- |
| FTF R1 | 0.858976495 | 0.857894575 | 0.495247353237 |
| FTF R2 | 0.207035649 | 1（至臨界值） | 0.207138274 |
| Single R1 | 0.655309549 | 1（至 1000） | 1（至 1000） |
| Integer R1 | 0.186280712 | 0.946427932658 | 0.271850156612 |
| Six Q1 | 0.655309549 | 1（至 1000） | 1（至 1000） |
| Six Q2 | 1（至 1000） | 1（至 1000） | 1（至 1000） |
| Six Q3 | 0.276880901 | 1（至 1000） | 1（至 1000） |
| Six Q4 | 1（至 1000） | 1（至 1000） | 1（至 1000） |
| Six Q5 | 0.785032180316 | 0.438409710 | 1（至臨界值） |
| Six Q6 | 0.269987245 | 1（至 1000） | 1（至 1000） |

對各腔各 tone，從編譯且校準的入射振幅 `A` 估 `n_bar,k = (κ_ext/2) |A|² / ((κ/2)² + (2π(f_d − f_r,k))²)`。`κ = κ_ext + κ_int` 用 ns⁻¹，`f_d` 是 tone 頻率，`f_r,k` 是 dressed 腔頻率。成形脈衝用支撐區間內的峰值，不加總不同 tones 或腔。

只檢查讀出開始時佔據至少 1% 的能階。若 `n_bar,k > n_max,k`，acquire 結束時每個超限腔發出一個 `UserWarning`。報比值最大的能階、光子估計、上限、最嚴格的鄰近能階、達檢查門檻各階的峰值佔據率，以及 gain 倍率 `sqrt(n_max,k / n_bar,k)`。警告不改 IQ。

## Acquire telemetry

`numerics.telemetry` 控制 JSONL，不控制數值診斷。[`TelemetrySettings`](telemetry.py) 定義路徑與預設；`enabled=true`，`directory=null` 使用 project-root `.sim_telemetry`。要分開比較各環境就指定不同目錄，再逐目錄呼叫[路由分析工具](../../../tools/simulation-run.md#routing-telemetry-analysis)；一次傳多目錄會合併。主列沒有 simulator ID，不靠路徑或 family 猜。`commit`、`dirty` 由呼叫端在開始量測時提供，writer 不查 Git。

[`RoutingTelemetry`](telemetry.py) 在 acquire 邊界寫一列，包括進入後失敗的取數。`AcquireTelemetry` 是 caller 摘要，`RoutingRecord` 是存檔欄位；[Engine 的欄位合併方式](../simulate/evolution/README.md#routing-telemetry)只涵蓋路由資料。JSONL 只投影明示的 family 欄位，不含逐列 method 或 `dp54_rows`、`dop853_rows`。Family CPU 不含 ADC、採樣或選路記帳，不是 wall time。

`wall_s` 含 pacing，不含 writer I/O。四項階段秒數 `compile_wall_s`、`evolve_wall_s`、`readout_wall_s`、`materialize_wall_s` 保留到出錯前的實測秒數。沒進到的階段，失敗列用 `null`，正常返回用 `0.0`；實測零仍是零。`complete` 表示正常返回及 cleanup，Stop 的部分結果也可為 true。Guard 欄位缺失是未知；空 mapping 表示已取得的 evolve reports 中為零。

延後的 raw getter 成功物化後，`MaterializeRecord` 以 `event="materialize"` 和 `acquire_id` 另記 `materialize_wall_s`。它不算另一個 acquire，不回寫原列，也不扣原 `wall_s`；失敗或命中已物化結果不記。原列可能已被輪替。[Program 的計時邊界](../program/v2/simulation/README.md#raw-materialization-timing)說明物化和後處理的分界。

Writer 追加至 UTC 日檔 `routing-YYYYMMDD.jsonl`。50 MiB 上限涵蓋兩種列；只輪替自己管理的檔案，排序及錯誤處置見 [`RoutingTelemetry`](telemetry.py)。Writer 失敗最多警告一次，不改取數結果。

## Debug capture

設定 `numerics.debug_capture: true` 後重建環境。預設關閉；可單開 capture 而關 telemetry。一次 admitted acquire 共用一份 Engine buffer。編譯失敗仍可發布沒有 Engine inputs 的 manifest；readiness 或 `on_begin` 失敗未進入完成 callback，不發布。發布早於 telemetry、不算入取數 wall time。Telemetry 的 `capture_file` 是已發布的 basename，未錄製或發布失敗則為 `null`。

用 `zcu_tools.simulate.evolution.capture_directory()` 查 gzip JSON manifest 的目錄。共用路徑、`ZCU_TOOLS_CACHE_DIR` 與保留政策見 [Evolution〈Capture persistence〉](../simulate/evolution/README.md#capture-persistence)。`inputs` 有固定的 Engine 輸入與實際路由；用[錄製檔檢查工具](../../../tools/simulation-run.md#simulator-capture-inspection)和 `capture_file` 比對取數列。

FTF 與 single 的 [`AcquireCaptureMetadata`](capture.py) 記錄 `rounds` 內的原生 DC 值，並用 `model_identity` 查 `effective_settings`。有快照但未觀察到該 identity 時，仍有 round 記錄，不補造有效設定。完全沒有 round 快照時改看 `admission_settings`，而 `sampling` 為 `null`。有快照時 `sampling` 記實際使用的 root seed 與序號。Acquire 的 `complete` 和個別 evolve 的完成狀態分開。

FTF 可再查[投影續接列如何對到原點與能態](ftf/environment/README.md#debug-capture)。工件含模型真值與輸入，依 [ADR-0097 的真值存取規則](../../../docs/adr/0097-simulation-environment.md#每輪輸入)使用，不放入一般 Run metadata 或 Git。
