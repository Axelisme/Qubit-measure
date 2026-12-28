**讀者：** framework-dev。選擇 QICK 取數入口、讀取結果，或從板卡設定建立編譯用 `QickConfig`。

# `zcu_tools.program`

| 要做的事 | 入口 |
| --- | --- |
| 記錄或手寫 V2 Program | [Builder 和具名 timeline](v2/README.md#原生寫法與具名-timeline) |
| 積分、逐發遮罩或歸約 | [Native acquisition](#native-acquisition)、[Registered shot masks](#registered-shot-masks)、[Reduced acquisition](#reduced-acquisition) |
| 把同一支 Program 接到模擬 SoC | [Simulation acquisition](v2/simulation/README.md) |
| 在工作站編譯，不連板卡 | [YAML compile profiles](#yaml-compile-profiles) |

`program.acquisition` 擴充 QICK `AcquireMixin`。V2 的 Program 結構由 `program.v2.base.MyProgramV2` 負責。要核對實機與模擬的取數入口和依賴方向，見 [ADR-0072〈真實 acquire 與模擬邊界〉](../../../docs/adr/0072-module-boundaries.md#真實-acquire-與模擬邊界)。

## YAML compile profiles

用 [`load_soccfg(path)`](profile.py) 讀 UTF-8 YAML，已有 mapping 則用 `build_soccfg(profile)`。兩者都回傳獨立的 `QickConfig`，不建立 SoC、不載入物理模型，也不連板。對照 [普通板卡 `ordinary.yaml`](../../../zcu_lab/simulation_envs/profiles/ordinary.yaml) 或 [mixmux8／PFBv4 `mux.yaml`](../../../zcu_lab/simulation_envs/profiles/mux.yaml) 的輸入。測試另有[獨立 fixture](../../../tests/program.md#qick-編譯-fixture)。

根欄位為 `board`、`sw_version`、`fw_timestamp`、`refclk_freq`、`extra_description`、`tprocs`、`generators`、`readouts`、`rf` 和 `mux`。照 QICK channel 順序寫 `generators` 和 `readouts`，不要從索引推導實體接線。`tprocs` 保留板卡的 revision、記憶體、pins 和 clocks，不用本機安裝版本補值。時鐘用 MHz。`rf` 給 `dac_power`、`clk_groups`，builder 由各 channel 設定產生 RF converter entries。

[`build_soccfg`](profile.py) 的 docstring 列各接線欄位（包括必填的 null 與 readback sentinel）、時脈比、PFB DDS 時鐘來源、實體 converter 和 wave port 的共用條件。Readout 的 `has_weights` 為 true 時，用 `wgt_maxlen` 填權重記憶體的取樣數；其他 readout 省略它。`mux` 不使用時填 `[]`。每個 block 選一個 `gen_ch` 和有序的 `ro_chs`，`pfb_port` 依這個次序配置。Mux 不改 RF converter 設定。不要另外填推導後的 `f_dds` 等欄位。缺值、未知欄位和接線衝突會以 dotted path 報 `ValueError`。Wave port 共用檢查由 [`wave_port_conflicts`](wave_ports.py) 負責；profile 檢查整張板，compiled frontend 只檢查已宣告通道。

## Native acquisition

`acquire(soc, rounds=1, ...)` 取得積分 IQ。結果按 ADC 宣告順序排列，末軸為 `[I, Q]`。沒有遮罩或 reducer 時沿用 QICK 的正規化、`remove_offset` 和平均。要保留未平均的實體讀取，用 `get_raw()`，它保留 ADC 的整數積分值和所有 trigger。

原生 projection 的 `threshold` 和 `angle` 可以是全 ADC 共用的純量，或按宣告順序完整給每個 ADC 一個值。`angle` 用 rad，`threshold` 用除過積分長度的單位。扣 offset 依 `remove_offset`；投影值 `I cos(angle) + Q sin(angle)` 嚴格大於 threshold 才計為 excited。結果的 I 為 excited fraction，Q 為零。只想分析部分 ADC 時，不能用缺項的列表指示其他 ADC 保留 IQ。校準與選項由 caller 提供，見 [ADR-0074〈原生 QICK projection 的 readout 與 caller 分工〉](../../../docs/adr/0074-flat-readout-module.md#原生-qick-projection-的-readout-與-caller-分工)。要用 cfg classifier 或在同一結果保留分類和 IQ，改用[取數歸約](#reduced-acquisition)。

`acquire_decimated` 取得時域 traces，平均 software rounds，不先平均 reps。Framework 不接受非空的 `herald`，因為事後篩選需要積分 shots。模擬的 trace 形狀見 [Decimated acquisition](v2/simulation/README.md#decimated-acquisition)，原生與框架在取消時的收尾差別見 [Stop 與零輪](v2/simulation/README.md#stop-與零輪)。

## Registered shot masks

用 `register_shot_mask_source(consumed_reads, source)` 把實體讀取轉成逐發 keep mask。`consumed_reads` 以 ADC channel 為 key，值是該 ADC 的零基實體讀取索引。`TimelineBuilder` 錄下註冊，到 build 時轉交 Program。Module 另可經 [`Module.register_shot_mask_sources`](v2/modules/base.py) 在 body 組裝後註冊，例如 [HeraldReset](v2/modules/README.md#herald-resets)。

[`ImproveAcquireMixin.register_shot_mask_source`](acquisition.py) 定義 callback 的形狀、驗證時機與合併方式。取數只傳給來源它消耗的讀取，IQ 已除積分長度但未扣 offset。所有來源都接受，才保留該 shot。輸出和 round hook 省略已消耗的讀取與沒有剩餘讀取的 ADC；其餘順序不變。平均除以所有完成的 shots，**不是**只除以通過遮罩的 shots。這保留接受率的影響，見 [ADR-0093〈Herald reset 與逐 shot 遮罩〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)。

要自行算條件均值，用 `get_shot_result()` 取最後完成輪的可見整數 IQ 和獨立 bool mask。它不刪除被遮的 shots；沒有來源時 mask 全 True。回傳 IQ 的軸為 `(points, reps, reads, 2)`，mask 為 `(points, reps)`。若要看包含已消耗讀取的實體資料，仍用 `get_raw()`。有註冊來源時不接受原生 `threshold` 或 decimated 取數；可先用 `check_shot_mask_options` 檢查。Reduced acquisition 將 mask 傳給 reducer。

## Reduced acquisition

把一個 [`ShotReducer`](shot_processing.py) 傳給 `prog.acquire_reduced(soc, reducer=..., rounds=...)`。`start(points)` 建一次 state；每個完成輪用 `add(state, shots, mask)` 更新；`output(state)` 供 round hook 和最後結果共用。`shots` 按可見 ADC 編號索引，為 `(points, reps, reads, 2)` 的 float64 積分 IQ，除以積分長度，不扣 IQ offset。`points` 按 C order 合併所有非 reps 的 loop；沒有掃描時為 1。輸出保留第一個 `points` 軸，可再帶固定形狀、長度皆大於零的 feature axes。取數層還原掃描軸並分離 reducer state，不再平均。需要硬體分輪操作時才用 `step_rounds=True`，先回 `None`，最後從 `finish_acquire()` 取結果；模擬不支援。`threshold`、`angle` 和 `herald` 不可與 reducer 一起傳。State、shape 和失敗契約見 [`ShotReducer`](shot_processing.py) 與 [`acquire_reduced`](acquisition.py)；硬體／模擬共用歸約和 round 的責任見 [ADR-0093〈Shot sums 與 heralding〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)。

| 要加總的資料 | 入口 |
| --- | --- |
| IQ 二階矩、三階矩或聯合分類 | [`shot_sums(prog, axes)`](v2/read_axes.py) 或 [`product_sums(prog, axes)`](v2/read_axes.py)。`Classify` 產生 one-hot。`IQ` 預設軸順序是 `(1, I, Q, I², IQ, Q²)`；`order=3` 加上 `(I³, I²Q, IQ², Q³)`。多軸按指定順序取逐發外積，跨已接受的 shots 相加。 |
| 單 ADC、單一二階 IQ 軸，需要 QICK 的 IQ 零點 | [`IQ(read, offset_corrected=True)`](v2/read_axes.py)。在算矩前扣 offset；限制及 static PFB 設定缺失的行為見 `shot_sums`。採 opt-in，不改其他軸的零點，見 [ADR-0093〈選用校正後的 IQ 矩〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#選用校正後的-iq-矩)。 |
| 多 tone 各自的校正矩 | [Mux IQ sums](v2/README.md#mux-iq-sums) 說明 ADC 限制、tone 順序與輸出形狀。 |

先 build，再以 emit tag 或未加 tag 的 module 名稱解析軸。名稱、tone、可見索引、Branch 等值條件，以及 opaque trigger、Repeat 與跳轉的拒絕條件，見 [`shot_sums`](v2/read_axes.py)。顯式 tag 仍受 QICK 全程式唯一性檢查。`split_sums` 從末軸二階 IQ 矩取計數與複數均值；`split_cubic_sums` 取未中心化矩，供 SNR 分析。逐點誤差估計不在 reducer，見[逐點 shot SEM](../analysis/README.md#逐點-shot-sem)。需要 Schedule 即時圖或重試時，從 [Schedule 取數與 converter](../experiment/v2/runtime/README.md#schedule-run-acquisition) 交入 reducer。

### 具名統計

在 `zcu_tools.program.v2.read_axes` 用 `ProductSums` 子類別宣告讀出軸。類別的 `.axes` 依宣告順序交給 `product_sums`。它與 `shot_sums` 累加同樣的逐發外積，另以唯讀的 `reducer.feature_shape` 提供配置陣列所需的特徵尺寸，以 `reducer.classes` 提供每個分類讀出的類別。原有 `shot_sums`、`split_sums`、`split_cubic_sums` 可照舊使用。

```python
from zcu_tools.program.v2.read_axes import IQ, Classify, ProductSums, product_sums

class HeraldedStats(ProductSums):
    herald = Classify("herald")
    pre = IQ("pre")
    post = IQ("post")

reducer = product_sums(prog, HeraldedStats.axes)
sums = prog.acquire_reduced(soc, rounds=rounds, reducer=reducer)
assert sums is not None  # Non-stepped acquisition returns the sums.
s = HeraldedStats(sums, classes=reducer.classes)
ground = s.herald.g
n_ground = ground.count
pre_mean = s.pre[ground].mean
within_pre = s.pre[ground].sum_iq
across_reads = s[ground].sums[..., IQ.I, IQ.Q]
```

宣告 `Classify` 只說看哪個讀出，有哪幾類由當次的校準決定。`product_sums` 從 Program 解析一次，放進 `reducer.classes`；建立 `ProductSums` 時一起交入，存檔後從檔案讀回。每項 [`ReadoutClasses`](../analysis/readout_classes.py) 記錄依欄序的類別名稱，和校準的讀錯機率表。`ProductSums` 代表量到的資料，只帶著這份表，不做校正。

類別用名字取，例如 `s.herald.other`；這次讀出沒有的類別會報錯並列出現有類別。多個讀出的條件用逗號並列，例如 `s[s.q1.e, s.q2.g].count`，順序不影響結果，沒選到的讀出保留全部類別。在上例中，`s.shape` 與 `s.pre.shape` 都是掃描維度加上 herald 的類別數，選取 `ground` 才移除類別軸。取單一 IQ 時，其他 IQ 軸固定在 `IQ.ONE`，不把矩相加。`within_pre` 是同發的 `I_pre × Q_pre` 總和，`across_reads` 是同發的 `I_pre × Q_post` 總和。`IQ.I` 等索引是普通整數，聯合陣列的索引仍依讀出軸順序。

有單一 IQ 特徵軸的總和可直接用 `IQStats(sums)`。末軸六欄代表二階，十欄代表三階；獨立 tone 等前置維度全部保留。`.count` 與 `.sum_i`、`.sum_q`、`.sum_i2`、`.sum_iq`、`.sum_q2` 等屬性讀原始總和。`.mean` 與 `.moment1` 至 `.moment3` 各除以該點、該類的發數，矩張量每階增加一條依 I、Q 排列的軸，不做中心化。零發的計數是 `0`，缺測是 `NaN`，兩者的平均與已取得的矩都是 `NaN`。對二階資料要求三階矩，或選取不存在的分類，會報錯。

兩種入口的 offset 校正都只限單 ADC、單一二階 IQ 軸、每發一次積分且無 mask；不對聯合陣列做 offset 校正。`IQStats` 和 `ProductSums` 只解讀已取得的統計，存檔來源、實際軸序和校正方式仍由實驗確認。

### Conditional readout

要保留各 herald 類別，不要用 reset 遮掉它們。把同一 readout 以 `herald` 和 `terminal` 兩個 tag 發射，再用 `shot_sums(prog, [Classify("herald"), IQ("terminal")])`。`split_sums` 回傳每類計數和條件 IQ 均值。各類依跨完成輪的總計數加權，沒有對各輪均值再作平均。零計數或未量到的 NaN 計數不捏造均值。何時用獨立 heralded 實驗，見 [ADR-0093〈保留獨立 heralded 實驗的條件〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)。

## 完成輪與停止

[`RoundHookMixin`](acquisition.py) 只對完成輪呼叫 `round_hook(round_count, data, cancel_flag)`。`data` 是到該輪為止的平均或 reducer 輸出，不是 `get_raw()` 的整數 transport buffers。Hook 可用 `cancel_flag.set()` 禁止開始下一輪。`EarlyStopMixin` 丟棄未完成輪；若在零個完成輪時停止，`finish_acquire()` 拋 `StoppedPartialAcquireError`。模擬的 backend 取消與這個框架判定如何相接，見 [Simulation Stop](v2/simulation/README.md#stop-與零輪)。

實機的積分 chunk 超出預期 shot 數時，`AcquisitionContractError` 列預期、已收、本次的 shots 數、每 channel 的列數與零基 round index。不寫入或裁切該 chunk，不發布未完成輪；`get_raw()` 仍可讀該輪已接收的較早 chunks。QICK `AcquireMixin` 驅動準備、回收與最後彙整，實機積分輪的收尾由 `EarlyStopMixin` 接管，reducer／mask 處理則在 `ImproveAcquireMixin`。升級 QICK 時核對 acquire 參數欄位、`finish_round()` 回傳值與 `_average_buf()` 資料形狀；從 [`acquisition.py`](acquisition.py) 追擴充點，從[取數測試](../../../tests/program/test_acquisition.py)查 round hook、完成輪次和取消接縫。

## Shot time

[`shot_time_s`](shot_time.py) 用各掃描點的 shot 長度、共同 `relax_delay_us`、正整數 `reps` 和 `rounds` 估計完整取數的 shot 秒數。不計固定取數開銷或 flux ramp。Readout generator 的未量化估值見 [`PulseReadoutCfg.nominal_duration_us`](v2/modules/readout.py)，它不含 ADC window。模擬 request 用[整數單輪 pacing](v2/simulation/README.md#round-pacing)，不走此公式。

## Runtime event time

Runtime 事件把輸出 offset 存在 s14。Pulse 和 ConfigReadout 直接用 `s_out_time`。具名 Trigger 由 timeline 先排定 s14，QICK 再依現有的 s14 發出前緣，按寬度推進到後緣。三者都不另配事件時間 register。若基準未變，且差值放得進 ALU 立即數（−2²³ 到 2²³−1 cycles），下一事件只加差值；差值放不下、原生指令寫 s14，或 Branch 合流後，就重載基準。一般 Repeat 的各步差值都放得下時，也用 s14 作時間指針。TIME 更新獨立 reference，不讀寫 s14；這對最佳化的限制見 [IR 的 output offsets](v2/ir/README.md#output-offsets-and-scheduling-windows)。

板卡摘要用 [`describe_soc`](soc_summary.py) 查 generator／readout 的實體 port、sample rate 和容量。Port label 採 ZCU216 的 RF-DC 編號，其他板卡會拋 `NotImplementedError`。
