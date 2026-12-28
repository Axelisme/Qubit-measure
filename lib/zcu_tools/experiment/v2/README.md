**讀者：** framework-dev、lab-author。查 v2 實驗的取數和硬體座標入口。

# `zcu_tools.experiment.v2`

要編排 host 迴圈、live buffer、取數與重試，查 [Runtime README](runtime/README.md)。Core 如何宣告 Result，以及 caller 如何保存，見[實驗層](../README.md#實驗介面與資料)。本 package 不決定實驗初值、擬合或前端附件，分工見 [ADR-0069](../../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)；前端如何取得實驗定義見 [ADR-0072〈Lab 定義與組合根〉](../../../../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。Program 的建構與編譯政策見 [ADR-0083](../../../../docs/adr/0083-program-macros-and-timelines.md)。

## v2 工具與實驗輔助

量化使用 `soccfg`，不借用硬體連線。規則 sweep 用 [`round_sweep_dict`／`sweep2array`](utils/round_zcu.py)。相鄰格點量化後重合會報錯，不靜默減點。獨立 scalar 或 custom array 用 `round_zcu_*`，不是逐點重做同一個規則掃描。

| 用途 | 查哪個入口 |
| --- | --- |
| Time 座標 | [`round_zcu_time`](utils/round_zcu.py) 說明最近 cycle；規則 grid 用 QICK 的 start/span 與 signed step，不要自行對每點取 floor：起點可能偏一個 cycle，負向 sweep 也可能越過終點。 |
| 要調整時間窗而非觀察既定座標 | [`plan_time_sweep`](utils/time_sweep.py) 說明如何向上量化步長、縮點且不越過終點。把回傳的 `SweepCfg` 同時給 compiler 和預覽，原始要求由 caller 保留；不足兩點就報錯。 |
| Frequency | [`round_zcu_freq`](utils/round_zcu.py) 區分 DDS 與顯式提供 `mixer_freq` 的絕對 RF，並說明 `ro_ch` 的共同 grid。 |
| Gain | [`round_zcu_gain`、`sweep2array` 與 `round_sweep_dict`](utils/round_zcu.py) 說明如何重現截斷後的整數 word。Host grid 逐點由 `start_word + i * step_word` 取值，存檔與逐點 pulse 使用同一座標。硬體 sweep 則穩定化端點；兩者都不用浮點插值重算 word。不把超界需求鉗到滿刻度。 |
| G/E 讀出 SNR | [`snr_as_signal`](utils/snr.py) 從十個三階總和分量取 `IQStats` 的正規化矩，沿 g/e 均值差投影後計算 pooled-sigma SNR 和 `skew_penalty`，保留其餘 sweep 軸。 |
| 分類計數的比例與誤差 | [`estimate_population`](utils/populations.py) 收 `s.q1.e` 這類條件，用跟著計數存放的讀錯機率表校正，回傳比例與標準誤。給整個讀出就多一個類別軸。`estimate_covariance(a, b)` 回傳兩個條件的共變異數，可用於比例相減的誤差；每個整份讀出條件多一個類別軸。傳入 `start=[(s.h1, s.q1), (s.h2, s.q2)]` 時，兩個估計函式把最後的 X mask 軸換成起始狀態軸。每個 mask 分開校正，再取 herald 的 g、e，按施加 X 後的狀態分組。`can_correct_readout` 說明這批資料能不能校正。 |
| 合併 Result 或 T1 sampling | [`utils.helper`](utils/helper.py)、[`utils.t1_sampling`](utils/t1_sampling.py)。 |
