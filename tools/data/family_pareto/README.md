**讀者：** framework-dev、agent。選凍結場景、查可用的精度和耗時證據，或核對場景 pin。

# 凍結的 Engine 場景

## Owner 與用途

[`frozen-synthetic.index.json`](frozen-synthetic.index.json) 與 [`frozen-real.index.json`](frozen-real.index.json) 是已發布 v4 場景的有序索引。兩份索引都會讀取，但無參數時只載入 [`PARETO_DEFAULT_NAMES`](../../family_pareto.py) 的 payload 與參考解；留在 index 不等於加入預設。用 [`--scenario NAME`](../../simulation-benchmark.md#single-scenario-remeasurement) 可選一列非預設的 v4 場景。[量測入口](../../simulation-benchmark.md#engine-family-pareto-table)只讀凍結物理，計 Engine 演化，不重建 lab 裝置或前端。DOP853 profile 不作 family 去留證據。

| 要核對什麼 | 入口 |
| --- | --- |
| 已發布的輸入 | 依[場景範圍](#場景範圍)選物理座標，從上方兩份索引查完整 pin。核對方法和重建限制見[數值與容器契約](#數值與容器契約)。 |
| 重新量一列 | 見[單一場景重測](../../simulation-benchmark.md#single-scenario-remeasurement)。若需重建輸入或補解，先看[凍結流程](../../simulation-benchmark.md#freeze-numeric-scenes)。 |
| family 去留 | 在[優勢場景](#family-優勢場景)和[未入選的候選](#未入選的候選)核對合格對手、時計與 A/A。 |
| 同浴改動的覆蓋 | 分開查[固定場景的數值證據](#同浴相干轉移的數值證據)和[完整 Run 成本與覆蓋](#完整-run-成本與覆蓋)。 |
| 舊版比較 | [歷史場景](#歷史場景)列出舊表與適用範圍。 |

採用什麼場景見 [ADR-0096〈場景庫〉](../../../docs/adr/0096-simulation-validation.md#場景庫)，何時足以留用或刪除 family 見 [ADR-0096〈Family 去留〉](../../../docs/adr/0096-simulation-validation.md#family-去留合格只比耗時)。機制能否進某環境另由 [ADR-0086 的支援格與准入](../../../docs/adr/0086-simulator-charter.md#變更流程與先例)決定；凍結場景不是環境放行表。

## 場景範圍

基線與同浴場景如下。另有補量後加入的[優勢場景](#family-優勢場景)。宣告見 [Single／Integer 特徵場景](../../family_pareto_feature_scenes.py)和 [FTF 同浴場景](../../family_pareto_ftf_scenes.py)，實測分布見 [Colab 基線](summaries/library-baseline.md)。Single 用 40 維求解基底，演化最低 21 個能態；Integer 用 80 維，演化最低 20 態。兩者保留腔的 Purcell 損耗；FTF 保留兩腔各自的損耗。未另列時，各點從 DC 工作點的熱平衡態出發。表中耦合是共旋 Hamiltonian 的矩陣元幅值，不是板卡的脈衝增益。每格固定一個候選，不經 Program 編譯、讀出或 ADC。

| 場景 ID | 用來區分的物理條件 | 候選 |
| --- | --- | --- |
| `idle_coherence` | 三能階相干初態，兩點各 1.5 ns idle。 | `t4` |
| `feature_single_shaped_long` | 0.5 Φ₀，52 段 100 ns Gaussian，0→1 共振、2.5 MHz，四相位循環。 | `single_tone_gate`、`shaped_sambe`、`period_table`、`dop853` |
| `feature_single_plateau_long` | 0.5 Φ₀，52 段連續 20 ns 恆幅 gate，0→1 共振、2.5 MHz、非週期相位。 | `dyson`、`single_tone_rwa`、`floquet_period`、`t6` |
| `feature_single_plateau_biased` | 0.45 Φ₀，兩點各兩段 100 ns X/Y 恆幅 gate，0→1 耦合 2.5 MHz，失諧 ±100 MHz。 | 同恆幅長列 |
| `feature_single_shaped_phase_order` | 0.5 Φ₀，兩點各 44 段 100 ns Gaussian，非週期相位，0→1 共振，耦合 0.3／1.5 MHz。 | 同 Gaussian 長列 |
| `feature_single_slow_constant` | 兩段 100 ns 恆幅、15 MHz 載波，相位 0／π/2。 | `slow_envelope`、`dop853` |
| `feature_integer_constant_pair`（J1） | DC 0，兩組各 128 ns 同起迄恆幅雙音。Pump 2.5 MHz、共振；Stokes 0.25 MHz、+50 MHz。 | `multitone_rwa`、`common_frame`、`floquet`、`dop853` |
| `feature_integer_shaped_overlap` | 取兩個 300 ns Gaussian 的 150 ns 重疊窗；同一 charge operator，2→3 和 0→3 各共振、3 MHz。 | `multitone_gate`、`dop853` |
| `feature_ftf_mixed_shaped` | 0.48／0.20／0.49 Φ₀、32 態；F1 的 0→2 和 F2 的 0→1 各共振、2.5 MHz，雙音 Gaussian 同起迄 100 ns。 | `multitone_gate`、`dop853` |
| `b2-ftf-q2-constant`（B2c） | 固定 0.499998008／0.20047976／0.49999864 Φ₀，24 態，4–6 等幅相干初態。F2 恆幅 413.995726 ns。 | `t6`、`floquet_period` |
| `b2-ftf-overlap-sampled` | 同 B2c 初態、模型與時長；F1 和 F2 同時播放，各用 [3,969 個包絡取樣](b2-sampled-envelopes.csv.gz)。改了包絡和 tone 數，不作單因子對照。 | `dop853`、`multitone_gate` |
| `b3-ftf-flux-ramp` | B2 的模型與初態；256 ns 無驅動，coupler flux 加 50 µΦ₀。 | `adiabatic_map` |
| `b3-ftf-driven-flux` | 同一 coupler 波形縮至 192 ns，全段加 F2 恆幅 tone，0→1 耦合 0.6 MHz、失諧 −5 MHz。 | `flux_dop853` |
| `b5-ftf-gaussian-train` | B2 模型與初態；單點 512 ns，F2 以一段包絡播放四個 Gaussian。 | `shaped_sambe` |
| `b5-ftf-short-gaussians` | B2 模型與初態；三個 512 ns 點，在相同中心各播 σ4／5／6 ns 的 Gaussian，三點共用一個 gain band。 | `period_table` |
| `b4-ftf-long-gaussian` | B2 模型與初態；F2 共振，0.05 MHz，512 ns Gaussian、σ128 ns。 | `single_tone_gate` |
| `b4-ftf-same-port-tones` | B2 模型與初態；同 F2 port 的 512 ns 雙恆幅 tone，耦合 0.05／0.005 MHz、失諧 0／+50 MHz。 | `common_frame` |

B2 的共同跳躍 4→1 和 6→3 可將 4–6 相干轉到 1–3。B3 用 smoothstep 的九點取樣插值，浴仍取 DC schedule level；B4、B5 沿用 B2 的同浴分組。這些是針對同浴轉移的見證，不代表所有 flux 波形、gain 或失諧都已量過。FTF 的深序列、gate 配對比例與 cache 攤提不由這些單段證明；單體 100／200-gate 尾端由 [`long_gate_sequence_input`、`long_shaped_gate_sequence_input`](../../family_pareto_scenarios.py) 宣告，不屬於基線。

## Family 優勢場景

下表每列對比同一場景下最快的合格對手，CPU／wall 分開。除非另註，數字是整列 [`first_evolve`](../../simulation-benchmark.md#engine-family-pareto-table) 的中位耗時之比；每筆用新 Engine 與空 history。補量的 A/A 是同版、同 VM 各五次的最大配對差，不串接不同 VM 的秒數。表中的 A/A 不是用中位秒數算出。下表記錄量測支持哪些優勢，不是逐族的裁定收據；去留按 [ADR-0096](../../../docs/adr/0096-simulation-validation.md#family-去留合格只比耗時) 的規則。末態差指完整 density 對獨立參考解的最大元素差。B4 的無群組 Integer 比價不是 B4 的 FTF 同浴驗證。

| Family | 預設場景與量測版本 | 最快合格對手；快幾倍 CPU／wall | 末態差；A/A CPU／wall |
| --- | --- | --- | --- |
| `shaped_sambe` | `feature_single_shaped_long`，單點 52 段 Gaussian；後驗 `00b9b8202` → `f93ee5bfc`，候選 0.3326／0.3327 s。 | `dop853`，同 VM 189.325／189.438 s；[原始基線](summaries/feature_single_shaped_long.md)另有其當時的比價。 | 1.10e-4；0.15%／0.16% |
| `period_table` | `feature_period_table_band_reuse`，Integer 96 點各 16 ns Gaussian，0→3 共振，循環八種 σ、同一 gain band；`f93ee5bfc`。 | `dop853` 2.406／2.430 s；候選 1.190／1.199 s，固定與預設走的 `shaped_sambe` 也較慢。 | 7.74e-7；3.85%／3.97% |
| `floquet_period` | `feature_single_plateau_long`，[B6 初次遷移](b6-floquet-period-evidence.json) `15f1ba46a` → `cd997a1d3`。 | 比 `single_tone_rwa` 少 42.98%／43.00%；比 `t6` 也快。固定 `dyson` 兩版均過不了精度 guard。 | 8.71e-7；兩族最高 6.08%／6.16% |
| `common_frame` | `feature_common_frame_same_port`，Integer 同一 port 的兩個 32 ns 恆幅 tone；`d64835254`。 | `dop853`；4.781×／4.783× | 1.19e-5；1.20%／1.20% |
| `multitone_gate` | `feature_multitone_gate_phase_reuse`，Integer 192 點共用一個 24 ns 雙音 Gaussian phase grid；`d64835254`。 | `dop853`；1.726×／1.726× | 1.44e-4；0.87%／0.89% |
| `single_tone_gate` | `feature_single_tone_gate_long_reuse`，Integer 96 點只改 384 ns 共振 Gaussian 的相位；`d64835254`。 | `shaped_sambe`；13.866×／13.870× | 1.40e-4；0.014%／0.059% |
| `single_tone_rwa` | `feature_single_plateau_biased`，`48bb8cf84`。 | `floquet_period`；13.47×／13.38× | 3.64e-5；4.01%／4.01% |
| `multitone_rwa` | `feature_multitone_rwa_integer_long_pair`，Integer 512 ns 恆幅雙音，兩個 port，耦合 0.15／0.015 MHz、失諧 0／+50 MHz；`4e9d285ee`。 | `common_frame`；4.718×／4.718× | 1.32e-6；3.60%／3.64% |
| `dyson` | `feature_dyson_ftf_low_power_spectrum`，FTF 32 態，F1 的 1 µs 低功率光譜，兩檔耦合 3.5／7.0 kHz 各 101 點，失諧 ±0.75 MHz；`fad9ed625`。 | `floquet_period`；2.229×／2.227× | 5.4813e-6；3.082%／3.283% |
| `floquet` | `feature_floquet_integer_stark_plateau`，Integer 20 態，兩音同 port、恆幅 1 µs、不含 ramp。Stokes 比 2↔3 低 100 MHz，0→3 線下移 0.3 MHz，32 點掃移位後的線 ±5 MHz；[B6 重驗](#雙音-floquet-重驗)。 | `dop853`；少 83.31%／83.38% | 1.24445e-6；0.262%／0.273% |

`f93ee5bfc` 的上述兩個重測場景不含同浴群組，後續同浴步長修正不影響比較。`period_table` 勝過預設走的 `shaped_sambe`；52 段恆幅列的 `floquet_period` 勝過預設走的 `single_tone_rwa`。`shaped_sambe`、`single_tone_rwa`、`multitone_rwa` 和 `dyson` 的優勢列中，預設走各自的族，只作對照。B4 的三個 Integer 比較在 `76189de14` → `d64835254` 的同一 Colab CPU High-RAM VM 做，預設仍走各自的族；`b834e6db1` 的單音拆分與步長修正不改這三列。`floquet_period` 的[最終單體重驗](b6-floquet-verification.json)用 `cf530b7df` → `5463f863`，末態差仍為 8.709e-7，耗時變化小於同版 A/A。保留初次重測已證明的優勢，不與另一台 VM 的對手重算比值。

### B7 候選配對

候選 `2224e367` 與歷史 `f6d9dfea5` 逐列在同一台 CPU High-RAM Colab VM 重播凍結輸入及獨立參考解。表中的秒數是候選上 `first_evolve` 各五筆的 CPU／wall 中位數。A/A 是歷史版最大配對差。三列的預設選路都實走目標 family，只作對照。

| 凍結場景 | 候選實走與最大末態差 | 合格對手與 A/A |
| --- | --- | --- |
| `feature_single_slow_constant` | `slow_envelope` 兩段各 100 ns；歷史 `2.966499e-3` 降至 `1.296034e-6`。CPU／wall `0.043601／0.043720 s`。 | `dop853` 同樣合格（`1.274088e-6`），耗時 `9.521／9.540 s`。候選兩個時計均少 99.54%；A/A `14.18%／14.27%`。 |
| `feature_single_plateau_biased` | `single_tone_rwa` 四段各 100 ns；誤差維持 `3.644396e-5`，耗時 `0.010835／0.010838 s`。 | `floquet_period` `0.146894／0.146963 s`、`t6` `1.07937／1.07986 s`。候選兩個時計各少至少 92.62%；A/A `2.32%／2.31%`。`dyson` 的精度 guard 拒絕。 |
| `feature_multitone_rwa_integer_long_pair` | `multitone_rwa` 一段 512 ns；誤差維持 `1.320384e-6`，耗時 `0.013782／0.013785 s`。 | 比合格的 `common_frame` 和 `dop853` 少至少 77.39%；A/A `4.62%／4.62%`。`floquet` 兩版首次 evolve 均在 300 秒逾時，沒有精度數據；300 秒是候選耗時的兩萬倍以上，不論它是否合格，都不會快過候選。 |

批次化後的 `b72fd729` 在同一 15 MHz 凍結場景保留兩段各 100 ns 的預設 `slow_envelope` 路由與 `1.296034e-6` 末態差。同一台 High-RAM VM 上，兩組候選 CPU／wall 中位數落在 `0.020330–0.020755／0.020334–0.020789 s`；`dop853` family 使用 DP5(4) CPU tableau，合格且耗時 `5.791／5.794 s`。候選兩個時計均少超過 99.6%；同版兩次中位數差為 2.07%／2.21%。

定版候選 `501d6c283` 與基準 `56ea64240` 再逐列在同一台 CPU High-RAM VM 重測其餘三族。秒數同樣是候選上 `first_evolve` 各五筆的 CPU／wall 中位數；A/A 是同版重複量測的最大配對差。

| 凍結場景 | 候選實走與最大末態差 | 合格對手與 A/A |
| --- | --- | --- |
| `feature_single_plateau_biased` | `single_tone_rwa` 四段共 400 ns，`3.644396e-5`；`0.018619／0.019009 s`。 | 比 `floquet_period`（`0.2461／0.2466 s`）少 92.43%／92.29%，比 `t6`（`1.759／1.760 s`）少 98.94%／98.92%；A/A `8.70%／10.08%`。`dyson` 不過該列的精度 guard。預設選路的計時單位在 VM 時限內未完成，預設路由由下段的場景庫配對證實。 |
| `feature_multitone_rwa_integer_long_pair` | `multitone_rwa` 一段 512 ns，`1.320384e-6`；`0.014733／0.014775 s`。 | 比 `common_frame`（`0.06155／0.06156 s`）少 76.1%／76.0%，比 `dop853`（`1.083／1.084 s`）少 98.6%／98.6%；A/A `4.65%／4.65%`。`multitone_gate` 不是此列的候選。`floquet` 未重測，理由同上表。 |
| `feature_dyson_ftf_low_power_spectrum` | `dyson` 202 段，`7.968040e-6`；兩組合併 `5.228／5.232 s`。 | 比 `floquet_period`（`9.915／9.919 s`）少 47.3%，比固定 `dop853`（實走 DP5(4)，`266.3／266.8 s`）少 98.0%；A/A `2.15%／2.17%`。`single_tone_rwa` 不過精度 guard；`t6` 兩版都在 300 秒逾時，不會快過候選。候選的 Dyson 首次 evolve 比基準慢約 44%；這不是完整 Run 成本，202 點完整 Run 的倍率見 [B7 完整 Run](#b7-完整-run)。 |

預設場景另以 `7336dcd0` → `2224e367` 配對。24 個凍結場景的實走路由、分段、時長及前綴執行均不變，候選 24 列的最大末態差均 ≤ `2e-3`（最高 `9.478144e-4`）。22 列誤差相同；15 MHz 低載波列的改善見上表，Dyson 的 `feature_dyson_ftf_low_power_spectrum` 保持 202 段，誤差由 `5.481278e-6` 變為 `7.968040e-6`。`56ea64240` → `501d6c283` 重核同 24 列，路由、分段、時長與末態差的結論相同。這些是場景證據，不是完整 Run 的時間或批次驗收。

## 同浴相干轉移的數值證據

### 單音 B2c 的機制診斷

[B6 初次遷移](b6-floquet-period-evidence.json)在同一 Colab CPU High-RAM VM、同凍結場景和獨立解下，以 `15f1ba46a` → `cd997a1d3` 比較。此場景 24 態，有 261 個同浴群組。固定 `floquet_period` 和預設選路的末態差均從 5.686e-3 降至 4.669e-8。[最終候選](b6-floquet-verification.json) `5463f863` 固定該族仍為 4.669e-8。較早的 `c92439289`／`0ebb73821` 診斷中，移除候選的 transfer 重現舊誤差；舊路徑每周期用到 16 個 substeps 並未實質改善。這個對照只定位 B2c 的缺失轉移，不為其他平頂提供誤差界。

### B4 固定族的相干轉移

每列用相同場景及獨立解，在同一 Colab CPU High-RAM VM 做前後比較。計時為該列的演化，不是完整實驗。這三列與[優勢表的無群組 Integer 列](#family-優勢場景)分開。

| 固定族、場景 | 版本與模式 | 末態最大差 | Wall 秒數 |
| --- | --- | ---: | ---: |
| `single_tone_gate`，`b4-ftf-long-gaussian` | `76189de14` → `b834e6db1`，warm clear history | 1.0403e-2 → 3.5451e-5 | 0.09691 → 0.08753 |
| `common_frame`，`b4-ftf-same-port-tones` | 同上，warm clear history | 1.0368e-2 → 1.1802e-6 | 0.06555 → 0.07234 |
| `multitone_gate`，`b2-ftf-overlap-sampled` | `76189de14` → `d64835254`，`first_evolve` | 3.8856e-3 → 2.9442e-5 | 134.186 → 133.942 |

三列的遷移後末態差低於 `2e-3`。`multitone_gate` 沒有精度 guard，這筆只證明受測列；後續單音拆分不改它。B5 的同浴重驗見 [Gaussian train／short Gaussians 的量測](../../../lib/zcu_tools/simulators/README.md#shaped-drive-coherence-transfer-measurements)。

### 雙音 Floquet 重驗

[B6 最終數據](b6-floquet-verification.json)用 `08fd431a` 和 `5463f863` 配對重驗上表 1 µs、32 點的 Integer 平頂。固定 `floquet` 的 CPU／wall 中位從 34.132／34.161 s 降到 33.551／33.569 s，候選仍通過精度並勝過同 VM 的 `dop853` 201.059／201.926 s。`common_frame` 兩版都因精度 guard 拒絕 32 點，未逾時。另一台 VM 的接續檢查只證明兩版各 32/32 點自然走 `floquet`，不取接續的秒數比價。

### J1 短恆幅雙音未完成

[B6 同對版本的 J1 重驗](b6-floquet-verification.json)在一台 Colab CPU High-RAM VM 上量兩列 128 ns 恆幅雙音。固定 `floquet` 在兩版都記到兩列 guard 拒絕，也記到一次進入 `periodic_k0` 未返回。兩版 evolve 都達單次 300 s 上限，沒有末態，不能算精度合格或佔優。

## 完整 Run 成本與覆蓋

### 單音完整 Run

[B6 最終比較](b6-floquet-verification.json)是在同一 Colab CPU High-RAM VM 重播 FTF `twotone/freq` 301 點，每相位取暖機後同程序第二次完整 Run，不量 Numba 編譯或快取載入。各相位一次 acquire，預設均走 561 段 `floquet_period`，無雙音 `floquet`。`08fd431a` → `5463f863` 的 wall／core 為 2.777／2.491 → 4.451／4.140 s，即 1.603×／1.662×；同版 A/A 為 1.019×／1.024×。

這筆低於 [ADR-0086 的 2× 成本關](../../../docs/adr/0086-simulator-charter.md#成本關與數值精度)，未達 1.2× 目標。使用者 2026-12-16 裁定保留 B6 已驗的整週期重用，剩餘單音成本另案做，不擋本批結案。這個裁定只處置這筆單音成本，不放寬其他場景、family、精度或 guard，也不授權落地。[初次遷移的 2.372× wall](b6-floquet-period-evidence.json)在播放優化前，不能當最終成本。

### 雙音完整 Run 覆蓋

沒有確認可重播且自然走雙音 `floquet` 的完整 Run，因此沒有可比較的雙音完整 Run 秒數或 A/A。上述 1 µs 平頂和 J1 是 Engine 證據，不能代用。`08fd431a`、`5463f863` 的 [3×3 AC Stark 路由探測](b6-floquet-verification.json)各完成三次 acquire，各走 90 段 `floquet_period` 和 90 段 `t4`，沒有雙音 `floquet`。舊 census 和歷史 journal 未查到正例；逾時或缺輸入的列不證明該族沒被用到。STIRAP 與 dual-tone reset 缺可重播校準，沒有用合成資料假作完整 Run。

### B4 完整 Run 與單體控制

同一 A/B 對使用同一 Colab CPU High-RAM VM。A 為 `6a3cae3d6`。各側啟動新程序，暖機一次後量同程序的第二次 Run，排除 Numba 編譯與磁碟快取載入。`freq_gain` 從 31×31、`chevron` 從 101×31 都縮到 11×11 點，不作完整尺寸外推。

| Run | B | 實測工作量 | Wall 秒數及 B/A | A/A 波動 |
| --- | --- | ---: | --- | --- |
| `twotone/ro_optimize/freq_gain` | `8a472aaf1` | 121 點 | 7.932 → 8.883，1.120× | 1.006× |
| `two_qubit/chevron` | `585a3294a` | 121 點 | 87.533 → 90.828，1.038× | 1.121× |
| `single` | `585a3294a` | 11 點 | 0.305238 → 0.299313，0.981× | A 1.025×，B 1.020× |
| `six` | `585a3294a` | 11 點 | 0.342 → 0.311，0.911× | 1.003× |
| `integer` | `585a3294a` | 11 點 | 0.344 → 0.341，0.990× | 1.010× |

`freq_gain` 兩側各走 1,209 段 `single_tone_gate`，prepare CPU 從 0.317 升到 0.831 s。沒有成功且具完整路由資料的 Run 驗到 `common_frame`，其機制證據仍是上面的固定族場景。`single` 用交錯順序每版 12 筆的中位數，同版波動比各版奇／偶中位數；其餘 A/A 取兩筆同版基準中較長的秒數除以較短的。早期固定順序的比較不與這組混用。

### B7 完整 Run

每個 A/B 對使用同一 Colab CPU High-RAM VM，各側啟動新程序、暖機一次後量同程序的第二次 Run，排除 Numba 編譯與磁碟快取載入。前三列量在合併 main 之前：A 是不含 B7 的 `b01ce7952`，另以歷史 `f6d9dfea5` 對照；B 是 `df1e0acb1`。之後的 B7 改動不在這三列實走的 family 上；合併 main 帶進的讀出改動同時作用於 A、B 兩側，B7 本身增加的時間看「增量」。低載波列在合併 main 之後重量：A 是 `8cf7161cc`，B 是 `7b0ec1a23`。

| Run | 實測工作量與實走 | Wall／core 秒數，A → B | Wall 每點 ms | B/A；增量 | A/A 波動 |
| --- | --- | --- | --- | --- | --- |
| FTF `twotone/freq` | 301 點；`single_tone_rwa` 2,449 段、`floquet_period` 561 段、`t4` 3,010 段 | 4.955／4.636 → 5.181／4.888 | 16.46 → 17.21 | 1.046×；+0.226 s。對 `f6d9dfea5` 為 1.093× | 1.020× |
| FTF `twotone/power_dep` | 202 點；`dyson` 202 段、`t4` 202 段 | 4.052／3.770 → 4.564／4.267 | 20.06 → 22.59 | 1.126×；+0.512 s。對 `f6d9dfea5` 為 1.115× | 1.004× |
| `mux/twotone_spectrum` | 11 點；`multitone_rwa` 11 段、`t4` 11 段 | 0.335／0.161 → 0.357／0.182 | 30.42 → 32.49 | 1.068×；+0.023 s。對 `f6d9dfea5` 為 1.023× | 1.024× |
| six 低載波 | 11 點；`slow_envelope` 11 段、`t4` 11 段 | 0.444／0.281 → 0.550／0.394 | 40.35 → 50.00 | 1.239×，三次 A 為 1.175–1.239×；+0.106 s | 1.041× |

前三列都在 1.2× 目標內。低載波列超過 1.2× 目標，低於 [ADR-0086 的 2× 成本關](../../../docs/adr/0086-simulator-charter.md#成本關與數值精度)；增加的時間在 `slow_envelope` 的 prepare。使用者 2026-12-17 裁定接受這一列批次版的成本，當時同 VM 量得 1.206–1.228×，剩餘成本另案優化。合併後重量的範圍與當時重疊，差距在同版 A/A 波動內。這個裁定不放寬其他場景、family、精度或 guard，也不授權落地。

## 未入選的候選

### Dyson 的其他候選

三個早期候選通過 guard 和末態檢查，預設也走 `dyson`，但同版同 VM 固定對手更快。它們留 index，不進預設集：`feature_dyson_detuning_sweep`（`48bb8cf84`）輸給 `single_tone_rwa` 2.98× CPU／wall；`feature_dyson_ftf_phase_sweep`（`4e9d285ee`）比 `floquet_period` 慢 50.14×／50.22×；`feature_dyson_ftf_detuned_plateau`（`2625fc14e`）比 `floquet_period` 慢約 138×／138×。前者是 single 的 96 點失諧掃描，後兩列分別改 FTF 相位及用 32 ns 失諧平頂。`feature_multitone_rwa_ftf_gaussian_scan` 也是 index-only：`48bb8cf84` 的 24 點 FTF 雙 Gaussian 比 `dop853` 慢 1.40×／1.40×。

### Floquet 的其他候選

`feature_floquet_integer_stark_short`（5.644 ns × 96 點）和 `feature_floquet_integer_stark_long`（192.804 ns × 32 點）通過 `252f720aa` 的舊 k=0 omission guard。該 guard 檢查只保留 [Floquet 的零階諧波](../../../lib/zcu_tools/simulate/evolution/kernels/_floquet_k0.py)所略去的影響。兩列的 `first_evolve` 比 `dop853` 慢 42.45×／42.46× 和 5.29×／5.29×。短列預設走 `dop853`，長列仍走 `floquet`，兩列都只留 index。

#### 1 µs 平頂試測

`873eec32a` 的四組試測在腳本中繞過 k=0 omission 與 convergence 放行，全序列實差雖低於 `2e-3`，但舊 omission 上界並不合格。`common_frame` 也曾被強制執行。這是 guard 鬆緊的歷史診斷，不能作現行合格比價。「20 態低」的座標取整後成為[入庫優勢列](#family-優勢場景)，用上方未繞過 guard 的重驗判讀。

#### 早期候選

`fa3642a24` 的三組 Integer 20 態恆幅雙音，各 11 點，`floquet` 均未通過 checked admission。只有 inspection，沒有凍結或演化，不能用來估耗時、末態差或取代[J1 播放逾時證據](#j1-短恆幅雙音未完成)。

## 歷史場景

舊場景仍可從 index 選取。下面是已發布的歷史摘要入口；同名 JSON 為數字來源。十三張表原在 `3545520dd`、同一協定分場景量測，A 列目前是 `7743f24a` 的重測。隨機恆幅和 Gaussian 相位表並非這十三張，也不在現行預設庫。[當時的比較結論](../../../docs/discussions/2026-11-13-family-dominance-within-tolerance.md)與[隨機相位的取樣限制](../../../docs/discussions/2026-11-14-random-gate-sequence-workloads.md)可用於解讀，不能跨表或跨時段裁定快慢。

| 要找的場景 | 已發布摘要 |
| --- | --- |
| Carrier 與 bias | [F](summaries/carrier_sweep.md)、[F-bias045](summaries/carrier_sweep_bias045.md) |
| Gain、長度、idle | [A](summaries/gain_sweep.md)、[L](summaries/length_sweep.md)、[I](summaries/idle_sweep.md) |
| Gate 序列的相位、長度與 bias | [N](summaries/gate_sequence.md)、[S](summaries/shaped_gate_sequence.md)、[N-bias045](summaries/gate_sequence_bias045.md)、[N-long](summaries/long_gate_sequence.md)、[S-long](summaries/long_shaped_gate_sequence.md) |
| 雙 tone 同時驅動與重疊 | [M](summaries/simultaneous_drive.md)、[O1 恆幅](summaries/overlapping_constant_tones.md)、[O2 Gaussian](summaries/overlapping_shaped_tones.md) |
| 隨機相位 | [恆幅](summaries/random_gate_sequence.md)、[Gaussian](summaries/random_shaped_gate_sequence.md)、[固定相位來源](random_gate_sequences.json) |

F/L/I/N 是各 24 點、21 能階的完整編譯序列，含對齊 gap、readout lead 和 companion 宣告。[單段 kernel 控制](../../family_pareto_kernel_scenes.py)各點只有一個 support，不從序列裁切。[常數雙音價格控制](../../family_pareto_multitone_scenes.py)含 C2b projections、`mtrwa_star_*` 單軸變動及 N=20/100 次相同 support；後者的 absolute start 不同，不代表共用 prepare key。[FTF gate 場景](../../family_pareto_gate_scenes.py)分相同雙音重複與 depth-500 的 gate 混合，後者保留單 tone tail 與 CZ 控制，不是校準 RB。歷史列有 pin 不代表 payload 或參考解仍可重建。

## 數值與容器契約

共用庫的 v4 gzip 存在 [`scenes/v2-physical-v4`](scenes/v2-physical-v4/)。原 v3 pin 留在 [`indexes/v1-physical-v3`](indexes/v1-physical-v3/)；原 payload 留在 [`scenes/v1-physical-v3`](scenes/v1-physical-v3/) 或同名的共用快取。現行工具拒讀 v3 index 與場景，不自動回退。用[格式歷程](../../../docs/storage-format-history/2026-12-19-simulator-physical-v4.md)選舊 checkout。參考解在共用 benchmark 的 `references/`，不入庫。[Freeze numeric scenes](../../simulation-benchmark.md#freeze-numeric-scenes) 說明如何先重建數值再備解，以及何時能用 `--update-index`，兩項計算各自授權。

清單釘 `name` 與 physical、oracle、metadata 三個 SHA-256。`physical_sha256` 含 model identity，`oracle_sha256` 依下述 codec 的數值身分計算；metadata 由 tools 解讀，含候選、route、companion 與來源，不能由檔名或容器 bytes 推論。檔名由名稱和 physical／metadata hash 的前 16 碼組成，讀取仍比完整 pin。[Evolution codec 與 reference key](../../../lib/zcu_tools/simulate/evolution/README.md#frozen-numeric-inputs-and-references)定義版本、單位、solver 容差交接與 source 關閉責任。

`feature_single_shaped_long`、`feature_single_shaped_phase_order`、`feature_period_table_band_reuse` 保留刪除 `gate_cache` 前的 metadata pin。以現行 builder 在空目錄查這三列會得到相同 physical／oracle hash，但 metadata hash 不符；預設量測直接讀入庫 payload。若重發，`manifest_sha256` 會變，不能直接和[原基線](summaries/library-baseline.md)比較。等物理本身需要新 pin 時一起更新 metadata。

Physical v3 的[重建證據](../../../docs/discussions/2026-12-06-secular-coherence-transfer.md#凍結場景與留下的問題)區分同 pin、改浴須換 pin、以及歷史基準已不能重現三種情況；未命中舊 pin 時停，不用不同 payload 冒充。即使物理宣告未改，改 native thread 或 BLAS 設定也可能改末位、hash 與 key。入庫場景的 producer 使用單原生執行緒與 `OPENBLAS_CORETYPE=Haswell` 作重建對照。
