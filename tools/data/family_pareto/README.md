# Frozen Engine scenes

**讀者：** framework-dev。凍結輸入的 owner、範圍與讀寫契約。

## Owner 與用途

`frozen-synthetic.index.json` 與 `frozen-real.index.json` 依 category 保存新庫及歷史列的身份。
兩份 version 1 清單只存每筆 name、physical_sha256、oracle_sha256 與 metadata_sha256。
Metadata hash 使用公開 `simulate.evolution.digest(record.metadata)`。
Git 保存場景庫與優勢候選的單筆 gzip，放在本目錄的 `scenes/v1-physical-v3/`。
Physical version 由 Evolution codec 擁有。檔名含 name、physical hash 前 16 碼及 metadata hash 前 16 碼。
歷史列的數值不遷移，仍位於 `<git common dir 上層>/.agent_state/benchmark/family_pareto/scenes/v1-physical-v3`。
參考解 NPZ 不進 Git，留在本機共用 benchmark 根目錄下的 `references/`。缺件時，在 Colab 用獨立 solver 重解，再把結果放回本機快取。量測工具只讀快取，不就地求解。清理單一任務時保留共用快取。

歷史集合有 1 個 synthetic、15 個完整 real、3 個單段 kernel、14 個常數雙 tone 價格控制與 16 個 FTF gate 場景。
Physical v3 驗收在同一台 Colab VM，以單 native thread 和 `OPENBLAS_CORETYPE=Haswell`，用 producer 在基準 `5d54864c8` 與候選 `944a67ce2` 各重建並讀回 64 筆場景。
17 筆 FTF 場景的浴物理改變，更新其 pin；18 筆重建符合原 pin。
另有 29 筆 v2 基準已無法重建到原 pin，v3 候選與 v2 基準的三個 hash 全同。
這 29 筆保留原 pin，在缺少符合原 pin 的 payload 時仍會 cache miss。
不拿重建出但不符合原 pin 的檔案餵給量測工具。
公開 `family_pareto.select_inputs(index, scenario, *, scene_cache=...)` 集中來源與 report 身份。
未指定 index 或 scenario 時，先讀這兩份清單，只選 `PARETO_DEFAULT_NAMES` 內的場景。
缺少任何預設名稱就失敗，不讀其他列的 payload 或 reference。
`--index PATH` 不帶 scenario 時全選該份清單，`--scenario NAME` 可嚴格單選非 Pareto 列。
未傳 `--scene-cache` 時只讀 checkout 內的數值目錄，不回退到歷史快取。要選未入庫的歷史列，明確傳 `--scene-cache DIR` 的絕對路徑。
Profile 列不作 family 去留證據。
跨兩份清單重名一律失敗，未選 scenario 也相同。缺檔列名稱、hash 與 producer 指令，不補建。
接縫只讀已凍結數值，不重建裝置、前端或使用者設定。
量測只在 `routing.evolve` 上進行。

`tools/family_pareto_feature_scenes.py` 與 `tools/family_pareto_ftf_scenes.py` 用物理量宣告特徵場景，`--scenario NAME` 的名稱取自清單。
歷史場景由 `family_pareto_scenarios.py`、`family_pareto_kernel_scenes.py`、`family_pareto_multitone_scenes.py`、`family_pareto_gate_scenes.py` 與固定 settings 持有。
Gate producer 直接組成 FTF 數值序列，不經 program 編譯。
`tools/dop853_segment.py` 持有 profile 座標與座標衍生名稱，透過 `profile_inputs()` 提供宣告。
Producer 預設 inventory 包含這些 profile 宣告，但固定 Pareto 預設名稱集合不變。
宣告與單列路由不會填入 index 或共用 cache。取得計算授權後，須顯式執行 producer 準備。
`family_pareto_scene_builders.py` 管理歷史 single/integer 的編譯與數值 source。
Single／integer 特徵列直接使用 `SingleFluxoniumModel`，FTF 特徵列直接組合 `JointModel`、drive ports 與兩個腔體，不經編譯。
重產用法見 [tools README](../../README.md#freeze-numeric-scenes)，模型建構與求解須分別取得計算成本授權。
這份資料不包含參考解，不表示所有 reference cache 都已準備好。

## 場景範圍

下表列出原始基線與後續追加的同浴列的物理座標與候選 family。每格只允許一個 family，不宣告 companion。候選仍須通過 guard 與末態誤差檢查才算合格。實測狀態、各列摘要與適用域缺口見 [Colab 同版基線](summaries/library-baseline.md)。

Single 與 integer 分別使用 40 native／21 retained 和 80 native／20 retained fluxonium，包含腔體 Purcell loss。FTF 保留兩個腔體各自的 Purcell loss。除了標出的相干初態，每個點從 DC Gibbs 初態出發。耦合是 co-rotating Hamiltonian 的躍遷矩陣元幅值，不是 DDS gain。載波相位以 shot t=0 為原點。場景不經程式編譯，也不含讀出。

| 場景 | 物理座標 | 候選 family |
| --- | --- | --- |
| `idle_coherence` | 原三能階相干初態。兩點各一段 1.5 ns 純 idle，沿用原 pin。 | `t4`。 |
| `feature_single_shaped_long` | 0.5 Φ₀，52 段 100 ns Gaussian，σ20 ns、17 knots。0→1 零失諧、耦合 2.5 MHz，四相位循環。 | `single_tone_gate`、`shaped_sambe`、`period_table`、`dop853`。原始基線另記已刪除的過渡對照。 |
| `feature_single_plateau_long` | 0.5 Φ₀，52 段連續 20 ns 恆幅 gate，沒有 idle。0→1 零失諧、耦合 2.5 MHz、非週期相位。 | `dyson`、`single_tone_rwa`、`floquet_period`、`t6`。 |
| `feature_single_plateau_biased` | 0.45 Φ₀，兩點各有兩段 100 ns 恆幅 X/Y gate。0→1 耦合 2.5 MHz，失諧分別為 −100 和 +100 MHz。 | `dyson`、`single_tone_rwa`、`floquet_period`、`t6`。 |
| `feature_single_shaped_phase_order` | 0.5 Φ₀，兩點各有 44 段 100 ns Gaussian，σ20 ns、17 knots、非週期相位。0→1 零失諧，兩點的耦合為 0.3 和 1.5 MHz。 | 同循環相位長列；較低耦合用來探 `single_tone_gate` 和 `period_table` 的 guard。 |
| `feature_single_slow_constant` | 0.5 Φ₀，兩段載波 15 MHz 的 100 ns 恆幅 pulse 緊接，相位 0、π/2。以 0→1 矩陣元度量的耦合為 2.5 MHz。 | `slow_envelope`、`dop853`。 |
| `feature_integer_constant_pair` | DC 0，兩組各 128 ns 同起迄恆幅雙音。以 0→1 為準，Pump 2.5 MHz、零失諧，Stokes 0.25 MHz、+50 MHz 失諧。兩組相位分別為 0/0、π/2/π。 | `multitone_rwa`、`common_frame`、`floquet`、`dop853`。 |
| `feature_integer_shaped_overlap` | DC 0。只留原兩段 300 ns Gaussian（σ50 ns）的 150 ns 重疊窗：2→3 取後半，0→3 取前半，每音保留原 13 knots。兩音皆零失諧、耦合 3 MHz，共用 charge operator。 | `multitone_gate`、`dop853`。 |
| `feature_ftf_mixed_shaped` | 固定 0.48／0.20／0.49 Φ₀，32 態。只播放 100 ns 同起同止的雙音 Gaussian，σ25 ns、33 knots。F1 的 0→2 與 F2 的 0→1 皆零失諧、耦合 2.5 MHz。 | `multitone_gate`、`dop853`。 |
| `b2-ftf-q2-constant` | 固定 0.499998008／0.20047976／0.49999864 Φ₀，24 態。DC 能態 4 與 6 等幅疊加初態。F2 恆幅 413.995726 ns，耦合 1.209030 MHz，失諧 −0.603476 kHz。 | `t6`、`floquet_period`。 |
| `b2-ftf-overlap-sampled` | 與恆幅列共用 bias、初態、浴與時長。F1、F2 同時播放，各用原 [3,969 個包絡取樣點](b2-sampled-envelopes.csv.gz)。耦合 2.096531／2.418208 MHz，失諧 −1.296590／−0.603476 kHz。 | `dop853`、`multitone_gate`。 |
| `b3-ftf-flux-ramp` | 沿用 B2 的 24 態、DC bias、浴與初態。256 ns 無驅動，coupler flux 增加 50 µΦ₀。 | `adiabatic_map`。 |
| `b3-ftf-driven-flux` | 同一 coupler 波形縮至 192 ns，全段加 F2 恆幅 tone。以 DC 0→1 為準，耦合 0.6 MHz、失諧 −5 MHz。 | `flux_dop853`。 |
| `b5-ftf-gaussian-train` | 沿用 B2 的 24 態、DC bias、浴與初態。單點 512 ns，F2 在同一包絡內播放四個 Gaussian，中心為 64／192／320／448 ns，σ24 ns，取樣間距 4 ns。以 DC 0→1 為準，耦合 0.15 MHz，零失諧，起始相位為 0。 | `shaped_sambe`。 |
| `b5-ftf-short-gaussians` | 沿用同一 F2 載波，耦合降至 0.075 MHz，三點各 512 ns。每點在 256 ns 處播放一個短 Gaussian，σ4／5／6 ns，相位依序為 0／2.39996322／4.79992644 rad。以 1 ns 間距取樣 ±24 ns，兩側線性收至 shot 端點的零振幅，用同一段保留前後的浴演化。三點共用一個 gain band。 | `period_table`。 |
| `b4-ftf-long-gaussian` | 沿用 B2 的 24 態、DC bias、浴與 4–6 相干初態。單段 512 ns，F2 播放以 256 ns 為中心的 Gaussian，σ128 ns、33 個取樣點。以 DC 0→1 為準，耦合 0.05 MHz，零失諧，起始相位 0.7 rad。 | `single_tone_gate`。 |
| `b4-ftf-same-port-tones` | 沿用同一 B2 模型與初態。單段 512 ns，在同一 F2 port 播放兩個恆幅 tone。以 DC 0→1 為準，耦合 0.05／0.005 MHz，失諧 0／+50 MHz，起始相位 0.7／1.2 rad。 | `common_frame`。 |

兩列連續 flux 場景各一段。Coupler 波形用三次 smoothstep 的九個等距取樣點，點間線性插值。浴固定在 DC schedule level；共同跳躍 4→1 和 6→3 可將初態的 4–6 相干轉移至 1–3。

兩個 B2 列保留 4→1 與 6→3 同浴躍遷，覆蓋相干轉移。包絡與 tone 數同時改變，不作單因子對照。

兩個 B5 列沿用同浴分組。`9edd60cfe` 的 Gaussian train 有 1 段 `shaped_sambe` 通過 guard，short Gaussians 有 3 段 `period_table` 通過 guard。末態差分別為 7.74645e-4 與 1.00280e-4。前後用同 VM、同參考解，見[成形驅動相干轉移量測](../../../lib/zcu_tools/simulators/README.md#shaped-drive-coherence-transfer-measurements)。兩列各自只宣告上述見證族的預期路由。固定族整表只替這兩列送宣告的族；工具會拒絕未宣告的實際路由。

**缺口。** 單體長序列未覆蓋 100／200-gate 尾端，FTF 未覆蓋深序列、配對比例與 cache 攤提。少數選定耦合和雙側失諧不構成 gain 或 detuning 掃描。讀出轉移及 ADC 取樣不在演化庫。

## Family 優勢場景

優勢比較沿用原始場景或追加新列，不改原始基線的 pin 與量表。預設選取以 `PARETO_DEFAULT_NAMES` 為準。這 10 族中，3 族沿用原始列，7 族有新增預設列。

各列的補量只計 `first_evolve` 的 `routing.evolve`，每個樣本重建 Engine 與空 history。CPU／wall 比較各組的實測中位耗時，不跨 VM 比較。各補量中的 A/A 是同版、同 VM 各 5 次的最大配對差。末態差是全列末態 density 對獨立參考解的最大絕對差。

`feature_single_shaped_long` 和 `feature_period_table_band_reuse` 的模型都沒有同浴群組。`f93ee5bfc` 之後的固定步長修正只改同浴轉移的估計，這兩列保留 `f93ee5bfc` 的同 VM 量測。

- `shaped_sambe` 沿用 `feature_single_shaped_long`，單點 52 段 Gaussian。
  [原始基線](summaries/feature_single_shaped_long.md)（`9265320aa`，該列的 `first_evolve` 中位）比合格對手 `dop853` 快 559.8× CPU、559.7× wall。
  同列補量（`8f9b044b5`）的 A/A 最大差都是 2.6%。預設每次的 52 段全走 `shaped_sambe`。`dop853` 超過單次 300 s 限時，沒有補量速度比。
  共用浴遷移後以 `00b9b8202` → `f93ee5bfc` 同 VM 重量。`shaped_sambe` 的 `first_evolve` CPU／牆鐘中位從 0.3334／0.3334 s 變為 0.3326／0.3327 s，末態差仍為 1.10e-4。A/A 最大差為 0.15%／0.16%。`dop853` 合格，CPU／牆鐘中位為 189.325／189.438 s。預設仍全走 `shaped_sambe`。
- `period_table` 的預設庫列為 `feature_period_table_band_reuse`。Integer 的 0→3 零失諧載波為 7.241842 GHz。96 點各一段 16 ns Gaussian，耦合由 0.50 降至 0.43 MHz，循環 8 種 σ 並改變 shot 原點相位。各點在同一次 acquire 共用同一 gain band 的周期表。
  該列補量（`8f9b044b5`）的 CPU／wall 中位為 1.690／1.691 s，固定 `shaped_sambe` 為 2.862／2.863 s，走 `shaped_sambe` 的預設選路為 2.714／2.716 s。A/A 最大差 0.66%／0.65%，`period_table` 末態差為 7.74e-7。
  固定 `dop853` 合格且更慢，`single_tone_gate` 未過 guard。舊量測保留當時的候選與結果。
  共用浴遷移後以 `00b9b8202` → `f93ee5bfc` 同 VM 重量。`period_table` 的 `first_evolve` CPU／牆鐘中位從 1.102／1.105 s 變為 1.190／1.199 s，末態差仍為 7.74e-7。A/A 最大差為 3.85%／3.97%。同 VM 最快的合格對手 `dop853` 為 2.406／2.430 s，固定 `shaped_sambe` 與走 `shaped_sambe` 的預設選路均較慢。
- `floquet_period` 沿用 `feature_single_plateau_long`，單點 52 段恆幅 gate。
  該列補量（`fa3642a24`）比最快合格對手 `single_tone_rwa` 快 1.72×／1.72×。預設每次的 52 段全走 `single_tone_rwa`，固定 `floquet_period` 比它快 1.82×／1.82×。A/A 最大差為 4.99%／5.25%，`floquet_period` 末態差為 8.71e-7。
  固定 `t6` 合格且更慢，`dyson` 未過 guard。以上是遷移前的歷史比較。
  [B6 初次遷移的歷史證據](b6-floquet-period-evidence.json)用 `15f1ba46a` → `cd997a1d3` 在同一台 Colab CPU High-RAM VM 重量。`first_evolve` 的 CPU／wall 中位為 0.04946／0.04949 → 0.05103／0.05103 s，末態最大元素差仍為 8.71e-7。候選比最快合格對手 `single_tone_rwa`（0.08949／0.08952 s）少 42.98%／43.00%，超過這兩族最大的 A/A 波動 6.08%／6.16%。
  候選也勝過固定 `t6` 和 52 段都走 `single_tone_rwa` 的預設選路，仍保有此列優勢。`dyson` 兩版均有 52 段未過精度 guard，不列入比價。B2c 的固定族與預設都仍走 `floquet_period`，末態差由 5.686e-3 降到 4.669e-8。
  其餘 21 列的預設選路與末態誤差都未變。`feature_single_slow_constant` 的 `slow_envelope` 原本就超標（2.966e-3），其餘 20 列均達標。這份證據不更新歷史 pin。最終候選 `5463f863` 用同一 21 態無群組場景，在同 VM 對 `cf530b7df` 重量。整列末態差仍為 8.709e-7，CPU／wall 多 0.15%／0.14%，小於 A/A 的 2.48%／2.54%。原優勢由未變的標量路徑與對手延續，不把兩台 VM 的秒數混作新比價。[最終數據](b6-floquet-verification.json)也保留 B2c 的同浴重驗，候選末態差為 4.669e-8。
- `common_frame` 的預設庫列為 `feature_common_frame_same_port`。Integer 單點，在同一 charge port 播放兩個 32 ns 恆幅 0→1 tone。耦合為 0.50／0.05 MHz，失諧為 0／+50 MHz，兩個 shot 原點相位皆為零。
  該列補量（`7ee3e1074`）的 CPU／wall 中位為 0.0205／0.0205 s，比唯一合格對手 `dop853` 快 4.68×／4.68×。A/A 最大差為 11.90%／11.97%，末態差為 1.19e-5。
  預設也走 `common_frame`。`floquet` 超過單次 300 s 限時。
- `multitone_gate` 的預設庫列為 `feature_multitone_gate_phase_reuse`。Integer 在兩個 port 播放同起迄的 24 ns Gaussian，σ6 ns、33 knots。兩音以 0→1 為準，耦合各 2.5 MHz，失諧為 0／+50 MHz。192 點只改 shot 原點相位，共用一個 phase grid。
  該列補量（`62004adff`）的 CPU／wall 中位為 10.119／10.120 s，比唯一合格對手 `dop853` 快 1.737×／1.737×。A/A 最大差為 1.14%／1.14%，末態差為 1.44e-4。預設也走 `multitone_gate`。
- `single_tone_gate` 的預設庫列為 `feature_single_tone_gate_long_reuse`。Integer 的 96 點共用同一段 384 ns Gaussian，σ96 ns、33 knots。0→1 零失諧，耦合 0.5 MHz，只改 shot 原點相位。
  該列補量（`fee1b04b1`）的 CPU／wall 中位為 0.0520／0.0522 s，比最快合格對手 `shaped_sambe` 快 13.501×／13.473×，比 `period_table` 快 60.493×／60.389×。A/A 最大差為 12.49%／12.85%，末態差為 1.40e-4。
  `dop853` 也合格且較慢。預設也走 `single_tone_gate`。

共用 secular bath 遷移後，同一台 Colab CPU High-RAM（`b4advantage-f3cdd4e843de`）比較 `76189de14` 與 `d64835254`。三族都合格，預設仍走各自的族。下表列 `first_evolve` 的 CPU／wall 中位，以及同台最快的合格對手。兩版的末態差在每列相同。

這三列都是無同浴群組的 Integer 模型。後續 `b834e6db1` 只改保留轉移時的單音拆分與共同載波步長，不改這三列的路徑或計價，因此沿用下表。

| 族 | 遷移前 CPU／wall（s） | 遷移後 CPU／wall（s） | 末態最大差 | 最快合格對手 | CPU／wall 速度比 | A/A CPU／wall 最大差 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `common_frame` | 0.01864／0.01864 | 0.01959／0.01960 | 1.19e-5 | `dop853` | 4.781／4.783 | 1.20%／1.20% |
| `multitone_gate` | 10.189／10.192 | 10.161／10.162 | 1.44e-4 | `dop853` | 1.726／1.726 | 0.87%／0.89% |
| `single_tone_gate` | 0.05098／0.05098 | 0.05081／0.05081 | 1.40e-4 | `shaped_sambe` | 13.866／13.870 | 0.014%／0.059% |

其餘家族的優勢列：

- `single_tone_rwa` 沿用 `feature_single_plateau_biased`，兩點各有兩段恆幅 gate。
  該列補量（`48bb8cf84`）的 CPU／wall 中位為 0.01118／0.01128 s，比最快合格對手 `floquet_period` 快 13.47×／13.38×，比 `t6` 快 96.95×／96.18×。A/A 最大差為 4.01%／4.01%，末態差為 3.64e-5。
  預設每次的 4 段全走 `single_tone_rwa`。`dyson` 未過 guard。
- `multitone_rwa` 的預設庫列為 `feature_multitone_rwa_integer_long_pair`。Integer 單點，在兩個 charge port 各播一段同起迄的 512 ns 恆幅 0→1 tone。耦合為 0.15／0.015 MHz，失諧為 0／+50 MHz，shot 原點相位皆為零。
  該列補量（`4e9d285ee`）的 CPU／wall 中位為 0.02007／0.02007 s，比 `common_frame` 快 4.718×／4.718×，比 `dop853` 快 82.42×／82.46×。A/A 最大差為 3.60%／3.64%，末態差為 1.32e-6。
  預設也走 `multitone_rwa`。`floquet` 超過單次 300 s 限時。
  另一列 `feature_multitone_rwa_ftf_gaussian_scan` 是 FTF 的 24 點 100 ns 雙 Gaussian。這列的補量（`48bb8cf84`）比固定 `dop853` 慢 1.40×／1.40×，只留 index。

- `dyson` 的預設庫列為 `feature_dyson_ftf_low_power_spectrum`，對應 `twotone/power_dep` 的 F1 低功率光譜。FTF 32 態，兩檔耦合 3.5／7.0 kHz，各掃 101 個頻點，失諧 ±0.75 MHz。202 點都用 1 µs 恆幅探針，共用 DC Gibbs 初態與一份 Dyson 路徑表。
  量測 commit 為 `fad9ed625`。整列 `first_evolve` 的 CPU／wall 中位為 3.8763／3.8861 s，比最快合格對手 `floquet_period` 快 2.229×／2.227×。A/A 最大差為 3.082%／3.283%，末態差為 5.4813e-6。預設 202 點全走 `dyson`，只作對照。
- `floquet` 的預設庫列為 `feature_floquet_integer_stark_plateau`，對應 AC Stark 光譜。Integer 20 態，兩音同走 charge port，同起迄恆幅 1 µs，不含 ramp。Stokes 耦合 5.063 MHz，比 2↔3 裸線低 100 MHz，將 0→3 線下移 0.3 MHz。probe 耦合 0.2075 kHz，32 點掃移位後的 0→3 線 ±5 MHz，共用一個 Stark frame。
  歷史入庫比較在 `bdd9b77ec`：整列 `first_evolve` CPU／wall 中位 22.289／22.300 s，比唯一合格對手 `dop853` 快 5.041×／5.040×；A/A 最大差 2.019%／2.010%，末態差 1.24e-6。預設 32 點全走 `floquet`。固定 `common_frame` 未過 guard；歷史的強制演化不計入合格比價。遷移後結果見[雙音重驗](#雙音-floquet-重驗)。

### 雙音 Floquet 重驗

[B6 最終數據](b6-floquet-verification.json)比較 `08fd431a` 與 `5463f863`。Integer 20 態、32 點的 1 µs 平頂，固定 `floquet` 的整列 `first_evolve` 中位由 CPU／wall 34.132／34.161 s 降至 33.551／33.569 s。候選末態最大元素差 1.24445e-6，低於 2e-3。唯一合格對手 `dop853` 在候選版花 201.059／201.926 s；`floquet` 少用 83.31% CPU、83.38% wall，差距超過 10% 和同版 A/A 的 0.262%／0.273%。`common_frame` 在兩版都因精度 guard 拒絕全部 32 點，未逾時。

固定族的計時只取原 Colab CPU High-RAM VM。另一台 VM 接續兩版的預設選路，兩版各 32/32 點走 `floquet`。接續的秒數不參與比價。

同一對版本另在一台 Colab CPU High-RAM VM 重驗 J1 `feature_integer_constant_pair`。固定 `floquet` 的 guard 在每版都拒絕兩列，每列是 128 ns 的恆幅雙音。每版都記到一次進入 `periodic_k0`，沒有返回紀錄。兩版的 `routing.evolve` 都達單次 300 s 上限，沒有末態可比，不計為精度通過。

### 單音完整 Run

[B6 最終比較](b6-floquet-verification.json)重播完整的 FTF `twotone/freq` 301 點輸入。所有相位在一台 Colab CPU High-RAM VM 上跑，每相位量同程序第二次 Run，不含 Numba 編譯和磁碟快取載入。各相位均完成一次 acquire，自然選路包含 561 段 `floquet_period`，沒有雙音 `floquet`。

| 相位 | 版本 | Wall (s) | Core (s) | Wall (ms/點) | Core (ms/點) |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | `08fd431a` | 2.878 | 2.584 | 9.562 | 8.585 |
| A2 | `08fd431a` | 2.824 | 2.523 | 9.381 | 8.382 |
| 改前 A | `08fd431a` | 2.777 | 2.491 | 9.227 | 8.276 |
| 播放優化前 | `cf530b7df` | 7.087 | 6.798 | 23.545 | 22.584 |
| 候選 B | `5463f863` | 4.451 | 4.140 | 14.788 | 13.754 |

同版 A/A 為 1.019× wall、1.024× core。候選為改前 1.603× wall、1.662× core，低於 2× 成本關，未達 1.2× 目標。剩餘單音耗時另做優化，不改其他場景的門檻。[歷史 2.372× wall 證據](b6-floquet-period-evidence.json)是 `15f1ba46a` → `cd997a1d3` 的播放優化前比較，不是最終成本。

### 雙音完整 Run 覆蓋

目前可重播的場景未確認有自然走雙音 `floquet` 的完整 Run。雙音的同程序第二次 Run 沒有前後秒數，也沒有同版 A/A；不判雙音成本關。1 µs 平頂與 J1 都是 `routing.evolve` 場景，301 點 `twotone/freq` 只確認單音覆蓋。

[縮小路由探測](b6-floquet-verification.json)用 `08fd431a`、`5463f863` 重播真實 FTF `twotone/ac_stark` Controller Run，只把 Stark gain 與探針頻率縮為 3×3 點。兩版各完成 3 次 acquire，各執行 90 段 `floquet_period` 與 90 段 `t4`，沒有雙音 `floquet`。先前的配置 HTTP 503 與 150 s 參數被 CLI 拒絕都未執行 Controller Run，不算路由證據。

歷史 FTF census（`191467b67`）的 91 列中有 58 列完成。可讀的 76 份路由 journal 與另查的 22 份歷史 journal 都未記到雙音 `floquet`。逾時或缺輸入的列不能證明未使用該族。查到的 STIRAP 和 dual-tone reset 候選缺少可重播的校準輸入，沒有用合成場景補作完整 Run。

### Dyson 的其他候選

先前的三個 `dyson` 候選都通過 guard 與完整末態檢查，預設選路也都走 `dyson`。固定對手更快，所以這三列留在 index，不進預設集合。下表是各列同版、同 VM 的 `first_evolve` 中位耗時之比。

| 候選 | 恆幅 tone 座標 | 完整末態最大差 (`dyson`／對手) | `dyson` 比最快合格對手慢（CPU／wall） |
| --- | --- | --- | --- |
| `feature_dyson_detuning_sweep`（`48bb8cf84`） | Single 96 點；每點 32 ns、耦合 0.15 MHz、失諧 +25 至 +75 MHz | 8.00e-7／9.78e-6 | `single_tone_rwa`：2.98×／2.98× |
| `feature_dyson_ftf_phase_sweep`（`4e9d285ee`） | FTF 24 相位點；每點 8 ns、耦合 0.15 MHz、零失諧 | 3.89e-8／7.48e-8 | `floquet_period`：50.14×／50.22× |
| `feature_dyson_ftf_detuned_plateau`（`2625fc14e`） | FTF 單點；32 ns、耦合 0.50 MHz、失諧 −25 MHz | 1.64e-5／3.72e-7 | `floquet_period`：約 138×／138× |

兩列 FTF 的固定 `single_tone_rwa` 未過 guard，`floquet_period` 與 `t6` 仍合格且更快。

### Floquet 的其他候選

`floquet` 另有兩個較短的 Integer 20 態 Stark 掃頻候選。兩列都合格，但都慢於 `dop853`，所以只留在 index，不進預設集合。兩音同走 charge port。Stokes 比 2↔3 裸線低 100 MHz，探針掃 0↔3 附近。每列共用一個 Stark frame，所有點都走 modal Dyson。
量測使用加入狀態上界前的 guard，當時的 k=0 omission 上界限制平頂長度。兩列都取各自限時的 98%，向下捨到 1 ps。

兩列的量測 commit 為 `252f720aa`。表中耗時是各列完整 `first_evolve` 的 CPU／wall 中位秒數。耗時與末態差均依 `floquet`、`common_frame`、`dop853` 的順序列出。

| 候選 | 平頂 ns × 點數 | 耦合 MHz（Stokes／探針） | CPU／wall 中位秒數 | 末態差 | A/A CPU／wall |
| --- | ---: | ---: | --- | --- | ---: |
| `feature_floquet_integer_stark_short` | 5.644 × 96 | 0.04／0.002 | 39.437／39.449；3.694／3.695；0.929／0.929 | 2.43e-8；2.02e-7；6.69e-6 | 1.60%／1.62% |
| `feature_floquet_integer_stark_long` | 192.804 × 32 | 0.0012／0.0001 | 14.261／14.267；21.061／21.066；2.696／2.697 | 1.47e-10；3.52e-8；5.67e-5 | 0.88%／0.87% |

短列的 `floquet` 比最快合格對手 `dop853` 慢 42.45× CPU、42.46× wall。長列的 `floquet` 比 `common_frame` 快 1.477×／1.477×，仍比 `dop853` 慢 5.29×／5.29×。短列的預設全走 `dop853`，長列的預設全走 `floquet`。

#### 1 µs 平頂試測

試測以 `873eec32a` 為基礎，只在量測腳本內繞過 `floquet` 的 k=0 omission 與 convergence 放行檢查。Integer 兩音同走 charge port，由 DC Gibbs 初態出發。各組固定 Stokes 比 2↔3 裸線低 100 MHz，各取 32 個探針點掃受 Stark 位移的 0↔3 線 ±5 MHz。只量 1 µs 平頂，不含 ramp。

四組 `floquet` 的完整末態差都低於 2e-3。它在每組都比兩個合格的固定對手快，速度差超過 10% 和同 VM A/A。`common_frame` 的現行精度 guard 原本拒絕所有點，此處以固定族執行後的末態差判定合格。表中倍數為各對手與 `floquet` 的 `first_evolve` 中位耗時之比。

| Integer 組別 | 耦合（Stokes MHz／探針 kHz） | 比 `common_frame` 快（CPU／wall） | 比 `dop853` 快（CPU／wall） | A/A CPU／wall | `floquet` 末態差 | k=0 omission 上界 | k=0 上界和 ÷ 末態差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 態低 | 5.0630／0.20752 | 18.97×／18.96× | 13.30×／13.29× | 6.83%／6.83% | 1.24e-6 | 7.629 | 6.13e6× |
| 20 態中 | 9.3032／0.20773 | 18.95×／18.94× | 15.07×／15.06× | 1.59%／1.57% | 3.97e-6 | 14.463 | 3.64e6× |
| 20 態高 | 16.4224／0.20818 | 18.96×／18.96× | 16.99×／16.99× | 0.63%／0.60% | 3.71e-5 | 26.558 | 7.16e5× |
| 10 態中 | 9.4779／0.36770 | 128.80×／128.80× | 111.55×／111.54× | 2.99%／2.98% | 4.19e-6 | 7.737 | 1.85e6× |

四組都通過 k=0 convergence 檢查，但每個點都因 omission 超過 3.33e-4 而無法通過加入狀態上界前的 guard。這四組實差不能取代保證上界，也不是加入狀態上界後的量測。「20 態低」的座標取整後成為[預設庫列](#family-優勢場景)，其他三組與原始工作檔未入庫。

#### 早期候選

`floquet` 在 `fa3642a24` 試了三組 Integer 20 態雙 port 恆幅雙音。兩音皆以 0→1 為參照，每組 11 點共用 Stark frame，探針失諧掃 +490 至 +498 MHz。

| 耦合 MHz（Stark／探針） | Stark 失諧 MHz | 每段 ns | 未過 checked admission |
| --- | ---: | ---: | ---: |
| 0.15／0.001 | 0 | 32 | 11/11 |
| 0.15／0.001 | 0 | 8 | 11/11 |
| 0.015／0.001 | +250 | 128 | 11/11 |

固定 `multitone_rwa`、`common_frame`、`dop853` 的 inspection 均選中每組 11 點，預設均走 `multitone_rwa`。三組沒有凍結或演化，沒有末態誤差或演化耗時，也沒有新增庫列。既有 [J1：`feature_integer_constant_pair`](summaries/feature_integer_constant_pair.md) 在 `9265320aa` 的 `first_evolve` 中，`floquet` 超過 300 s，未取得末態；`dop853` 完整末態差為 4.79e-6，CPU／wall 中位為 8.454／8.456 s。J1 逾時和本次 guard 拒絕是不同結果。

## 歷史場景

下列既有 pin 保留在清單作歷史證據，不在預設庫內。既有摘要按原樣保存，見[歷史量表](../../README.md#historical-tables)。
- 常數雙 tone 價格控制：`mtrwa_c2b_l16_128`、`mtrwa_c2b_l20_128`、`mtrwa_c2b_l16_512` 是 INTEGER_MODEL 的 leading energy-basis projection。Pump/Stokes 頻率為 E10+0.5/0.01 GHz，DAC 量化前 gain 為 0.02/1e-4。它們各有一個同起同止的支援區間，沒有 frontend gap 或 readout lead。
- `mtrwa_star_*` 用固定 M=16 的 synthetic 三能階 blocks。Base 有 2 個 active blocks、gain 0.16、restored detuning 0.08 GHz、duration 128 ns。每個 low/high 只改 action、retained dimension、restored bandwidth 或 duration 之一；其餘參數保持 base。九列的實際 retained D 為 22/28/40，restored B_eff 為 0.075/0.08/0.1 GHz，duration 為 32/128/512 ns。模型不是日常 FTF 輸入的替身。
- `mtrwa_star_n20`、`mtrwa_star_n100` 接續相同 base support，以 neutral boundaries 保留 20/100 個段。每段保留全域相位。RWA prepare key 含 absolute start，因此這些段不宣稱共用同一個 prepare key。
- 完整 F/L/I/N：`carrier_sweep`、`length_sweep`、`idle_sweep`、`gate_sequence`，各 24 點、21 能階。保留編譯後的 gaps、readout lead、point order、控制相位和 companion 宣告。
- 其餘完整 real 場景包含 gain scan、joint simultaneous drive、constant/shaped tone overlap，以及 biased、long、random gate 序列。它們不是四組 F/L/I/N 的替代品。
- 單段 kernel：`kernel_single_constant`、`kernel_single_sampled`、`kernel_multitone_sampled`，各 4 點、21 能階。它們使用公開 `SingleFluxoniumModel`，每個點只有一個同時支援區間，不從完整序列裁切。
- FTF gate：`multitone_gate_{gaussian,sampled,drag,flat_top}_n{1,21,100}` 共 12 個重複段場景。另有 `multitone_depth500_{gaussian,sampled}_{min_pairs,max_pairs}` 共 4 個序列場景。每個場景各 1 點、32 能階，沿固定 FTF 模型的 Gibbs 初態與 baths。完整配方與校準來源在 gate producer 原地。16 列已進 real index，共用快取保存數值，尚不代表參考解或整序列速度驗收完成。

Kernel 模型為 EJ/EC/EL = 4/1/1 GHz、DC flux = 0.5 Φ₀、cutoff 40、temperature 0.03 K，關閉 loss。
四個 gain 是 0.01、0.04、0.07、0.1，support 為 100 ns，charge coefficient 為 0.1 GHz/gain。
Sampled envelope 使用 9 個 Gaussian knots、sigma 20 ns。
Multitone 在同一個 port 加上 1.25 倍 DC E1−E0 的第二個 carrier。

## 數值與容器契約

`simulate.evolution.read_frozen_index(path)` 讀回有序 `FrozenIndexEntry`。
`read_scene_records(cache, entries)` 依清單讀取單筆檔，核對 version、name 與完整三個 hash。
單筆檔沿用 `write_frozen_manifest`／`read_frozen_manifest`，只容納一個 `FrozenRecord`。
`write_scene_record` 與 `write_frozen_index` 用同目錄暫存檔加 replace 原子發布。
`read_physical_input(record.physical)` 建立 caller-owned source 和 batch，使用完畢要關閉 source。
Codec 用 canonical JSON 和 stdlib gzip，mtime 固定為 0，不寫檔名。
同輸入寫到不同路徑仍得到相同 bytes。
未壓縮的舊容器不入庫。

`physical_sha256` 包含 model identity namespace。
`oracle_sha256` 只排除該 namespace。
`reference_key` 另加入既有兩組 tolerance、version 1 與 convergence limit 2e-6，不加入 solver identity。
完整 API 見 [evolution README](../../../lib/zcu_tools/simulate/evolution/README.md#frozen-numeric-inputs-and-references)。

場景 reason、expected families、companions、routes 與 provenance 放在 `record.metadata`，只有 tools 解讀。
原有 real 場景的業務 `metadata` 欄位仍位於這個 opaque object 內，沒有展平或刪除。
Tests 側 producer 只讀 record name 和 physical。呼叫端以 `--converged` 指定 synthetic index，以 `--interaction` 指定 real index，另傳顯式 `--scene-cache`。
Prepare 重建並比對清單，hash 不符就停。只有明確 `--update-index` 會在所有選定建構成功後改所選列。
已在 inventory 宣告、兩份清單皆無的新名稱，用 `--update-index --scenario NEW` 建構，寫入 payload 後才加到該 category 清單尾端。
發布新庫時，將 producer 的 `--scene-cache` 明指本目錄內 `scenes/v1-physical-v3` 的絕對路徑；producer 無旗標仍寫本機快取。
既有列更新保留其他列與順序。完整 prepare 仍嚴格核對名稱集合，不同步新增或刪列。
Tests reference producer 的 `--scenario NAME` 在明確清單中要求恰好一列，選取後才讀 payload 與求解。
刪列或換組須明確編輯 tracked builder 與清單，不從名稱缺失自動推導。
新庫以空目錄逐列重建並比對入庫 pin。歷史列未以此流程重驗，不宣稱可逐位元重產。
它不讀 metadata、不靠名稱清單選 solver，也不在失敗後換 solver。
參考解準備與 cache-only 讀取的分工見 [tests README](../../../tests/README.md#evolution-精度矩陣) 與 [ADR-0096](../../../docs/adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

`feature_single_shaped_long`、`feature_single_shaped_phase_order` 與 `feature_period_table_band_reuse` 的入庫 pin 保留刪除 `gate_cache` 前的 `expected_families` 與 `expected_routes`。
用空目錄做 cold check 時，這三列的 `physical_sha256` 與 `oracle_sha256` 仍相同，但 `metadata_sha256` 不符，producer 會報 `scene hash mismatch`。
預設 Pareto 直接讀入庫 pin，且只量 `ALL_FAMILIES` 列出的 family，不受舊 metadata 影響。
`manifest_sha256` 包含 metadata digest，現在重發會讓這三列的結果無法和[既有 187 格基線](../../README.md#library-baseline)比較。
下次這些列需要新 pin 時，再連同更新後的 metadata 一併重發。

Native thread 設定會改模型的最後幾位浮點，因此改 physical hash 與 reference key。快取遺失且重建不能逐位元重現時，只能明確 `--update-index`，並重算受影響的參考解。
