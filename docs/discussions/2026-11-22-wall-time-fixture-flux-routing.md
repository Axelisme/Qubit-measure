---
date: 2026-11-22
status: superseded
superseded_by: 2026-11-23-curated-wall-time-scenes.md
related:
  - 2026-11-21-simulator-core-time.md
  - 2026-11-21-wall-time-coverage.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0082-component-flux-frame.md
basis:
  repo_commit: 6602f8985376b94a1d5055cb703699bbd5c64c93
  dispatch_candidate_commit: 00a8c3f6adb328b035c68a8acf98fa5ceb8503eb
  external_sources: none
---

# 固定 FTF fixture 缺路由的十列（已取代）

## 結論

Designer 依 2026-11-21 的使用者授權代裁：當次保留工具的固定 FTF 場景，十個缺路由或校準的實驗仍走原 Open／Form。未派送就照錄實際欄位錯誤，不當成超標、達標或逾時。這只允許交付十個具名缺口，不算已量或豁免，也不表示接受完整量表。使用者沒有覆核接受這個例外，而在 11-22 先要求補標準預設並讓工具讀標準來源；另有同日覆核改要求工具自備一份，不再讀可變的日常設定。11-23 的[手選場景裁決](2026-11-23-curated-wall-time-scenes.md)最後採用更新後的工具自備設定與工作點，十列改驗 Form Ready 與 RunStarted，不要求慢列完成，也不是已量到完整耗時。

## 缺的是校準路由，不只是空 channel

當時在 `ftf-demo/initial` 量正常表單輸入。Fixture 有 local DC sources，但八列缺 Q1 快磁通線，兩列缺 MG12 共用 DC coil。空 generator 只能分配位置，不提供 generator 到 loop 的路由、Φ₀/gain、延遲、濾波。共用 coil 是另一條靜態路由；初始 bias 與各 loop 的校準會改工作點。

| 實驗 | 未量的原因 |
| --- | --- |
| `fastflux/distortion/acc_phase` | 缺 Q1 快磁通線。 |
| `fastflux/distortion/freq` | 缺 Q1 快磁通線，也缺 Q1 的 `kappa` 或有據頻窗。 |
| `fastflux/distortion/phase` | 缺 Q1 快磁通線。 |
| `fastflux/mist` | 缺 Q1 快磁通線；MIST 模型適用域也待澄清。 |
| `fastflux/t1` | 缺 Q1 快磁通線。 |
| `fastflux/twotone` | 缺 Q1 快磁通線，也缺 Q1 的 `kappa` 或有據頻窗。 |
| `twotone/reset/flux/gain` | 缺 Q1 快磁通線與固定 `flux_reset_length`。 |
| `twotone/reset/flux/length` | 缺 Q1 快磁通線與固定 `flux_reset_gain`。 |
| `mux/onetone_flux_global` | 缺 MG12 具名共用 DC coil 及 Q1／Q2 對該 coil 的校準。 |
| `mux/twotone_flux_global` | 缺同一 coil、Q1／Q2 校準，以及兩個 tone 的 `kappa`。 |

## 為什麼保留原 Open 與錯誤

原交付只允許有原因的上游輸出缺口（如需 Local Z 修正，但找不到可引用的上游量測紀錄）；這次另限十個具名例外。摘要逐列標「缺 fixture 路由／校準，未量」，與上游輸出、JPA 無模型及逾時分開。未派送時保留工具原寫的 `missing_defaults` 與欄位錯誤，不產生核心秒數或下界、不做逾時補量。若先標 `not_runnable`，會跳過 Open 並遮掉缺值；若加新狀態，會改 journal 和續跑契約，逐列摘要已足夠。

不使用 `6602f8985` 當時的 `zcu_lab/simulation_envs/FTF/low-snr.yaml` 的 F1/gen1 示意 `+0.02 Φ₀/gain`，因為會改波形與演化。另做示意診斷只量到示意輸入；別處 local source、coupler trim 或 six-fluxonium 的 coil 也不能代替本 fixture 中 MG12 到 Q1／Q2 的具名路由與校準。當時沒有同場景、可追溯的校準輸入；另開工作點雖可能補路由，仍須獨立驗收正常輸入，不能跟舊表當同一點。

## 當時的補量條件

要在同一場景取得可追溯的路由、單位、校準、工作點與正常輸入。增共用 DC source 還要核對是否改到同 point 其他實驗的 bias 或初值。須用新輸入雜湊開新批，不能續用舊批。[MIST guide](../../zcu_lab/v2/fastflux/mist/guide.md)與 [FTF flux pulse 契約](../../lib/zcu_tools/simulators/ftf/environment/README.md#flux-pulses)用於另核形狀和幅度的適用性；能排同時 microwave 和 flux，不等於近似已驗。具名裝置的校準見 [ADR-0082〈Component flux frame〉](../adr/0082-component-flux-frame.md)。

逐列診斷以 `6602f8985` 與 `00a8c3f6a` 為依據，原提問、調查、覆核與派送工作檔未入庫，短試跑或逐列診斷都不算十列的正式計時。前一版[全表的固定輸入](2026-11-21-wall-time-coverage.md)和[核心耗時的判定](2026-11-21-simulator-core-time.md)說明當時比較的邊界；現行量表的手選範圍看上述接替紀錄。
