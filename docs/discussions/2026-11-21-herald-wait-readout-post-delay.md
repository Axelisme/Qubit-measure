---
date: 2026-11-21
status: active
superseded_by: null
related:
  - zcu_lab/v2/two_qubit/guide.md
  - zcu_lab/v2/two_qubit/rb_heralded/guide.md
  - zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md
  - zcu_lab/v2/mux/onetone/guide.md
  - lib/zcu_tools/program/v2/modules/herald.py
  - docs/adr/0093-acquisition-reduction-and-masks.md
  - docs/adr/0083-program-macros-and-timelines.md
  - docs/discussions/2026-11-20-herald-reset-shot-masks.md
  - docs/discussions/2026-10-30-readout-optimization-metrics.md
  - docs/discussions/2026-11-21-readout-timing-defaults.md
basis:
  - "repo@666eb48ac：調查時的 main"
  - "FTF conditional phase 與 joint readout 的模擬紀錄、離線編譯與調查報告未入庫，必要數字與判讀寫在正文"
---

# Herald 後的等待由 readout 的 post_delay 擁有

## 結論

2026-11-21，designer 依使用者授權代裁，herald 後沿用 readout 的 `post_delay`，讓腔在第一個 drive 前放空。Herald 和終端讀出共用同一份設定，當次只改指南，不改程式、cfg 或 schema。使用者同日在[表單初值裁決](2026-11-21-mux-readout-post-delay-seed.md)追認共用欄位的做法，另讓 Mux Open／Reset 從光子衰減時間估初值，不再一律從 0 µs 起步。

## 為什麼先檢查 herald 後的等待

當時新 mux module 的 `post_delay` 是 0 µs，沒有實驗校準它。FTF 的低 SNR 案例中，Round 13 的 conditional phase 掃描耗時 1142 s，沒有找到 π 交點。當時的 guide 沒說要等腔放空，操作者無法從指南判斷要先加等待還是重掃 CZ。

Round 14 不打 CZ。先用 gg herald，再比較 F2 打 I 或名目 Xπ 的終端 e 分類比例：

| 等待 | I | 名目 Xπ |
| ---: | ---: | ---: |
| 0 µs | 6.01% | 11.56% |
| 2 µs | 4.71% | 92.90% |

這些比例沒有扣除 I 基線。Round 16 用 2 µs 重掃 Round 13 的掃描窗，找到唯一 π 交點。沒有掃過中間的等待，不能定出最短或最佳值。

離線編譯中，等待為 0 µs 時，ADC 視窗從 1.16955 到 4.16434 µs，generator 在 4.16667 µs 結束，這時 F2 的 Xπ 開始。ADC 視窗和 Xπ 沒有重疊。[ADR-0083 的 timeline 規則](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)讓等待從 generator 結束算起，不由 ADC 視窗延長作者的時間線。

調查懷疑 Xπ 打進殘留腔場。FTF 在同一 shot 內保留腔場，殘留光子可造成 Stark shift 和退相干，讓固定頻率的 Xπ 轉不到位。當時沒有直接量到失諧。R2 半高全寬約 1.1 至 1.21 MHz，以 `1 / (π · FWHM)` 算場衰減時間約為 0.26 至 0.29 µs，2 µs 約為七倍。Herald 和 terminal 都加了等待；FTF 的下一個 shot 從真空獨立初始化，terminal 後的等待不會改變已取的 IQ，也不會把狀態帶進下一個 shot。這不能用來判斷實機。

## 為什麼不加欄位

維持現狀不用維護新規則，卻可能讓操作者做完整次掃描才發現 Xπ 幾乎不翻轉。在既有 `post_delay` 之外再插入 `post_herald_wait`，可以分開控制兩次等待，但當時沒有證據需要分開，兩段等待如何疊加還要另行解釋，也要改 11 個實驗的 schema 並提升 major 版本。若新欄位預設仍為 0，原問題還在。讓 herald 用另一份 readout 則會改變[共用 readout 契約](../adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)，還要另管兩次讀出的 classifier 和 ADC 是否一致；一旦分歧，herald 的篩選條件也會改變。

2026-11-19，使用者在[herald reset 的討論](2026-11-20-herald-reset-shot-masks.md)已指出 readout 有 `post_delay`。等多久取決於讀出條件，例如線寬與功率，並非 herald 專屬。當時的 chain power guide（`zcu_lab/v2/twotone/ro_optimize/chain_power/guide.md`，basis commit 的檔案，現已刪除）也用它控制相鄰讀出間的光子衰減。[Readout power 的 wait](../../zcu_lab/v2/twotone/ro_optimize/power/guide.md)則是第一個 readout 到中間 π pulse 的實驗參數，操作者可設定不同的 wait 做比較，不需要因此給 herald 增加一個欄位。

當時的做法是讓 guide 寫出需求、等待不足的症狀與驗證方式，沿用 11-20 對 T2 指南的裁決：說明掃描需要幾點、什麼範圍、為何需要，以及不足時圖上怎麼看。初值仍應由測量者按需要調整。從幾倍場衰減時間試起，用 joint readout 比較 herald 後的名目 Xπ 在這個等待和更長等待下的終端 e 比例。這沿用[延長等待直到 π pulse 失準比例不再下降的想法](2026-10-30-readout-optimization-metrics.md)，沒有新增 mux 版的失準比例校準實驗。[Two-qubit guide](../../zcu_lab/v2/two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)說明這個操作；[heralded RB](../../zcu_lab/v2/two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)、[heralded conditional phase](../../zcu_lab/v2/two_qubit/conditional_phase_heralded/guide.md)和 [mux onetone](../../zcu_lab/v2/mux/onetone/guide.md)分別說明各入口的等待或讀出初值。

## 當時另留的問題

表單可以仿 one-tone 的 ring-up trigger，在新建 module 時從 κ 給初值，但 κ 可能缺少或不準，0／2 µs 的 FTF 比較不能決定通用倍數。選 herald 且等待為零時也可以只提示、不擋 Run；腔衰減夠快時零可能適用，此案尚需查表單是否能提供非阻擋提示。兩案各可與共用 `post_delay` 並用，但當時都沒有納入。本次也沒有量實機 terminal 後的等待是否影響下一個 shot。

調查基於 `666eb48ac`。FTF runs、離線編譯與調查工作檔未入庫。[同日的讀出時序初值](2026-11-21-readout-timing-defaults.md)記後來的 Mux 種子、缺線寬與原值保留規則。
