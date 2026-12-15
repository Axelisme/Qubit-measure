---
date: 2026-11-20
status: superseded
superseded_by: 2026-11-24-heralded-family.md
related:
  - docs/adr/0093-acquisition-reduction-and-masks.md
  - docs/discussions/2026-11-20-herald-reset-shot-masks.md
  - docs/discussions/2026-11-15-two-qubit-rb-simultaneous-gates.md
  - zcu_lab/v2/two_qubit/guide.md
basis:
  - "repo@c333da7d8：九個獨立 heralded 入口的分析與 mux herald reset"
  - "使用者 2026-11-20 裁決。數值核對腳本未入庫，計算條件與數字見正文。"
---

# 只為共用參數保留獨立 heralded 實驗（已取代）

## 結論

2026-11-20，使用者裁定九個獨立 heralded 入口只保留 `rb_heralded` 與 `conditional_phase_heralded`。其他七個只需在一般入口用 `reset/mux_herald` 留 gg，已刪入口的舊存檔不再載入。2026-11-24，[保留多類即可另開入口](2026-11-24-heralded-family.md)取代共用參數的門檻，沒有改 reset 只篩一類的規則。

## 用 gg 和 ee 估的是不是同一個量

一般 reset 可以在序列前只留 gg，九個獨立入口則還保存 81 類 herald × 終端聯合計數。使用者指出，有些分析關心單激發態的交換或從 gg、ee 開始時的保留性質，可以用兩組共同擬合提高可信度。對其他實驗，一般 reset 就足夠。只有準備誤差不改共用參數、只改兩組各自的振幅或偏移時，才保留獨立入口。

以下分析盤點使用 `c333da7d8`：

| 實驗 | gg 與 ee 在當時的分析 |
| --- | --- |
| `rb` | RB 模型下的衰減 `p` 相同，準備誤差只改各組的 `A`、`B`；未跑數值核對。 |
| `conditional_phase` | 寫回只用兩組不變的 π 交點，離開 π 時準備污染可改變擬合相位。 |
| `idle_zz` | 兩組都能擬合 ζ，但準備污染會拉動 ζ，低 ζ 影響尤其大。 |
| `joint_readout` | 兩組都有混淆矩陣，但矩陣量的是準備加讀取，包含 ee 額外的準備誤差。 |
| `chevron`、`constructive_phase`、`cz_amplitude` | 只用 gg 擬合。 |
| `conditional_spectroscopy` | 只用 gg 判讀校準。 |
| `local_z` | 各自擬合，只用 gg 寫回；ee 斜率還包含每個 gate 的 conditional phase。 |

因此，加入 Idle ZZ 會把被準備污染拉動的 ζ 當作共用參數；再加入 joint readout 則會把包含準備誤差的矩陣當作兩組等效。使用者選擇兩者都不加，並同意將保留條件寫入 ADR-0074。這改掉[同日原先保留九個入口的決定](2026-11-20-herald-reset-shot-masks.md)，先前沒有按分析是否用到條件資訊、兩組是否估同一個量逐一判斷。此案沒有改 reset 的放置、取數遮罩或 [RB 的並行排程](2026-11-15-two-qubit-rb-simultaneous-gates.md)。

## 對準備污染的數值核對

ε 是各組 herald 後到序列開始時已不在所選態的比例，來源包括 herald 誤判和等待中的 T1 衰減，ee 的 ε 較大。

理想 conditional phase gate 下，讓 ee 組的對比訊號 σ 反號並對調名目 spectator 分支，與 gg 組的 σ 最大差為 4×10⁻¹⁶。加入準備污染，π 交點仍不動，163° 已有偏差。因此核對不支持整條曲線等效。表中是相位誤差。

| 真實 conditional phase | ε = 2% | ε = 5% | ε = 10% |
| --- | ---: | ---: | ---: |
| 180° | 0.00° | 0.00° | 0.00° |
| 163° | −0.60° | −1.71° | −4.41° |

Idle ZZ 對每個實際 spectator 態用單一阻尼 cosine 擬合，延遲窗 0 至 10 µs、T2 為 20 µs。表中是擬合 ζ 與真實 ζ 的比值。

| 真實 ζ | ε = 2% | ε = 5% | ε = 10% |
| --- | ---: | ---: | ---: |
| 20 kHz | 0.968 | 0.918 | 0.831 |
| 50 kHz | 0.996 | 0.987 | 0.964 |
| 200 kHz | 1.003 | 1.008 | 1.017 |

數值腳本未入庫。這些是模型核對，沒有量實機的 ε、誤判率或 T1。若 conditional phase 日後由離開 π 的點寫回，要重新核對兩組能否共用參數。

## 後記

2026-11-23，[heralded conditional spectroscopy](2026-11-23-heralded-conditional-spectroscopy.md)先成為例外：它要看 probe 前四類實測初態的條件頻譜，不估共用參數。當時把舊原則與例外移到實驗清單。2026-11-24，使用者[採用獨立 heralded 家族](2026-11-24-heralded-family.md)，分析需要多類即可保留入口。準備污染的分析不變，新的 Idle ZZ 仍不用 spectator herald e 做主估計。[ADR-0093](../adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)收錄接替的規則，[two-qubit guide](../../zcu_lab/v2/two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)解釋怎樣選普通 reset 或獨立入口。
