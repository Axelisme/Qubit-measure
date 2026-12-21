---
date: 2026-11-20
status: active
superseded_by: null
related:
  - zcu_lab/v2/support/paired_rb_scheduling.py
  - zcu_lab/v2/support/paired_rb_sequence.py
  - zcu_lab/v2/two_qubit/rb/guide.md
  - zcu_lab/v2/two_qubit/rb_heralded/guide.md
  - docs/discussions/2026-11-15-two-qubit-rb-simultaneous-gates.md
  - docs/adr/0083-program-macros-and-timelines.md
basis:
  - "repo@95064aa80：2026-11-15 的並行排程，RBSequence 只提供攤平的 body"
  - "Magesan et al., Phys. Rev. Lett. 109, 080505 (2012)"
  - "使用者 2026-11-20 裁決；原始工作紀錄與驗收檔未入庫，必要原話、時長數據與結論寫在正文"
---

# Two-qubit RB 在 Clifford 邊界對齊兩條時間線

## 結論

2026-11-20，使用者裁定普通與 heralded two-qubit RB 的 reference、interleaved 兩組都在每個 Clifford 結束時對齊 F1、F2，recovery 之前也對齊。Clifford 內仍並行，CZ 仍在共同邊界開始，frame 與 reset 政策不變。Interleaved 組的時序不變，reference 組變長。

## Reference 組為何較短

使用者在看[板上掃 depth 的跳轉設計](2026-11-20-rb-depth-program.md)的示意碼時，注意到兩條時間線各自累計，可能跨 Clifford 重疊。[11-15 的改動](2026-11-15-two-qubit-rb-simultaneous-gates.md)讓每個 qubit 依自己的次序盡早開始，卻把 Clifford 攤平給 `emit_sequence`。例如 F1 上 Clifford k 最後一個 X90 可以和 F2 上 Clifford k+1 第一個 X90 同時播。

Interleaved 組每個 random Clifford 後都有 CZ，CZ 已會 join 兩條線。若維持舊排法，reference 較短，IRB 就會把對齊造成的額外閒置也算作 CZ 誤差。使用者採用兩組都 join 的建議，讓下一個 Clifford 從兩條線較晚的結尾開始，不移動 reference。這沿用 [ADR-0083 的 fork／join 規則](../adr/0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)，也符合 [Magesan 等人的 interleaved RB](https://doi.org/10.1103/PhysRevLett.109.080505)比較有無插入待測 gate 的目的。

## 離線結果與限制

在 FTF 模擬的編譯驗收中，reference 組改動前找到 3 個跨 Clifford 重疊的案例。其中一次下一塊在 tick 60840 開始，前一塊到 tick 64100 才結束。改動後沒有重疊。Interleaved 組每個 pulse 和讀出 trigger 的 tick 不變。普通 RB 在 FTF 上改動前後都跑完，`sums` 都是 float64，形狀為 `(4, 1, 2, 1, 3, 3)`，依序是 depth、seed、arm、round、兩個 qubit 各自的終端類別。

Reference 組以下用 seed 2。改動前、後欄是單一 shot body 的時長，含終端讀出，不含 relax delay；增量是兩者相差的時間，單位均為 µs。時長只在 FTF 的編譯結果上量過。

| Depth | 改動前 | 改動後 | 增量 |
| ---: | ---: | ---: | ---: |
| 0 | 0.655227 | 0.655227 | 0 |
| 1 | 1.024926 | 1.064453 | 0.039528 |
| 2 | 1.062128 | 1.103981 | 0.041853 |
| 4 | 1.399275 | 1.478330 | 0.079055 |

新舊錯誤率不能直接混比。舊資料也包含 11-15 至 11-20 採並行但未在 Clifford 邊界對齊的結果，例如 FTF 那次 CZ 量測的 IRB 4.1%。兩組的 Clifford 內仍有同時播放 X90 的串擾，不保證抵銷。編譯時長不能驗證硬體 fidelity。

## 依據

驗收工作檔未入庫。舊排程見 `95064aa80`；沿用它的只有共用 `emit_sequence`，本次修改同一處。落地時 `05cfbb255` 的 `RBSequence.body_blocks` 與 `clifford_blocks` 保存 Clifford 邊界；名稱後來移除。攤平的 `body`、`gates`、隨機抽樣與分解結果當時不變。[共用排程](../../zcu_lab/v2/support/paired_rb_scheduling.py)與[序列產生器](../../zcu_lab/v2/support/paired_rb_sequence.py)是查播放與分塊的入口。[普通 RB 指南](../../zcu_lab/v2/two_qubit/rb/guide.md)和 [heralded RB 指南](../../zcu_lab/v2/two_qubit/rb_heralded/guide.md)說明各自的播放順序；這次改動的新舊資料限制見上文。
