---
date: 2026-11-15
status: active
superseded_by: null
related:
  - zcu_lab/v2/two_qubit/rb/core.py
  - zcu_lab/v2/two_qubit/rb_heralded/core.py
  - zcu_lab/v2/support/paired_rb_scheduling.py
  - zcu_lab/v2/two_qubit/rb/guide.md
  - zcu_lab/v2/two_qubit/rb_heralded/guide.md
  - docs/adr/0083-program-macros-and-timelines.md
  - docs/adr/0093-acquisition-reduction-and-masks.md
basis:
  - "repo@90c6b48cd91f96d7c3069e3d1ebdf63316e8b7f9：原有RB序列、兩版core與timeline契約"
  - "Magesan et al., Phys. Rev. Lett. 109, 080505 (2012)"
  - "Gambetta et al., Phys. Rev. Lett. 109, 240504 (2012)"
  - "使用者2026-11-15裁決；原始工作紀錄未入庫，必要原話與結論寫在正文"
---

# Two-qubit RB 的兩組都同時打單 qubit gates

## 結論

2026-11-15，使用者裁定普通與 heralded two-qubit RB 的 reference、CZ-interleaved 兩組都並行播放單 qubit gate。每個 qubit 保留自己的 gate 順序和 frame，在 CZ 前後同步兩條時間線。2026-11-20 在這套排程上補了 [Clifford 邊界的對齊](2026-11-20-rb-clifford-barrier.md)，保留 Clifford 內的並行。

## 為什麼兩組都並行

原本兩個 qubit 的 X90 共用一條 default timeline，必須輪流播放，只有 CZ 已用 fork／join 同時播兩線。使用者原先預期單 qubit gates 也會同時打，並問能否讓 reference 分開打、待測組同時打。

Interleaved RB 比的是有無插入 CZ。若只讓其中一組並行，CZ 數量、串擾條件與閒置時間就一起變了，不能把差異只歸給 CZ。兩組都串行不會引入這個差異，但序列更長，也不符合使用者對同時播放的預期。不同 qubit 的邏輯 gate 互相對易，可以讓兩線各自盡早開始。同樣的 X90 排法讓兩組不再多出一項排程差異，不保證兩組的串擾都會在誤差率比值中抵銷。

[Magesan 等人的 interleaved RB](https://doi.org/10.1103/PhysRevLett.109.080505)是前一種比較。[Gambetta 等人的 simultaneous single-qubit RB](https://doi.org/10.1103/PhysRevLett.109.240504)則比較各 qubit 的隨機序列單獨跑與同時跑。後一種有獨立的用途，當時留待使用者指定需求再做。

## 改動範圍

兩個 RB core 在 `a836e1353` 仍同放於 `zcu_lab/v2/two_qubit/rb/`，各由 `core.py`、`core_heralded.py` 呼叫同目錄的 `scheduling.py`，不抽跨實驗的 helper，也不改 framework 介面。隨機序列的產生與各自的 recovery 不變。CZ 與末端讀出用 [ADR-0083 的 fork／join 契約](../adr/0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)等到共同邊界；join 不移動 Program 的時間基準 `ref_time`。取數分類、herald 篩選與可選 reset 不在這次改動範圍，現行分工見[後來的 herald 遮罩規則](../adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)。

使用者同日同意在 heralding 可達到其 reset 用途時保留入口，也提出可以考慮恢復單 qubit Big Gate。當次保留九個 two-qubit heralded 變體，`rb_heralded` 隨普通 RB 一起改排程。這既沒有驗證 heralding 等同物理 reset，也沒有啟動恢復單 qubit 實驗；是否恢復或另開單 qubit heralding，仍待使用者指定需求。

離線編譯和 probe 能核對排程、取數形狀及繪圖，不能驗硬體串擾、物理 fidelity 或 reset 效果。`a836e1353` 的兩份指南記下排程改動的日期，並提醒改動後的錯誤率不能直接與舊串行資料比較。[現行普通 RB 指南](../../zcu_lab/v2/two_qubit/rb/guide.md)與 [heralded RB 指南](../../zcu_lab/v2/two_qubit/rb_heralded/guide.md)說明各自的序列與讀圖方式。搬移後的[共用序列](../../zcu_lab/v2/support/paired_rb_sequence.py)及[共用排程](../../zcu_lab/v2/support/paired_rb_scheduling.py)提供序列產生和播放入口。原始工作紀錄未入庫。

## 後記（2026-11-20）

並行本身不保證兩組在 Clifford 邊界有一樣的排法。[11-20 的補充裁決](2026-11-20-rb-clifford-barrier.md)交代為何在 CZ 和末端讀出同步還不夠，並記下兩組都對齊後的時序比較。

使用者同日[收窄九個獨立 heralded 入口](2026-11-20-heralded-experiment-pruning.md)，其中 RB 保留，排程裁決不變。入口條件在 [11-24 改採多類分析的保留判準](2026-11-24-heralded-family.md)時又有變更。
