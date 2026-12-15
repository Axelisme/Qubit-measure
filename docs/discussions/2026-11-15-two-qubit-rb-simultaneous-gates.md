---
date: 2026-11-15
status: active
superseded_by: null
related:
  - zcu_lab/v2/two_qubit/rb/core.py
  - zcu_lab/v2/two_qubit/rb/core_heralded.py
  - zcu_lab/v2/two_qubit/rb/scheduling.py
  - zcu_lab/v2/two_qubit/rb/guide.md
  - zcu_lab/v2/two_qubit/rb/guide_heralded.md
  - docs/adr/0083-program-macros-and-timelines.md
  - docs/adr/0074-flat-readout-module.md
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

原本兩個 qubit 的 X90 共用一條 default timeline，必須輪流播放，只有 CZ 真正同時播兩線。使用者原先預期單 qubit gates 也會同時打，並問能否讓 reference 分開打、待測組同時打。

Interleaved RB 比的是有無插入 CZ。若只讓其中一組並行，CZ 數量、串擾條件與閒置時間就一起變了，不能把差異只歸給 CZ。兩組都串行不會引入這個差異，但序列更長，也不符合使用者對同時播放的預期。選兩組都並行，是因為不同 qubit 的邏輯 gate 互相對易。這能讓兩組共用同一套 X90 排法，不保證兩組的串擾都會在誤差率比值中抵銷。

[Magesan 等人的 interleaved RB](https://doi.org/10.1103/PhysRevLett.109.080505)是前一種比較。[Gambetta 等人的 simultaneous single-qubit RB](https://doi.org/10.1103/PhysRevLett.109.240504)則比較各 qubit 的隨機序列單獨跑與同時跑。後一種有獨立的用途，當時留待有需求再做。

## 改動範圍

兩個 RB core 當時在同一實驗目錄內共用排程，沒有新增 framework API 或跨實驗 import。各自的 recovery 不變。[ADR-0083 的 fork／join 契約](../adr/0083-program-macros-and-timelines.md#forkjoin-與-repeat-邊界)讓 CZ 與末端讀出等到兩條線的共同邊界，不會移動 reference 時間。取數分類、herald 篩選與可選 reset 不在這次改動範圍，見[讀出與 herald 的責任分工](../adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)。

使用者同日同意在 heralding 可達到其 reset 用途時保留入口，也提出可以考慮恢復單 qubit Big Gate。當次保留九個 two-qubit heralded 變體，`rb_heralded` 隨普通 RB 一起改排程。這既沒有驗證 heralding 等同物理 reset，也沒有啟動恢復單 qubit 實驗。

離線編譯和 probe 能核對排程、取數形狀及繪圖，不能驗硬體串擾、物理 fidelity 或 reset 效果。改動後的錯誤率不能直接與舊串行資料比較。[普通 RB 指南](../../zcu_lab/v2/two_qubit/rb/guide.md)與 [heralded RB 指南](../../zcu_lab/v2/heralded/rb/guide.md)說明各自的序列與讀圖方式。[共用序列](../../zcu_lab/v2/support/paired_rb_sequence.py)及[共用排程](../../zcu_lab/v2/support/paired_rb_scheduling.py)提供序列產生和播放入口。原始工作紀錄未入庫。

## 後記（2026-11-20）

原排程只在 CZ 等共同邊界，所以兩組在 Clifford 邊界仍不相同。Interleaved 組靠每個 random Clifford 後的 CZ 對齊，reference 組則可能跨邊界重疊。使用者裁定[兩組都在 Clifford 邊界對齊](2026-11-20-rb-clifford-barrier.md)。

使用者同日[收窄九個獨立 heralded 入口](2026-11-20-heralded-experiment-pruning.md)。RB 的衰減參數不受 gg、ee 準備誤差影響，所以 RB 入口保留；排程裁決不變。
