---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-19-single-qubit-rb-irb-merge.md
  - 2026-11-20-rb-round-reduction-and-fit-quality.md
basis:
  repo:
    before_errorbars: f99619a009e503eb415cff62ccd3b0a594d07fa7
  external: []
---

# RB 每個 depth 的誤差棒

## 結論

2026-11-20，使用者選擇用同一 depth 的 seed 間分散程度做圖上診斷，不加 shot noise 參考線，也不改 Analyze 回傳。同次裁定合併 RB 與 IRB 的數值工具，合併後的[模組位置和匯出承諾](../adr/0085-numerical-fitting-owners.md#決策)由 ADR-0085 承載。

使用者 2026-12-20 裁定兩版 two-qubit RB 改畫逐序列小點，平均點的棒改為 shot SEM，取代本篇對 two-qubit RB 的裁定。單 qubit RB 仍畫 seed 間標準差。現行規則見 [ADR-0085〈RB 圖上的 seed 間標準差〉](../adr/0085-numerical-fitting-owners.md#rb-圖上的-seed-間標準差)。

## 要從每個點看出什麼

使用者希望從 RB 的即時圖和分析圖，看同一 depth 的不同序列表現是否分散。使用者舉 Ding 的博論為例：存在 coherence error 時，RB 的標準差會隨 gate 數增加。本文沒有記論文題名或章節，無法核對這裡的 `coherence error` 是否指末段的 `coherent error`。使用者也問：「為什麼有irb.py?我以為都合併了」。當時問的是數值工具，和[前次合併的實驗入口（當時尚有 `round` 軸）](2026-11-19-single-qubit-rb-irb-merge.md#結論)是兩件事。

| 當時比較的量 | 從棒的長度可以讀出什麼 |
| --- | --- |
| Seed 間樣本標準差 | 同一 depth 的各序列，存活率或投影 IQ 相差多少。 |
| Seed 平均的標準誤，標準差除以 seed 數的平方根 | 等權平均估得多準。即使序列差異相同，seed 增多也會讓棒縮短。 |
| Shot noise | 在固定存活率與 shot 數下，由有限取樣引起的波動，不含序列差異。 |

## 裁定與實作範圍

使用者同日選標準差，因為想看序列分散，不是均值的精度。普通 two-qubit RB、heralded two-qubit RB 和單 qubit RB 都在即時圖和 decay 擬合圖加棒；普通 two-qubit RB 的 pooled survival 圖也加棒。該圖把同臂、同 depth 的各 seed 計數先加總，再換成圖上的聯合存活率；棒則用該格各 seed 分開計算的存活率，不限於參與擬合的完整 seeds。實作入庫為 `d062b7bd8`。[數值工具的 RB 契約](../../lib/zcu_tools/analysis/fitting/README.md#randomized-benchmarking)列出樣本標準差的分母、seed 數量下限，以及 Live 與擬合各收哪些 seed。

使用者裁定只畫這一組誤差棒，不另畫 shot noise 參考線，也不把逐點數字放進 Analyze 回傳。Result 不變，沿用[取數歸約之後的資料軸](2026-11-20-rb-round-reduction-and-fit-quality.md)。[ADR-0085〈RB 圖上的 seed 間標準差〉](../adr/0085-numerical-fitting-owners.md#rb-圖上的-seed-間標準差)說明畫圖和擬合權重的分工。

數值模組另比較了合併、只改 `irb.py` 的名字和保持兩檔。使用者同日選了合併，另兩種做法都無法讓兩組工具有同一處維護。合併前的工具、實驗和 Result 以 repo `f99619a00` 為準。

## 圖不能判定的事

這些棒沒有把 shot noise 和序列差異拆開。存活率為 `P`、取樣 `N` 發時，shot noise 約為 `√(P(1−P)/N)`。當 `P` 從接近一降到接近一半，這項也會增加。棒隨 depth 變長，不能單憑這張圖判定有 coherent error。

## 後記

2026-11-22 入庫的 `8c3dbfa5f` 在 two-qubit RB 的 pooled 圖另加逐點 shot SEM 棒，和原有的 seed 間標準差分開。現行圖例見[普通 RB](../../zcu_lab/v2/two_qubit/rb/guide.md#read-the-figures)與 [heralded RB](../../zcu_lab/v2/two_qubit/rb_heralded/guide.md#read-the-figures)。
