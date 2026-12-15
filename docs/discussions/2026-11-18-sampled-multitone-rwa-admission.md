---
date: 2026-11-18
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-11-14-sampled-multitone-interim.md
  - docs/discussions/2026-11-19-shared-multitone-pricing.md
basis:
  - "repo main@1ae2449966675122bc7a6b896247b691e248e7dd"
  - "repo candidate@5de43357e53440aab2e87a817a16664b37f8bc6b"
  - "ABBA baseline@9a09218c725426f435da63a2707c9a4add9bf84d"
  - "ABBA and RB candidate@28afb820f26198c0910f1c5cb35e92c7f2ceb74e"
---

# Sampled multitone RWA 的實測放行

## 結論

2026-11-18，使用者採用按群抽查的方案，恢復 sampled 雙 tone 列走 `multitone_rwa` 的資格，這次沒有恢復 `multitone_gate`。當時的預設選路只在整群有機會更便宜時才花成本抽查，任一抽查不合格就把整群交回原候選。後來[成形雙 tone 的共同選路](2026-11-19-shared-multitone-pricing.md)改了 gate 與 RWA 重疊時的定價比較，沒有改逐群探針門檻。[Evolution README〈Kernel summary〉](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)可查現行輸入和 fallback。

## 抽哪些列

[過渡期拒收](2026-11-14-sampled-multitone-interim.md)不讓局部指標取代整條序列的精度證據，卻讓 `simultaneous_drive` 這類 sub-GHz 成形雙音走完整 drive `dop853`。目標是同時打兩個成形 X90 的 24 點增益掃描。抽查要便宜到能攤回一群，又不能讓不同形狀借到同一結果。

先過逐列指標，再把僅各 tone 振幅倍率不同的同形列成群，每個 tone 取振幅最大的列，去除重複列。用同一固定探針逐列比較 RWA 與完整 drive `dop853` 的 density；每筆差不超過 `0.1 × budget` 才放行整群。抽查成本加到各群自己的估價，預設路由只抽有機會勝過合格替代路徑的群。成形重疊雙音的 O2 場景有 23 個重疊列，在切割界線的包絡振幅都不為零，按完整 pulse 或切割列分群不能分開形狀與長度。按振幅族則讓 24 點掃描成一群、O2 23 列各成一群，單列群不值得再跑一次完整 drive。

O2 診斷中，一列用實際入口態得到的差約是固定探針的 2.5 倍，低於從 `0.1 × budget` 到 `budget` 的十倍餘量，但不能當其他場景的誤差上界；O2 最大誤差列的邊界振幅只有 2.5%。這個低振幅見證恰在 O2 有效，異形列沒有共用的誤差上界，故不加低邊界振幅的抽查，也不按名稱或長度特判。多探針會增加完整 drive 積分成本；用實際入口態又得讓路由查詢先演化 timeline。當時保留固定探針，另驗整條序列的 density，不讓查詢執行使用者的模擬。[Accuracy matrix](../../tests/simulate/evolution/contract/test_accuracy_matrix.py)可查合成的門檻內、拒收與完整精度案例；查詢邊界見 [ADR-0078〈黑盒邊界是 `simulate.evolution`〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)。

<a id="考慮過的選項與比較"></a>

## 驗收與代價

使用者同意讓快場景小幅變慢來換慢場景大幅加速，採拒收場景慢逾 1.2 倍才回報，而非硬限 1.1 倍。這是效能回報線；抽查失敗仍退回原候選，快場景因此可能多付這筆固定成本。使用者把是否納入、要不要採變種及倍率判斷交給 designer。Designer 當時以 DP5(4) 讓基準約快 1.6 倍作門檻調整的理由；本文沒有記這個約數的收據，不當作 [DP5(4) 另篇成對計時](2026-11-18-short-dop853-dp54.md)的數值。抽查又多花在完整 drive 積分，designer 因此把對舊基準的 5 倍門檻改為對新基準的 3 倍，據此採納結果。

- CPU、7 workers，以已含 CPU DP5(4) 的 `9a09218c` 對 `28afb820f` 跑三個 ABBA block。24 點 d24 `simultaneous_drive_retained24` 的耗時約由 956 ms 降至 304 ms，中位加速 3.149 倍。候選完整 density 對獨立參考解最大差 `5.855e-6`。d4 拒收場景耗時為基準的 1.168 倍，兩側完整 density 相同。
- 另一次診斷拆出約 232 ms 抽查成本，其中約 230 ms 是該列已編譯的完整 drive 積分，也是掃描最大的新增固定成本。本文沒有記該次的 commit 和完整輸入，這不是 ABBA 的一筆結果；當時沒有找到不改探針或精度契約就能去掉的做法。
- `28afb820f` 的 d32、depth 50 RB 在預設選路下，完整 density 誤差外推到 depth 500 為 `4.958e-3`，低於 `5e-3`，不是 depth 500 實測。65 個 sampled pair 都走 `dop853`，沒有 RWA offer，capture 無法歸因。這筆只驗預設精度，不量 RWA 在 RB 的加速；完整 pinned `dop853` 對照在 600 秒內沒跑完。

後來的 land review 修正 GPU chain 比價、共享前綴的列座標及 common-frame guard 係數交接。用 CPU `inspect_dispatch` 檢查正式兩景、O2、O1 和三個 C2b 的 217 列，前後 family 一致。這是路由對照，沒有重跑 ABBA、RB 或凍結參考解。原始調查和量測檔未入庫；本文沒有記 RB 外推的逐項輸入或 land review 的兩側逐列輸出。
