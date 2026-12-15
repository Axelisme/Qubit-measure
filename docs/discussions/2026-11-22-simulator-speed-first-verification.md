---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-13-family-dominance-within-tolerance.md
  - 2026-11-22-ftf-projective-markov.md
basis:
  repo_commit: 07b53828254ed151c2e012ef73a7cd618f2bed7d
  measured_candidate_commit: e602f0dc6d11997744bd41b11580012baf37d20e
  external_sources: none
---

# 模擬器的時間門檻與驗證成本

## 結論

2026-11-22，使用者決定正常參數的[整次模擬核心耗時](2026-11-21-simulator-core-time.md)優先控制在 180 秒。完整終態 density 與各讀出 population 的最大絕對誤差都在 `1e-2` 內時，只比較速度。只有為了守住 180 秒而無法避免誤差超過 `1e-2`，才接受並記錄實測誤差；達 `1e-1` 不採用。這不再把 `2e-3` 當通用硬門檻，沒有撤掉已定的嚴格 guard、驗收或 [family 的完整序列精度比較](2026-11-13-family-dominance-within-tolerance.md)。隔日，[逐點速度裁決](2026-11-23-simulator-speed-per-point.md)接替掃描與逐次評估的整次 180 秒口徑；無軸 shots 仍用整次目標，精度取捨沒有改。見 [ADR-0078〈歷史控制與精度驗收〉](../adr/0078-evolution-module-boundary.md#歷史控制與精度驗收)。

2026-11-22，使用者也同意先做局部前後對照，獨立參考與全表不再擋住每次優化。不因推遲取證就當作通過；實機路徑、存檔格式或使用者可見結果有變時仍先驗再落地。見 [ADR-0078〈先求效率，正確性事後補〉](../adr/0078-evolution-module-boundary.md#先求效率正確性事後補)。

## 觸發這次裁決的成本

[FTF Markov 遷移對照](2026-11-22-ftf-projective-markov.md#量到什麼還缺什麼) `e602f0dc6` 在四個指定局部輸入，對舊真空路徑的最大 population 差約 `3.3e-3`，高於舊的 `2e-3`。舊路自己會剪枝，不是物理真值。獨立解比原先估計貴，做了也未必能界住誤差。另有提案估計每次做全表須排他用 CPU 2.5 至 6 小時；這是提案估計，不是量測。

當時以假例說明選擇：2 分鐘、誤差 `5e-3` 和 1 分鐘、`8e-3` 都合格，就選 1 分鐘。若較準方案需 5 分鐘，2.5 分鐘的方案誤差為 `3e-2`，可以選後者但要記差距；若達 `1e-1` 就不能以速度換精度。

## 讓兩種驗證各回答一題

縮樣前後比回答遷移差，獨立參考才回答同物理模型內的精度，不能用舊路或 floor 0 冒充真值。只改 host 時，以同 seed 對逐位輸出；改數值時，同 seed 比舊路徑與候選縮樣。時間只量目標實驗前後各一次完整 Run，不要求排他，但要記條件。實驗 Run 牆鐘全表留給收尾，有問題先重驗受影響的場景，不拿 family 比價表代替。

獨立參考便宜就先做，否則列缺口、落地後補。可用收斂外推或較短、較小的同型問題推估，須記假設、覆蓋與不確定度。驗證成本以不超過所省時間為目標，並非不量誤差。若補測確認超過 `1e-2`，要重回取捨；是否接受時間例外需要正常參數的完整 Run 和誤差數字。

使用者對 FTF projective 另准依縮樣數值差交付，分類及 compact 統計仍須標缺口。這不是通用豁免。[Markov 討論的交付裁定](2026-11-22-ftf-projective-markov.md#量到什麼還缺什麼)列出縮樣、獨立參考覆蓋，及暫緩的分類和 compact 檢查。原始討論與工作檔未入庫。
