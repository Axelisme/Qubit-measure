---
date: 2026-11-13
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - 2026-11-14-family-pareto-remeasurement.md
basis:
  base_commit: 3d6eaedffdf7a15e1b122f3fe30cc39ad4d809fa
  repo_commit: 54175b3aab9d9dca13067cb13b3b75e48548f449
  external_sources: none
---

# Family 支配以最終精度合格為前提

## 結論

2026-11-13，使用者確認用完整 pulse sequence 的最終 density 誤差判定合格。合格的 family 視為一樣準，另一個合格 family 快超過 10% 才算支配。獨占適用域和各適用域最後一道候選不參加比較。若要刪除較準但較慢的 family，仍須先有同型態長序列的最終精度證據，再由使用者看過數據確認。[ADR-0096〈Family 去留：合格只比耗時〉](../adr/0096-simulation-validation.md#family-去留合格只比耗時)可查現行去留門檻；[量表說明](../../tools/simulation-benchmark.md#engine-family-pareto-table)可查表內怎麼比較。

## 為什麼不為容許範圍內的精度差保留 family

原定義同時要求支配者誤差不較大、快超過 10%。在 S 的 Gaussian gate 序列上，當時表裡三個 family 的完整序列終點誤差都遠低於 `2e-3`：`shaped_sambe` 是 `1.45e-4`／0.27 秒、`period_table` 是 `2.96e-5`／9.0 秒，`gate_cache` 是 `1.10e-5`／54 秒。後兩者原本只因更準就不被支配。這是討論用的 S 表，不是後來十三表的結果；本文沒有記該表的量測 commit、完整設定、計時口徑或重複次數，原始工作檔也未入庫。

2026-11-12，使用者一方面要求每個算法至少帕累託最優，一方面允許在精度容許範圍內用一致性換速度。這次使用者澄清，要在可接受的**最終精度**內盡可能快，而且看的是整條序列結尾，不是單次 kernel 的誤差。因此採用的證據也不能以每段 budget 代替。沿用原定義會保留遠低於精度門檻、卻慢得多的做法。Agent 曾提議只把 `2e-4` 以下視為一樣準，另加的界線沒有使用者依據，未採用。

## 後來套用到十三張表

後續十三張表以 `3545520dd`、tree `c9f484253` 量測；每張表內獨立比較，不跨表或跨時段裁定快慢。[歷史表入口](../../tools/simulation-benchmark.md#historical-tables)可查場景摘要並辨認 A 列的後來重測；[kernel 證據表](../../lib/zcu_tools/simulate/evolution/README.md#recorded-real-workload-evidence)另列模式、clock 和伴隨算法組合的比較限制。

當時 `gate_cache` 在 A、S、S-long 已量且合格的格子被支配；A 的 clear-history 未量，不算證據。`period_table` 在 O2 不被支配；`shaped_sambe` 在 A、S、S-long 有不被支配的已量合格格子；`floquet_period` 在 F、I、F-bias045、N-bias045 也有。A 型 gain sweep 和 L 型變長 plateau 仍缺對應長序列，C、P、X 當時未量。這批比較沒有刪除 family，仍待使用者看過數據確認；不能以短序列合格代替刪除所需的長序列實測和使用者覆核。[單場景重量的討論](2026-11-14-family-pareto-remeasurement.md)說明當時為什麼保存摘要而不入庫完整矩陣。
