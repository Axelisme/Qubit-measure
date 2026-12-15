---
date: 2026-11-18
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../../lib/zcu_tools/simulate/evolution/README.md#routing-telemetry
  - 2026-11-16-shared-acquire-telemetry.md
  - 2026-11-17-engine-capture-events.md
basis:
  repo:
    diagnosis_base: d45e87637975cbbfffa566a8888635dbebe28834
    dp54_diagnosis_candidate: d9b86fbc772dd5d0f005a6d38380e74318f55733
    land_review_candidate: 1482f40e01aee77dbbb32557ff576f86e2e84674
  external: none
---

# 成形脈衝的 fallback 共用與 prepare key 計數

## 結論

2026-11-18 的改動提早解析一部分 `shaped_sambe` guard，讓退到 `period_table` 的多條 timeline 共建一張表。落地審查保留同一 timeline 內已有的 Sambe spectral 共用；若 Sambe 全收，就沒有 fallback 省下的工作可抵銷重建 spectral coefficients 的成本。Guard、預算、白名單與價格均未變。

這次也在 Engine 的 `FamilyRouting` 加了 `prepare_key_builds`，已知受測數列共用一個 key 時，可以用建構次數判斷是否重建。它不保存 key 身分；只看一般總數不能區分一鍵重建或多鍵各建一次，也不寫進 acquire JSONL。現行欄位見 [Engine 路由診斷](../../lib/zcu_tools/simulate/evolution/README.md#routing-telemetry)，提前解析及拒收後的分工見 [Kernel summary 的提前解析、頻譜共用與 worker 備援分工](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)。

## 為什麼提前解析

`d45e87637` 的 24 點成形雙 tone 部分重疊掃描中，預設有 13 列被 Sambe guard 拒收，退到同一個 table key，卻按 timeline 各建一次，該 prepare 共用 22.69 thread CPU 秒。停用 Sambe 做診斷時，同一張表供 46 列使用，只建一次，用 1.74 thread CPU 秒。原本的列數和 `estimated_cost` 都不能分辨這兩種做法。

只有 `period_table` 原就是第一個可試的備援，而且多條 timeline 能共用表時，才提前做相應 Sambe guard。引用同組 spectral work 的本 timeline keys 一起解析，原有跨 timeline Sambe keys 仍逐 key 解析。若每個 local duration key 各自提早算，原本共用的係數會重建。另一種做法是把產品留到下次 evolve，這會超過 [ADR-0078〈損耗漂移下的結構與 preparation lifetime〉](../adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)的壽命。

也沒有重校價格。DP5(4) 整合後，以 `d9b86fbc7` 的診斷做一次配對，去重版預設比停用 Sambe 多 0.425 CPU 秒。兩種 shaped family 的 prepare 加 apply 只差 0.057 秒；那 23 條相同的 direct 列已有 0.366 秒差異。這個樣本不能判定哪種 shaped 分配較快，亦不足以重校價格。

## 計數和審查的界線

Engine 已按 family 記 prepare CPU 與 guard 拒收，這次只需把同一次 evolve 的 key slots 加總。Guard 交出產品即計入，即使產品後來丟棄；未交出產品不計，重用已建產品也不加數。計數不能拆出每個 key 的 eigensolve 次數，也不能拆出接受與丟棄各花多少秒。`estimated_cost` 仍是相對排程單位，不換成秒。

[逐輪 Engine capture](2026-11-17-engine-capture-events.md)提供回查一次呼叫的輸入與路由，不複製這個聚合欄位或逐鍵產品。量測直接呼叫 Engine，因此沒有擴充 acquire 欄位。發布邊界參照[原 acquire writer 的投影設計](2026-11-16-shared-acquire-telemetry.md)，現行欄位表見 [acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)。除錯不靠重算的理由見 [ADR-0097〈Debug 接線〉](../adr/0097-simulation-environment.md#debug-接線)。

## 留下的問題

提前解析會把部分 Sambe 產品多留一段時間。`d9b86fbc7` 的去重原型在排程開始時持有 33 個接受的 Sambe keys，payload 自報 6,224,201 bytes；不是 peak RSS，不能推成其他負載的記憶體上限。產品未跨 evolve 保留。落地審查對照兩條 timeline、各兩個 duration keys 的合成 sweep。四個 key 全收時，原候選 `1482f40e0` 算四次 spectral coefficients，保留原本共用只需兩次。這只驗是否重建，不是 wall time 驗收。[現行 shaped sweep 測試](../../tests/simulate/evolution/test_shaped_sweep.py)的 `test_eager_sambe_preserves_timeline_spectral_reuse` 重現此案例，斷言至多兩次並核對末態。同檔的 `test_shared_period_fallback_builds_one_table` 則驗多列退到同一張表。不把原候選的效能結果套到審查修正後的版本。掃描診斷採用凍結輸入，原診斷與審查收據未入庫；當時保留一次最後候選的成對 CPU 驗收，沿用相同的完整 density 預算。
