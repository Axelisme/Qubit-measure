---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - ../../tools/simulator_measurement.py
  - ../../tools/family_pareto.py
  - 2026-11-16-measurement-sample-durations.md
basis:
  repo_commit: a82a482f91ad9d11cca55381d0c4411acdc5370f
  external_sources: none
---

# 共用模擬器計時與 reference 必填

## 結論

Family 量表當時把 session 壽命、暖機、history 和 wall／process clocks 交給共用計時 owner。工具仍自己選來源、預查 reference、判誤差並產出原結果 schema。Exclusion estimator 退休後，沒有 caller 需要 `reference=None`，所以 `measure_family` 改為 reference 必填，摘要 schema 不改。

## 為何只共用計時

原量表自己維護三種 history mode、暖機和兩個 clocks；成對量測也需要相同的狀態轉移。兩個 consumer 若各維護一套，暖機或 history reset 可能被算進其中一個計時範圍。整個量表移入共用層也不合適：會連來源、reference I/O、誤差與 metadata 一起帶進計時協定。

當時選擇讓 caller 建立並釋放 session，由 adapter 交準備好的 invoke、inspect、clear_history 及 observer callbacks。共用 owner 開啟或保留 session、清 history，不碰私有 dispatcher 或 history 儲存；原五樣本、兩次暖機和首筆超過 60 秒的慢 family 規則沒變。Inspect 和 observer 都在停鐘後才執行，較晚一次 evolve 失敗不會撤回已完成的樣本通知。由 caller 定義的 observation 不必讓計時層理解量表 oracle。

樣本層保留有限非負鐘差，包括實測零，不補 epsilon、丟樣本、重取或把負值改成零。為什麼零值對樣本有效、卻不能直接拿來做成對比值，見[樣本值域討論](2026-11-16-measurement-sample-durations.md)，包括 process CPU 大於 wall 的情形。

## 這次到哪裡為止

本次只完成共用 owner 和 family 遷移，沒有交付跨 worktree controller、ABBA 或 telemetry 校準。公開接縫測試不代替真實成對數值驗收，兩側要先有同一份入庫工具。[成對 Engine 計時](2026-11-16-paired-engine-timing.md) 記後續控制器的邊界。

[Tools README〈Shared simulator measurement〉](../../tools/README.md#shared-simulator-measurement) 列 caller 用法及 timer 邊界；現行責任見 [ADR-0072〈開發工具的數值交接〉](../adr/0072-module-boundaries.md) 和 [ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md)。前一階段的 reference 與來源遷移見[整批 cache-only](2026-11-16-family-pareto-cache-only.md)，退休理由見 [Exclusion estimator](2026-11-16-exclusion-estimator-retirement.md)。原工作紀錄未入庫，本文沒有記這一項遷移的個別裁定者。
