---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-21-simulator-core-time.md
  - 2026-11-22-simulator-speed-first-verification.md
  - ../adr/0069-experiment-core-and-frontends.md
  - ../../tools/README.md
basis:
  repo_commit: 6602f8985376b94a1d5055cb703699bbd5c64c93
  cli_commit: 4a2dea87690bfcb2764886b2e5feb0b2113510c9
  external_sources: none
---

# 牆鐘工具的 worker 數與量測範圍

## 結論

2026-11-22，designer 為估計操作員的等待時間，量慢實驗子集時用 `--workers` 明示值，CLI 仍預設單 worker。這批採非排他 runner，只仿照 GUI 的 worker 數策略，不複製完整 GUI 條件。以 runner 分到的 CPU slot 套用當時 GUI 的 `max(1, CPU 數 − 1)`，四核 slot 用三個 workers。Runner 收據記 payload 參數與 CPU affinity，供核對該批及續跑條件。續跑參數見 [工具專題〈實驗 Run 牆鐘〉](../../tools/simulation-run.md#實驗-run-牆鐘)。

## 為什麼不沿用首表當 GUI 估計

首表用了 FTF factory 的單 worker 預設，GUI 啟動則保留一顆 host CPU，其餘給 worker，見 [ADR-0069〈GUI simulation workers〉](../adr/0069-experiment-core-and-frontends.md)。[FTF workers](../../lib/zcu_tools/simulators/ftf/environment/README.md#workers-and-engine-budget)能分攤同次呼叫中的多條 timeline，與 runner 將數值函式庫執行緒設為一無關。兩種 worker 設定可用的平行度不同，所以保留首表當歷史參照、不重跑，也不冒充 GUI 估計。

使用者同日已裁定[全表不是每次落地的關卡](2026-11-22-simulator-speed-first-verification.md)。完整 Run 牆鐘已不是當時的 180 秒判定對象。這批依[首表與由完整 Run 讀核心耗時的量法](2026-11-21-simulator-core-time.md)，只找慢列與覆蓋缺口，不佔用整台機器。它沒有同條件的前後批次，不是成對加速比較；未取得核心耗時或可用下限的列仍未判定。排他全表原留到收尾，再按分到的 CPU 定 worker。原始工作檔未入庫。
