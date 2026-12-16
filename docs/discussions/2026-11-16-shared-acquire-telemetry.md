---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../lib/zcu_tools/simulators/README.md
basis:
  repo: de8245e3ff4ff958a05663771bf15dc30bbfeaff
  external: none
---

# 共用 acquire telemetry writer

## 結論

2026-11-16，FTF 將限制檔案大小的 JSONL writer 和設定移到 `simulators.telemetry`。各 environment 交出同一形狀的 acquire summary，不共用 acquire 流程。Writer 以 `write(summary, *, paths)` 逐欄投影，另彙總公開的 Engine 診斷。FTF projection 只放 `extras` 的 `ftf.projection_outcomes` 和 `ftf.projection_pruned_weight`，不再加一套頂層欄位，避免讀取端要找兩個位置。

## 為什麼傳整份 summary

原 writer 在 FTF environment 內，其他模擬器若要用它就得依賴 FTF。留各欄 keyword 則每添一個欄位就改簽名，加入三段耗時、成敗和 extras 已超過 Ruff `PLR0913` 當時的六個參數上限。只把三段打包仍留下成敗、extras 與基本計數分散在方法參數中。

`AcquireTelemetry` 首版的八欄是 `points`、`rounds`、`wall_s`、`compile_wall_s`、`evolve_wall_s`、`readout_wall_s`、`complete`、`extras`。`RoutingRecord` 繼承它並加 `timestamp`、`frontend_cpu_s`、`estimated_cost_unit`、`families`；`paths` 接收一組 `PathDiagnostics` 供 writer 聚合。這些是 `1b1db6c13` 搬移時的欄位，不是現行 schema。不讓 child TypedDict 重宣告三段，以免每欄有兩份型別宣告；也不標 `NotRequired`，因為未量測仍須明示。不用 `**summary`，避免把 caller 擴充欄混進持久格式；writer 也不改傳入物件。沒有新增 collector、Protocol 或 environment 基類。

原 writer 的鎖、檔名、50 MiB 上限和 I/O 只警告一次的政策未變。放置與單向依賴見 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)，Family 聚合只讀 [Evolution 的 routing telemetry](../../lib/zcu_tools/simulate/evolution/README.md#routing-telemetry)；共通欄位做成型別的理由見 [ADR-0097〈Debug 接線〉](../adr/0097-simulation-environment.md#debug-接線)。

## 當時的過渡資料

剛搬移時，FTF 明填三段 `None` 和 `complete=True` 作暫時接線，不是正式量測。編譯與成敗交給[後續 binding outcome](2026-11-16-acquire-outcome-scope.md)，演化與讀出由 [FTF 分層計時](2026-11-16-ftf-layer-walls.md)及 [single／six acquire 聚合](2026-11-16-single-six-acquire-telemetry.md)接上；[報表改動](2026-11-16-acquire-wall-analysis.md)記當時的型別收緊以及後來失敗列的修正。[發布 capture 的討論](2026-11-17-capture-publication.md)記第九個欄位何時加入。當時 analyzer 只讀 `families`，沒有 consumer 讀 projection，搬移未改 analyzer。

依據是 `de8245e3f` 的 FTF writer、公開 acquire 測試與 analyzer；原始設計裁決未入庫。現行 API、共通欄位與各環境設定見 [acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)。
