---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-17-pareto-selection-and-scene-append.md
  - 2026-11-15-single-segment-benchmark-boundary.md
  - ../../tools/README.md
basis:
  repo: 2514d94bef8b6500e6cc3f4a4bbf4663616d7001
  external: none
---

# DOP853 profile 場景的單列選取與 producer 接線

## 結論

2026-11-17，`tools.dop853_segment.profile_inputs(scenario)` 實作依名稱選單列，先選，再呼叫 Input factory。共用 producer 接上這個入口，不另存座標或名稱表。新增 profile 宣告未改 Pareto 的原 19 個預設名稱，也不會準備 scene 或 reference 數值。這次未新增架構規則。

## 為什麼先選再建

共用清單當時已允許 profile 與 Pareto 列共存，但 producer 尚未接 profile owner。若整個 catalogue 建完再過濾，單列請求也得付未選模型的成本，甚至未知名稱可能先遇到無關模型的建構錯誤。Producer 若直接維護名稱到座標的映射，又要和 profile owner 更新兩份定義。

當時由 `profile_inputs` 用座標衍生名稱，未知名稱在建模前失敗並列合法名稱；無參數仍回原整批 catalogue。當時 factory 建立 `Input` 前會先開來源取得模型、組好 batch，再關臨時來源；之後 `Input.build()` 另開本次使用的來源。先選名稱免掉未選列的準備。`tools.family_pareto_scenarios.make_real_inputs(scenario)` 讓固定 scans 保留直接路由，其他名稱交 profile owner。預設 inventory 先列固定 scans 再附 profile 宣告。當時 `main(argv, inputs=...)` 仍讓 caller 交宣告，`--scenario NAME` 照用，不另加 selector 或旗標。

## 接線並未開始數值準備

接好宣告不等於更新 index、填 scene cache、求解 reference 或證明冷快取能重建。新增場景仍須明示 `--update-index --scenario NAME` 與取得對應執行授權，reference 留給 tests 側 producer。當時 profile 列也不是 family 去留的證據，沒有藉此擴大 Pareto 預設或改數值、worker、量法、reference key，也未據接線宣稱效能收益。

[共用 Pareto 選集與新增規則](2026-11-17-pareto-selection-and-scene-append.md)記宣告、選取與發布的區別；[單段 benchmark](2026-11-15-single-segment-benchmark-boundary.md)記為何這些 Engine input 不另做 acquire workload。[ADR-0096〈場景庫〉](../adr/0096-simulation-validation.md#場景庫)記場景選取；[ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)說明獨立的 codec 與 producer。當時的單列呼叫見工具說明的〈Dedicated DOP853 segments〉（`2514d94be` 時的 `tools/README.md`，該節已刪除），更新清單與求解指令見[凍結場景數值](../../tools/simulation-benchmark.md#freeze-numeric-scenes)。原工作檔未入庫。接線改動 `14abebca7` 的 `tests/tools/test_dop853_segment.py` 驗未知名稱不建任何 Input；`tests/tools/test_family_pareto_scenarios.py` 驗只建所選 profile、只附加指定列。`2514d94be` 的 `tools/family_pareto.py` 保留當時的 `PARETO_DEFAULT_NAMES`。

## 後記（2026-12-30）

DOP853 profile 場景、它的模組和測試已刪除，見 [ADR-0096〈場景庫〉](../adr/0096-simulation-validation.md#場景庫)。先選名稱、不建未選場景的做法保留在現行的[場景宣告](../../tools/simulation-benchmark.md#新增一個場景)。
