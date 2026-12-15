---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../code-quality.md
  - ../../lib/zcu_tools/simulate/evolution/README.md
basis:
  repo_commit: 9c169e6d9af99aa62685383c38282b9678bc4160
---

# Engine capture 的逐輪選路事件

## 結論

2026-11-17 的設計由 caller 持有 `CaptureBuffer`，Engine 在記憶體追加一次次 evolve 的輸入和實際選路。呼叫端在返回或失敗後取紀錄，不重跑 guard 或成本計算。每次呼叫有新 `capture_id`，各 batch 存一筆，包含空 batch。直接寫檔會超出演化邊界，讓保存失敗現場綁定 Engine 的 I/O。寫檔與 acquire opt-in 另由[發布設計](2026-11-17-capture-publication.md)處理，[唯讀體檢工具](2026-11-17-capture-inspection.md)也不在這次 Engine 改動內。

## 為何不能在事後查路由

`Engine.inspect_dispatch` 雖用正式 classifier，並不演化 prefix density，也未跑 timeline worker，還會計 `scheduling_cost`。據此重做會增加成本，仍不能說明先前 evolve 實際做了什麼。當時沿用 `_dispatch` 已有的 guard 決定觀察點，也在 worker 重分 deferred 列、prefix resolver 用一般分類和排程執行代表 timeline 時錄製，沒有對外暴露 dispatcher 或另做共用 collector、callback。

只留最後 family 會抹掉 caller 延後、worker 接受／拒絕之間的經過，也無法說明 worker 前失敗的列到底試過哪些路。當時逐列逐輪記 `round`；`family=null` 表示尚未選中。候選記首次提供順序與該輪最後一個 `GuardDecision`，不列結構上未提供的 family，不複製排序成本或 guard 數字。共用 prefix 只記代表 run，另列所有採用者的座標，含跨 batch 的採用。輸出先列 prefix runs，再列主體，各輪按輸入 point 和 segment 排序，不把實際執行順序當輸入順序。

當時決定把事件放在既有 frozen record 的 opaque metadata，不改 codec。這遵循 [ADR-0078 的黑盒邊界](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)、[ADR-0096 的凍結數值契約](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)與 [ADR-0097 的調試介面](../adr/0097-simulation-environment.md#debug-接線)；[ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)說明為何不新增 simulate 依賴。後來的[路由 guard 版本](../storage-format-history/2026-12-08-simulator-debug-routing-guards.md)另記新版計數與 `unchecked`，不是首版已有的資訊。

## 凍結輸入與失敗範圍

一次 acquire 可多次 evolve，每次 evolve 的新 ID 限定 `batch_index` 所屬呼叫，紀錄名是 `<capture_id>-<batch_index>`。`records` 回 tuple 快照，metadata dict 不深度凍結，caller 不得改寫。相同 buffer 若同時傳進另一 evolve，入口拋 `ValueError`，不等 Engine lock。

當時由 `CaptureBuffer.recording(source, batches, budget, families)` 管理鎖、逐 batch 凍結、排序和 `complete`。Engine 在 scope 內取得 metadata list，不讀私有狀態、不放寬 private-usage 檢查，也不另建 state 容器。直接進 scope 只會凍結輸入，正常退出仍是 `complete=true`，沒有選路事件。經 evolve 則各 batch 先標 false，整次正常返回才改 true；凍結失敗保留已建紀錄，數值失敗或取消保留已觀察事件，原例外照拋。這些紀錄不含獨立 reference error，也不保證在新 guard、history 或 budget 下重跑會走同路。

當時 Engine 只用 `batch.segment_shifts` 註冊 correction；既有 `physical_input` 保留完整 batch，`read_physical_input` 能重建 `SegmentShift`。Source 註冊表本身不序列化，與 batch correction 不同。未另加「不可重建」旗標；若日後新增不經 batch 的註冊才須加。現行欄位、順序與重建條件見 [Engine capture](../../lib/zcu_tools/simulate/evolution/README.md#engine-capture)。

## 七個參數與同日的審查裁定

新增的 `capture` 與當時 `Engine.evolve` 既有的 `source`、`batches`、`budget`、`cancel`、`telemetry` 和 `reuse_key` 彼此獨立。合成 options 型別只會有一個使用者；kwargs 或 decorator 又會藏掉簽名。當時先保留七個參數，不放寬設定也不 suppression，只在交付上接受該定義的 `PLR0913` 計數從 0 到 1 不阻擋。這時 Ruff 與 gate 仍失敗，不能報全綠。

同日使用者改裁定只在 `Engine.evolve` 定義加同行 `# noqa: PLR0913  # tolerated: <reason>`，原地寫理由，不改設定，該診斷不再回報。這取代先前不 suppression、該診斷仍使 Ruff 與 gate 失敗的做法，沒有改七個參數或形成其他函式的先例。若再次新增參數或重組控制，須重審這項取捨。[程式碼品質的審查例外](../code-quality.md#審查裁決)說明如何評估這類限制。

## 當時怎麼驗

以 `9c169e6d9` 的執行路徑和 codec 為調查起點；`49606bce8` 中的 `tests/simulate/evolution/test_capture.py` 用小模型從公開 `Engine.evolve` 驗追加、事件與 telemetry 對照，涵蓋 deferred、跨 batch prefix、失敗、取消、並行拒絕與 correction 重建。合成 kernel 對照有無 buffer 的 guard 和 cost 呼叫次數，不直接測 `recording`。Overhead、單次錄製大小、效能及參考精度未在這次驗收。
