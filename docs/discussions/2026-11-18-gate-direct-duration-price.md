---
date: 2026-11-18
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../../lib/zcu_tools/simulate/evolution/README.md#decision-graph
  - 2026-11-18-short-dop853-dp54.md
  - 2026-11-16-floquet-kept-price.md
basis:
  repo_commit: 77dfb3450de2ee204f86d3c0d0f7667a98ba64c0
  external_sources: none
---

# Full-drive gate 的 CPU 競品估價

## 結論

2026-11-18，使用者採用依 row 長度估算 CPU `dop853` 成本的做法，供 dispatch 決定值不值得先建 `multitone_gate`。DRAG lab 留出窗未通過第一版估價，使用者把它納入訓練，重新決定長短兩端的係數。原 flat-top lab 連段未量，仍是留出案例。

這次只改估價，沒有改求解器的 frame、tableau、gate 建構與播放、RWA 比價、當時以 direct probe 和 tight Lindblad endpoint 檢查分段播放的 split 判準或 fallback。係數與現行適用條件見 [Evolution 選路圖的 full-drive gate 比價與 dispatch 實作入口](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)。

## 為什麼不用同一係數

[短 row 改用 DP5(4)](2026-11-18-short-dop853-dp54.md) 後，原比例 0.15 在六組成形雙 tone 訓練案例的估價／實測比為 0.383 至 1.984，三組低於 0.5。要讓六組都落在 0.5 至 2，Gaussian pair 要求係數至少為 0.195980，flat-top ramp 卻要求最多為 0.151229。

這六組都以 `1e-3` 為預算，固定走 CPU `dop853` 的 DP5(4) 端點，分母取每組的 apply thread CPU 秒數。試算只替換係數，未重解。當時沿用 [Floquet 先例中只重校價格、不動 guard 的取捨](2026-11-16-floquet-kept-price.md)；[ADR-0078〈內部允許實質耦合，dispatch 擁有決策知識〉](../adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)記比價的責任。

## 後記：加入 DRAG lab 訓練點

第一版用 25 ns 的 0.12 與 100 ns 的 0.24 線性內插，區間外用端點值；各種包絡和 frame 共用。當時要求 DRAG 與 flat-top 兩個 lab 留出窗各自落在 0.5 至 2 才繼續預篩，失敗不拿留出資料重擬。六組訓練比值不能替兩個留出窗驗收。DRAG lab 留出窗的估價／實測只有 0.474。相同 key 的原 DRAG 訓練窗和 lab 連段各量 apply，分別為 2.533 與 3.279 thread CPU 秒，差約 30%。兩個窗並非只改入口態的對照，不能據此隔離原因。

使用者保留原六組，加上這個 DRAG 窗。更新後取兩端可行係數區間的幾何中心，25 ns 為 0.0891，100 ns 為 0.412，仍線性內插與限制端點，不為不同 frame 或包絡各定係數。原 flat-top lab 若估價／實測比不在 0.5 至 2，就停止，不再擬合。

上述數字只比較 apply 成本和估價，未驗完整序列的速度或精度。設計依據為 `77dfb3450`；原始收據與工作檔未入庫，本文沒有記量測 commit。
