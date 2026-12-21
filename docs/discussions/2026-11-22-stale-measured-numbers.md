---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-16-acquire-wall-analysis.md
  - 2026-11-16-shared-simulator-measurement.md
  - 2026-11-22-ftf-projection-weight-floor.md
basis:
  repo_commit: 7f43d78d6b4098655398c3f07d3dd234bc2e26f7
  external_sources: none
---

# 舊實測數字當現況

## 結論

2026-11-22，使用者決定同時修引用及 telemetry：當時把量測來源與新鮮度要求寫進 CLAUDE.md〈文檔組織與搜尋〉，並讓未完成列尚未到達的階段寫 `null`。實際量得的零照留，commit 與 dirty 由呼叫端提供。現行引用規則後來移至[文件規範〈實測數字〉的引用與舊裁決核對規則](../documentation.md#實測數字)；量測版本與 dirty 標記的責任見 [ADR-0097〈Debug 接線〉](../adr/0097-simulation-environment.md#debug-接線)。

## 裁決前的四個案例

- `chain/freq` 的 325.150 s 是 `4a2dea8` 的 materialize 總和，輸入為 `ftf-demo/initial`、`time_scale=0`、3 workers、11 點、187 輪。派研究時沒帶版本與範圍，將它當作現況瓶頸。兩份調查與一次小型 profile 才查出 `b6bdb8024` 已加入 raw plan 重用。小型 profile 沒有重測這個原場景。
- 同批 `chain/t1` 和 `chain/len_rabi` 都在 360 s 的 Run 期限逾時。兩列 `complete=false`，卻把 `materialize_wall_s=0.0` 讀成沒有 raw 工作。兩個 reducer 都需要 raw，但當時未走到該階段。舊 writer 不能區分未到與量得零。
- Heralded RB 的 74.3% 來自 `666eb48`：Round 20 ready cfg、`low-snr.yaml`、seed 123、1 worker、`time_scale=0`，是 CPU DP5(4) 的 1,440 條雙 tone span 佔 20 格編譯加取數總耗時的比例。後續投資選項仍用了舊工作量：從同一來源外推到 8–16 seeds、depth 8 的完整 RB 為 5–13 h，不是實測。另一輪調查才標為失效。原收據未入庫，當時沒有新版完整 RB 的實測可替代。
- Projection floor 升級清單還把舊 history 模型的原表單首點列為未驗證，因而退回重送。引用前沒有查取代紀錄。Designer 後來代裁改驗 Markov 模型的 `chain/amp_rabi` 同一首點，舊 history 模型的例外不再適用。見 [Markov 模型怎麼驗這個點](2026-11-22-ftf-projection-weight-floor.md#markov-接替後驗的是什麼)。

## 為什麼先修資料

派工前沒有比對量測後的程式改動，舊數字才被當成現況。只訂引用規則，仍不能從失敗列辨認某一個零的含義。[Acquire wall 討論末尾 2026-11-22 的後記](2026-11-16-acquire-wall-analysis.md)記錄如何區分未到階段與正常返回的不需階段；[family 量表的共用計時討論](2026-11-16-shared-simulator-measurement.md)是保留實測零的先例，不是 acquire writer 的契約。裁決也沿用 [ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e) 的量測範圍，不拿小型 profile 代替整列重測。

本次不回填歷史資料、不訂通用戳記，也不新增 freshness gate。若再把過時數字當現況用來派工、裁決或驗收，就加固定戳記及檢查腳本，列出量測後碰過受測路徑的提交。各讀取端拒讀舊值的比對成本最高，因為每端要先定義比對範圍：[Run 續跑](../../tools/simulation-run.md#實驗-run-牆鐘)比 commit 與 fixture，[family 摘要比較](../../tools/simulation-benchmark.md#single-scenario-remeasurement)比場景 fingerprint。

原始收據、調查及問答未入庫，也沒有把缺收據的人工成本換成耗時。寫入端的欄位契約見[共用 acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)；讀取這些欄位及續跑時比對版本與輸入的方式見 [Run 牆鐘工具](../../tools/simulation-run.md#實驗-run-牆鐘)。
