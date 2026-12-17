---
date: 2026-11-21
status: superseded
superseded_by:
  - 2026-11-22-ftf-projective-markov.md
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulators/ftf/environment/README.md
  - lib/zcu_tools/simulators/README.md
basis:
  - "repo@086e9ff124dfd89a4529b9c5ac22c608535d54c8：整合所依據的 FTF 列身分與 capture 實作"
---

# FTF projective 列身分與失敗定位（history 表示已取代）

## 結論

Designer 在使用者授權下決定由 FTF 提供穩定列 ID，以單次 preparation 為碰撞檢查範圍，並用 capture 保存列來源。當時仍待使用者覆核。

當時的列身分是原始掃描點與依序投影出的 history。[Markov chain 的裁定](2026-11-22-ftf-projective-markov.md)取代了舊 history 表示；現行列來源與診斷見 [FTF 的 cavity drives 與失敗訊息](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)；現行 capture 欄位見 [FTF debug capture](../../lib/zcu_tools/simulators/ftf/environment/README.md#debug-capture)。本篇只記舊 history 設計怎麼處理身分。

## 為什麼不是批內序號

同一點、同一 span 的 histories 當時一起交給 Engine，每批從 0 編號。兩個原點的整批數值若相同，Engine 會得同一 content digest，路由用量漏算第二批。`NoValidKernel` 與 capture 也只看到批內 ID，無法定位哪個原點或 history 失敗。

FTF 已有原點和 history，Engine 也已接受呼叫端的點 ID，因而不用新增 Engine 公開 row-provenance API、把 preparation key 當身分或重做用量。FTF 從 SHA-256 取 63 bit，符合 Engine 非負 int64。相同的原點與 history 跨輪、跨 preparation 保持同一 ID。FTF 檢查該次 preparation 的所有點和 span；若兩組撞到同一 ID，就以 `ValueError` 指明組合，不合併或回部分結果。FTF 將原點、絕對 span 與 history 放入 `metadata.ftf.projective_spans`，先依 `capture_id` 對準 Engine 呼叫，再以點 ID 查一列，通用 manifest codec 不變。

## 為什麼只查一次 preparation

同一份 routing history 可跨 preparation、acquire，甚至跨 model source。FTF acquire 若保留跨輪對照，狀態會隨輪次及 history 成長，仍抓不到跨 acquire 的碰撞。改由 routing history owner 持有才能覆蓋整個使用期間，卻要擴張 Engine 或加共用 owner。有界可逆編碼不需碰撞對照，但會無故限制點數或 history 長度。單次 preparation 已能在同次計算混用前報錯，不必保留跨 preparation 的狀態。

跨 preparation 的碰撞只有在不同組合的 ID 相撞、且整批其餘輸入逐位相同時，才會讓 Engine 將第二批視為重複輸入，少計一次。這可能影響選路，不會改當時用來驗 density 的精度預算。按均勻雜湊估計，一百萬個不同組合至少撞一對的機率上界約 `5×10⁻⁸`，不是用量少計的機率。當時留下三個重查條件：實際發現跨 preparation 碰撞、Engine 以點 ID 識別結果或快取而讓碰撞不只影響計數、單份 routing history 的不同組合數接近 `2³¹` 而須重估風險。

當時 FTF 只供應列 ID，不另維護一份用量紀錄，也不替 Engine 選路。[Evolution 說明為何輸入去重會影響攤提與選路](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)。[共用 debug capture](../../lib/zcu_tools/simulators/README.md#debug-capture)說明 manifest 及發布。原始代裁工作檔未入庫。
