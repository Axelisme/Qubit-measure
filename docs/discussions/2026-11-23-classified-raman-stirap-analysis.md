---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#報告只寫本次做了什麼
  - ../adr/0074-flat-readout-module.md#classifier-隨-readout-保存
  - 2026-11-23-singular-matrix-as-absent.md
  - 2026-11-20-recipe-report-polish.md
basis:
  repo_commit: d7911319985a4bfe17aec50b7ecb60953caa88b0
  external_sources: none
---

# 無校正的 Raman／STIRAP 分類圖與摘要

## 結論

2026-11-23，使用者裁定 Raman GF 的 frequency、gain 和 frequency × gain，以及 STIRAP 的 delay、amplitude、detuning，沒有可用校正時從原存 g/e/f counts 出分類圖與具名摘要，不新增 Writeback。摘要只報當次有使用的矩陣診斷；STIRAP 另用具名欄位報未校正的分類 f 峰，不改校正峰的量義。

## 為什麼接受無校正 Analyze

Run 要有指定 ADC 的 centroid3 才能分類。Analyze 收到的 counts 已分類，原本沿用 Run 的查找方式，缺 classifier 或矩陣奇異會在畫圖前中止。要落實[無矩陣等價](2026-11-23-singular-matrix-as-absent.md)，在 saved cfg 合法完整的前提下，合法缺 classifier、矩陣奇異或原有效點反解成非有限值都走同一條未校正路徑。後兩者各記一筆 warning，合法缺席不記異常。

只在 reader 判斷會漏掉反解溢位，逐點遮掉又不等同整次未校正。因此由 reader 判定奇異、數值 owner 查實際解。不從 counts 猜 Raman mode、不重分類、不用偽逆。錯型、錯 ADC、無效 cfg 或原資料不合法仍拒絕；Run 的分類要求不變。成功且有限的校正仍照原先的[不截斷估計與可估 SEM](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)。

## 為什麼分開兩個峰

只出圖會讓 recipe 重新找一次峰；原欄位再加 `basis` 則會讓既有讀者誤把分類比例當校正結果。當時選的是無校正才報分類峰，讓 recipe 可找下次細掃的位置。圖、摘要與 recipe 共用首個有限最大點，沒有有限峰就不報。[STIRAP 的現行選峰](../../zcu_lab/v2/twotone/stirap/_population_peak.py)按掃描陣列的取數順序處理並列值，最快的取數軸在最後。成功校正時不另外報分類峰，這次不需要比較兩個峰。[Recipe〈讀出調參〉末段](../../zcu_lab/recipes/README.md#讀出調參)列四個 recipe 現行的峰欄位、比例和座標。

沒校正就讓[分析的三個矩陣診斷](../../lib/zcu_tools/analysis/README.md#子模組)留 null。原矩陣還在 saved cfg，異常原因在 log；當時沒有程式讀者要自行區分缺席與失敗，不保留未用矩陣另加狀態，也不拆成兩個物件。若日後需要，再依 [ADR-0092 的報告原則](../adr/0092-experiment-figure-presentation.md#報告只寫本次做了什麼)加具名狀態。

## 依據

原始問答未入庫。沿用[原 recipe 報告對校正 f 峰的定義](2026-11-20-recipe-report-polish.md)，由 recipe 轉出分析 owner 的結果。[ADR-0074 的分類器來源](../adr/0074-flat-readout-module.md#classifier-隨-readout-保存)仍約束 Run；這次不要求 Analyze 為已分類的資料再找分類器。
