---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫
  - 2026-11-23-mist-single-trace-observable.md
  - 2026-11-23-inverted-error-bars-and-figure-facts.md
  - ../../zcu_lab/v2/mist/power_dep/single_trace/guide.md
basis:
  repo_commit: bcf894607f02a0a500b490a7740db1769fe13979
  external_sources: none
---

# MIST 距離的一階誤差棒

## 結論

2026-11-23，使用者裁定 MIST single trace 的距離要畫同批 shot SEM，便於在 Live 判斷是否早停。改用 summed acquisition，以同一組六矩算平均 IQ 和它的抽樣不確定度，Live 與 Analyze 用同一估計。這取代[前次不畫棒、不改取數與存檔](2026-11-23-mist-single-trace-observable.md)的部分；平均 IQ 位移與原參考不變。

## 為什麼傳遞共變異

畫的是點的平均 IQ 到複數參考的距離，不是把每發距離取平均，因此不能直接套逐發平均的 SEM。改成有號投影也會換掉觀測量。若用各輪均值估輪間 SEM，至少要有兩輪、還要存各輪均值，算的是另一種變動。只留中心則不能在採集中判斷當批抽樣誤差。

非零距離沿差向量方向傳遞點與參考的平均值共變異，還要扣除兩者的交叉項。預設參考由開頭一段掃描點共同算，參考集內的點與它不獨立；只有一個參考點時，它和自身的差恆為零。明填 `g0` 則視為精確。恰零沒有徑向方向，用完整差值共變異中變異最大的方向取 SEM。[MIST 讀圖指南](../../zcu_lab/v2/mist/power_dep/single_trace/guide.md#read-the-figures)列預設參考的範圍及零距離的讀法；[`_distance_sem`](../../zcu_lab/v2/mist/power_dep/single_trace/core.py)保留差值共變異的交叉項係數及參考集權重。[analysis〈逐點 shot SEM〉](../../lib/zcu_tools/analysis/README.md#逐點-shot-sem)查六矩與共變異的數值契約。

## 保存與限制

此次只為 Native 增加選存的 `iq_moments`，不改 Labber 的單一 log 契約。只有平均 IQ 的舊檔仍畫距離、不補棒。跨輪合併的矩不能拆出輪間均值變動，見[第一層誤差棒的合併矩取捨](2026-11-23-errorbars-tier1-saved-stats.md#為什麼分批)。一階近似在近零處可能偏小，不能拿棒作顯著性判準。

## 依據

以候選 `bcf894607` 為當時依據，原始問答和離線驗收未入庫。這次延伸[一維反演量的一階傳遞](2026-11-23-inverted-error-bars-and-figure-facts.md)；現行共用規則見 [ADR-0092〈能推導的誤差棒都畫〉](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)。
