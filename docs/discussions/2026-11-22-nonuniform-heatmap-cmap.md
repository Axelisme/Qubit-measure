---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/experiment-authoring.md#圖的建立顯示與更新
  - ../../zcu_lab/v2/support/live.py
  - ../adr/0072-module-boundaries.md#即時圖工具與機制
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  external_sources: Matplotlib 3.11.0
---

# 非均勻熱圖在建構時選色盤

## 結論

2026-11-22，designer 選擇讓 `live_heatmap` 在建構時收已註冊的 Matplotlib 色盤名，預設仍是 `RdBu_r`。原先晚設 `viridis` 的五個實驗改在建構時選色，不改色棒、座標、資料更新或其餘設定。使用者翌日覆核。

## 為什麼得在建構時選

Matplotlib 3.11.0 的 `NonUniformImage` 裝資料後拒絕改色盤。Helper 建立圖時已裝入全 NaN 的 2×2 佔位資料，把 setter 提到第一次 leaf 更新前仍太晚。當時讓原建構器先選色盤，均勻與非均勻熱圖的參數同義；未註冊的名字由 Matplotlib 拒絕，不把圖掛到 axes。例如 [CKP 的繪圖入口](../../zcu_lab/v2/twotone/ckp/core.py)當時保留不等距座標和 0–1 色限。

刪掉 setter 而用預設會悄悄換掉五個實驗的配色。每個 leaf 自建 artist 則要重做降序軸、NaN、色棒和更新。先交還未裝資料的 artist 會給呼叫者多一道時序限制；只為改色也不必換成 `pcolormesh`。這是 lab 可選的繪圖工具，不是框架政策。

## 依據與限制

不增加後設色盤 API，也不承諾接受任意 `Colormap` 物件。[作者指南的建圖接縫](../../zcu_lab/v2/experiment-authoring.md#圖的建立顯示與更新)有用法。當時以 Agg 公開介面驗兩模式、錯名、升降序、缺值、色限及更新同一 artist，另用實驗公開 stage 驗圖。原始對照圖未入庫。原尺寸圖的查驗不能代替 Data／Save pane 驗收。
