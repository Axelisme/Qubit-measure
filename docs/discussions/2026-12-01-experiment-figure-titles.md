---
date: 2026-12-01
status: active
superseded_by: null
related:
  - 2026-12-01-range-find-static-analysis.md
  - ../../zcu_lab/v2/figure-style.md
  - ../../zcu_lab/v2/onetone/range_find/guide.md
basis:
  repo: [2880e7b72]
  external: none
---

# 實驗圖標題只寫實驗名稱

## 結論

使用者選擇改寫 [figure-style R6](../../zcu_lab/v2/figure-style.md#r6用操作員的物理用語)。
標題寫實驗名稱，可加重要分析結果，例如 `T1 · T1 = 35.2 ± 1.1 µs`。
同一實驗有多張圖時可寫圖的用途，例如 `One-tone spectrum · Complex fit check`。
量與單位留在軸標；多 tone 的 panel 仍標 qubit 或 resonator 名。
Range find 的 Live 和 Analyze 都改用 `One-tone range find`。

## 問題

當時的 R6 要求標題依序寫實驗、目標和量。Range find 圖因此在縱軸已有幅值的情況下，仍在標題寫 IQ magnitude。
使用者問：「为什么要重复你轴上就可以直接看到的讯息呢？」

## 考慮過的選項與比較

改寫 R6 可消除重複，同時讓標題留出空間給讀者要找的實驗結果。用實驗名稱當標題時，軸標、色棒與 panel 標名仍各自交代物理量和對象。
另一個選項是只准 range find 例外。維持原規則則不用處理其他實驗的標題。

使用者說：「那应该要修改那个 figure style， 那个 figure style 怪怪的，应该标题就是标明实验的名称的概念，然后如果有一些重要的分析量，可以也写在标题，大概这样就可以了吧。」
對具體改寫及多張圖可加用途答：「那就采用推荐吧。」

## 被否決的選項與理由

- 只改 range find 會讓其他圖繼續重複軸標。問題出在共用規則，此處不設例外。
- 沿用原 R6 會繼續要求在標題重述軸上已可讀的量。
- 多張圖只靠檔名區分，離開檔案清單後，同一實驗的各張圖仍會同名。

## 留下的問題

本次只改 range find 的 Live 與 Analyze。其他實驗依舊規則所寫的標題留待後續清理。

## 依據

以 `2880e7b72` 的 R6 與 [range find 分析圖改版討論](2026-12-01-range-find-static-analysis.md) 為起點。
使用者看過改版草圖後裁定。原始草圖未入庫。
