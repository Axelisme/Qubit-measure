---
date: 2026-12-01
status: active
superseded_by: null
related:
  - 2026-12-01-range-find-static-analysis.md
  - ../../zcu_lab/v2/figure-style.md
  - ../../zcu_lab/v2/onetone/range_find/guide.md#read-the-figures
basis:
  repo: [2880e7b72]
  external: none
---

# 實驗圖標題只寫實驗名稱

## 結論

2026-12-01，使用者決定改 [figure-style R6](../../zcu_lab/v2/figure-style.md#r6用操作員的物理用語)：標題以實驗名稱為主，可補重要分析結果或同一實驗各圖的用途。本次只把 range find 的 Live 與 Analyze 改為 `One-tone range find`，其他舊標題留待清理。

## 為什麼改共用規則

舊 R6 依序要求實驗、目標和量，讓 range find 標題重複縱軸已有的 IQ magnitude。使用者問：「为什么要重复你轴上就可以直接看到的讯息呢？」沿用原規則或只准 range find 例外，其他圖仍會重複。改規則後，量和單位由軸標或色棒交代，多 tone 的各 panel 仍標 qubit 或 resonator。

多張圖若只靠檔名區分，離開檔案清單後就只剩同名圖。因此使用者同意在標題加用途。R6 列了標分析結果及用途的例子。

## 依據

以 `2880e7b72` 的 R6 與 [range find 改靜態圖的討論](2026-12-01-range-find-static-analysis.md)為起點。使用者看過改版草圖才裁定；原始草圖未入庫。
