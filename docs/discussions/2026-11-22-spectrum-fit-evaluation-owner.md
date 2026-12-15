---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/analysis/fitting/README.md
  - ../../lib/zcu_tools/analysis/fitting/spectrum.py
  - ../adr/0085-numerical-fitting-owners.md
  - ../../zcu_lab/v2/figure-style.md
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  implementation_baseline: b3d508a0d
  external_sources: none
---

# 頻譜擬合模型的求值歸 fitting

## 結論

2026-11-22，designer 代裁讓 `SpectrumFit.evaluate` 用同一次擬合的係數在窗內 MHz 座標求值，Two-tone 的 `FreqExp` 與 `ChainExp` 各選自己的 200 點繪圖網格，保留原觀測點。當時未經使用者覆核，不因此改寫 ADR-0085。[Fitting README 的窗口與求值契約](../../lib/zcu_tools/analysis/fitting/README.md#peak-candidates)和 [`SpectrumFit.evaluate` 的 docstring](../../lib/zcu_tools/analysis/fitting/spectrum.py)說明座標限制。

## 為什麼不由實驗重建模型

原先模型值只算在擬合輸入的位置；局部窗口可能只有十幾點，畫起來像把觀測點連在一起。插值不等於用 Lorentzian 或 sinc 的擬合係數求值。把係數交給實驗也做得到，但兩個 caller 都要辨認模型、配對參數並驗證窗口，當時沒有 caller 要拿係數做其他事。若由 fitter 決定密網格，又會把呈現政策搬進數值工具。

所以 fitter 保留同次係數，不為畫圖再擬合；實驗仍決定網格與呈現，保留原觀測點。Freq 沿用局部峰窗口，Chain 沿用中點窗口，選峰政策不變。這和 [ADR-0085 的實驗責任](../adr/0085-numerical-fitting-owners.md#實驗保留的責任)一致；[圖形規範 R2](../../zcu_lab/v2/figure-style.md#r2同時畫量測點與密網格的-fit)說明為什麼要同時畫觀測點與密網格。

## 核對與邊界

當時的實作見 `b29a41f78` 的 `zcu_lab/v2/twotone/freq/core.py` 與 `zcu_lab/v2/twotone/chain/core.py`（後者已刪）。兩套核對用的 81 點輸入分別是 Freq 的合成 IQ 與 Chain 的合成統計量，不是現行單元測試的前後圖。當時以它們核對擬合估計、原觀測點、窗口與 200 點輸出。前後圖和 fixture 未入庫。[數值接縫測試](../../tests/analysis/fitting/test_spectrum.py)可核對求值行為，不是當時兩個實驗的前後比較。這次不承諾窗外預測，也不新增係數格式；有實際需要讀係數的 caller 才比較是否公開。
