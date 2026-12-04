---
date: 2026-12-04
status: active
superseded_by: null
related:
  - 2026-10-13-measure-form-redesign.md
  - 2026-11-20-experiment-naming-and-display.md
  - 2026-11-22-two-qubit-native-axis-cutover.md
basis:
  repo:
    discovery: 43b169fed855682a99f863c81bb4f3d117f6a0d6
    catalog_baseline: 2658b7de0fe6590e82e7799223ac84bdebebc678
---

# Lab 實驗不再提供首發等待欄位

## 結論

Lab 移除首發等待欄位，Program／QICK 保留 `initial_delay`。一般實驗沿用 builder 的 1.0 µs。確定不用等待的實驗可在取數程式傳 0.0 µs。首發等待不再跟 `relax_delay` 連動。規則與舊檔處置見 [ADR-0069〈首發等待屬於 Program〉](../adr/0069-experiment-core-and-frontends.md#首發等待屬於-program)。

## 問題

使用者指出，QICK 能指定首發等待，不代表實驗應公開這項設定。在開工基線 `2658b7de0`，用合成 point 與 alias 離線產生整個 Measure catalog。116 個入口中，22 個表單顯示該欄位，14 個入口在實驗 cfg 宣告但表單隱藏它。另有讀出鏈並未宣告這個欄位，卻把每發後等待用在第一發前。

## 考慮過的選項與比較

只藏表單欄位，能去掉操作旋鈕，卻不阻止 Notebook 或 workflow 傳入，也不阻止新檔保存它。從實驗 cfg 移除，才能讓所有入口遵守同一規則。這沿用 [Measure Form 從 cfg 推導](2026-10-13-measure-form-redesign.md) 的先例，不要求框架特判這個欄位。

刪欄位後，可沿用 builder 預設，也可把首發等待一律改成零。受影響的實驗原先用 1.0 µs 作為欄位預設；沿用 builder 預設保留這個時序，個別實驗仍能在取數程式指定零。

舊檔可另加 reader 還原歷史 cfg，或沿用 [Two-qubit 欄位改名的先例](2026-11-20-experiment-naming-and-display.md)，升 cfg major，只讀相容的結果與 metadata。這次只移除設定欄位，不同於 [Two-qubit Native 軸切換](2026-11-22-two-qubit-native-axis-cutover.md)：不改 tag、變數或軸。

## 被否決的選項與理由

不保留隱藏欄位、不加同義欄位，也不保留 `initial_delay=cfg.relax_delay`。操作員調整每發後的等待時，不應順帶改到第一發。拒絕整批改成零，因為刪除 cfg 欄位不需要改掉既有的預設時序。

不加舊 cfg reader、alias 或遷移。若去掉舊 key 後用新版預設驗回 cfg，會失去當時實際指定的等待值，也無法保證新版 Analyze 適合該設定。

## 留下的問題

舊檔的 Result 相容時仍能用新版 Load。需要歷史 cfg 的 Analyze 用能還原該 cfg 的舊版。這次不改寫既有量測檔，也不打包舊版環境。

## 依據

使用者在 2026-12-04 說：「initial_delay我的態度是雖然最底層qick支援，但我沒有要讓實驗使用這個欄位的意思，不該出現在cfg裡。」

對舊 cfg 的處置及零等待例外，使用者答：「1採用建議 2對於不想要inital_delay的實驗自己在內部寫死值，對外不曝露cfg欄位。」對採 builder 預設及解除連動，使用者答：「3採用建議 4也移除，這應該是實作bug」。對解除連動後沿用 1.0 µs，使用者答「可以」。原始討論與盤點工作檔未入庫。
