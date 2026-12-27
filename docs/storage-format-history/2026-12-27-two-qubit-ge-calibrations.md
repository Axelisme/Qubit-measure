**讀者：** operator、lab-author。比對 Two-qubit single-shot GE 的分析檔與校準。

# 雙 qubit GE 的分析摘要保存完整分類器

`two_qubit/singleshot_ge` 在 `analysis/*.json` 的 `summary.qubits` 依 Qubit1、Qubit2 的順序寫結果。原本每顆的 `radius` 和 `confusion_matrix` 放在各自的結果物件頂層。現在每顆成功的結果用 `classifier` 保存完整校準。Circle 記錄中心、半徑和 3×3 矩陣，linear 記錄角度、門檻和 2×2 矩陣。失敗的位置仍是原因文字。

兩顆都成功時，`summary.matrix` 依 gg、ge、eg、ee 的順序保存實測比例。只要任一顆用 circle，最後一欄就是 Other；兩顆都用 linear 時沒有這一欄。

Run 保存的逐發 IQ 與 cfg 版號 1.0 不變。舊 Run 可直接 Load 並重新 Analyze 產生新摘要，不必轉檔。Library 寫回沿用既有的 circle 與 linear 格式，每個 tone 只存一種校準。
