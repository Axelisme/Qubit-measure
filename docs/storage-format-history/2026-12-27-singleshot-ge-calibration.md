**讀者：** operator、lab-author。比對 Single-shot GE Post-Analysis 的分析檔與讀出校準。

# Single-shot GE Post 保存完整分類器

`singleshot/ge` 的 Post-Analysis 在 `analysis/*.json` 的 `summary.classifier` 寫入完整 circle 或 linear 校準，並在 `summary.condition_number` 保留矩陣的條件數。舊摘要把半徑、觀測比例和矩陣診斷放在 `summary.confusion`。新摘要把矩陣放在 `summary.classifier.confusion_matrix`；觀測比例和準備布居仍顯示在 Post 圖中。

Run 的 raw IQ 與 cfg 格式不變。舊 Run 可照常 Load，再做 Primary 和 Post 來產生新摘要，不改寫舊分析檔。Library 沿用既有的 classifier 格式，每個 readout 只保存一份。Mux GE 的分析檔不變。
