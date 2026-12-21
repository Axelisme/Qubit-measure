**讀者：** lab-author。查讀出時序的表單、分析與寫回。

# Lookback 實驗

## Lookback

Lookback Result 是 us time axis 與 complex signals，cfg 由 RunRecord 保存，run 用 decimated Schedule。
LookbackAnalyzeOptions 預設 ratio=0.3、smooth=None，先對 complex signals 作 Gaussian smoothing，再從 magnitude 峰向前找最後低於門檻的 sample。
Analyze 可接受 cfg=None，回只有 predict_offset 的 LookbackAnalysis，發布 fit；預設 saver 拒絕缺 cfg。
Time 盤上仍為 seconds，Notebook 使用共用 NotebookAdapter，以 RunRecord 保存結果。

## 表單與寫回

Lookback 的 Form 不提供 Reset 與 Init pulse；core 保留兩欄。

Lookback FIT 只輸出 predict_offset scalar，具名 fit 另由 Plots 發布；GUI ratio0.1／smooth1.0 與 timeFly writeback 不變。
