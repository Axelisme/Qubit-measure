**讀者：** lab-author。查讀出時序的表單、分析與寫回。

# Lookback 實驗

要量飛行時間，從 [Lookback 操作指南](guide.md) 查設定與判圖。要改 adapter，見[表單與寫回](#表單與寫回)。

## Lookback

Lookback Result 是 us time axis 與 complex signals，cfg 由 RunRecord 保存，run 用 decimated Schedule。
`LookbackAnalyzeOptions` 預設 `ratio=0.3`、`smooth=None`。只有指定 `smooth` 才先對複數訊號做高斯平滑。分析從振幅峰往前找最後一個低於門檻的樣本。
Analyze 可接受 cfg=None，回只有 predict_offset 的 LookbackAnalysis，發布 fit；預設 saver 拒絕缺 cfg。
Native major 4 把 `Time`（秒）和一維複數 `data` 分開保存。Load 可讀 major 3，將時間還原為 µs，保留原取樣時間與缺測 NaN。Labber 仍使用 `Time`（秒）和複數 `data`。Notebook 使用共用 NotebookAdapter，以 RunRecord 保存結果。

## 表單與寫回

Lookback 的 Form 不提供 Reset 與 Init pulse；core 保留兩欄。

Lookback FIT 只輸出 predict_offset scalar，具名 fit 另由 Plots 發布；[GUI](gui.py) 預設 `ratio=0.1`、`smooth=1.0`，將到達時間（µs）提案寫入 `$resonator.time_of_fly`。
