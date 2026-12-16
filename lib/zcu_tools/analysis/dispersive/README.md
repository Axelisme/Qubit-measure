**讀者：** framework-dev、lab-author。準備 one-tone 譜，並判斷自動搜尋的 dispersive 參數是否可用。

# 色散分析

| 要做什麼 | 入口與結果 |
| --- | --- |
| 整理原始 IQ | [`compute_preprocess`](preprocess.py) 接受 flux、GHz 頻率和 `(n_flux, n_freq)` 複數訊號。`PreprocessResult` 提供逐列正規化的 phase difference、delay 診斷與共振頻率的中位數，可作為後續搜尋的起點。 |
| 給一組參數打分 | [`sample_score`](autotune.py) 在每個 sample flux 算出 qubit 分別處於 g、e 時的預測讀出頻率，取兩處正規化 phase difference 的較大值，再對 sample flux 平均。查詢在譜外時用邊界值。 |
| 建議參數 | [`auto_tune`](autotune.py) 需要非空 sample flux、前處理影像、目前值與參數 bounds，回傳候選 `(g, bare_rf)`，單位 GHz。函式不接受候選為正式 fit，也不寫檔。 |

單一亮帶就能提高分數，即使 `bare_rf` 收斂，`g` 仍可能停在 bound。用預測線與原譜核對兩個分支，不從高分判定 `g` 可辨識。

前處理的逐列電延遲精修使用自己的圓擬合，但與 [fitting 的電延遲分支](../fitting/README.md#電延遲與共振背景)共用 alias 對齊。[`predict_dispersive_at`](predict.py) 以固定解析度呼叫 [fluxonium prediction engine](../../simulate/fluxonium/README.md#predictionpy--fluxoniumprediction-engine)。

[ADR-0072〈分析 app 的 entry/component owner〉](../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner) 區分數值計算與工作檔、元件寫入；[Dispersive GUI](../../gui/app/dispersive/README.md#quick-start) 說明怎麼查看與接受候選。
