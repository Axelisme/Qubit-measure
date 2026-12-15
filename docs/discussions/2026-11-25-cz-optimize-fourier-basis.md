---
date: 2026-11-25
status: active
superseded_by: null
related:
  - 2026-11-24-cz-optimize-search-space.md
  - 2026-11-24-cz-optimize-native-labber-format.md
basis:
  repo: 13aa91a3c25169d7ed003e0b187e71c1cad5cf85
  external: null
---

# CZ 最佳化搜尋 FAST-DRAG 權重

## 結論

2026-11-25，使用者選擇讓普通與 heralded CZ optimize 用前三個傅立葉諧波構成 I，Q 由 I 的解析導數乘 β / (2π) 得到。CMA 搜尋兩個 I 權重比例、β、共同場倍率和兩個 local Z。評估 0 仍原樣播放校準 pulse。FAST-DRAG 起點直接用設計權重與 β，不必擬合樣本。

## 為什麼改掉樣條節點

使用者指出，原來的自然樣條讓 I 在端點歸零，不保證一階導數為零，而 FAST-DRAG 刻意讓一階導數為零。改用 clamped spline 可以約束端點斜率，但仍需擬合起點，節點也不對應諧波。保留自然樣條則連端點斜率也無法保證。傅立葉方案兼顧兩個需求，使用者因此選它。

Q 也曾考慮用獨立的 sine 權重。使用者選擇保留 FAST-DRAG 的形式，只優化當中有用的參數，不花迭代次數在 Q 的額外自由度。這讓 I 兩端的值和斜率都為零，Q 兩端只保證值為零。

所有 I 權重同比放大時，Q 也同比放大，複數峰歸一後不會留下這個變化。實作固定起點絕對值最大的有號權重，只搜尋另外兩個權重相對它的比例。三個諧波保留原 FAST-DRAG 的頻譜設計，不加更高階權重。一次 Run 的座標不會跨過固定權重等於零的形狀。

## 檔案與驗證

[前次的等長 arb 與評估 0](2026-11-24-cz-optimize-search-space.md)沒有改。[結果用具名欄位的決定](2026-11-24-cz-optimize-native-labber-format.md)也保留，但欄位換成重建後的三個 I 權重與 β，所以重畫不依賴起點選了哪個固定項。舊的 `i_knot_*`、`q_knot_*` 不能用新定義解讀。Native tag 加上 `fourier-v2`，依[只有模擬測試資料時的舊格式裁決](../adr/0069-experiment-core-and-frontends.md#只有模擬測試資料時的舊結果格式)拒讀舊檔，不做遷移。

原離線 FAST-DRAG 用有限差分計算 Q，端點的單邊差分會留下小幅非零值。CMA 起點改用解析式，評估 0 仍用原資產樣本。離線 probe 可比較起點和候選的頻譜，不能驗閘保真度。原裁決和離線樣本未入庫；[操作指南](../../zcu_lab/v2/two_qubit/cz_optimize/guide.md)列播放與載入欄位，[共用波形模組](../../zcu_lab/v2/support/cz_optimize_waveform.py)定義包絡與起始權重。
