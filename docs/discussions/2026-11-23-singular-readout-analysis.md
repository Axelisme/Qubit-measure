---
date: 2026-11-23
status: superseded
superseded_by: 2026-11-23-singular-matrix-as-absent.md
related:
  - ../adr/0092-experiment-figure-presentation.md#三種分析生命週期
  - ../adr/0074-flat-readout-module.md
  - 2026-11-22-fastflux-distortion-fit-failure.md
  - 2026-11-22-figures-only-analyze.md
basis:
  repo_commit: 563c5abffd3580b18aa3ff2866e6a8d64b365926
  external_sources: none
---

# 一維讀出校正無解時保留分類比例

## 結論

2026-11-23，designer 依夜間可代作方向裁決、事後待使用者覆核的授權決定：保存的讀出矩陣若奇異，或反解把有效點變成非有限值，六個一維 circle 入口只畫同次 Run 的 G/E/Other 分類比例。這不是使用者的裁定；同日[使用者改為與無矩陣相同的路徑](2026-11-23-singular-matrix-as-absent.md)，不再限定只出圖。

## 當時為什麼只出圖

Load 不重播 Live，Analyze 在求解失敗時又會在畫圖前中止。例如重開 T1 with tone，保存的矩陣可能連兩種準備都分不開，操作員因此看不到兩種準備隨曝光時間的分類趨勢。保存格式允許有限但不滿秩的矩陣，有些矩陣也會把有限輸入解成非有限。改成較清楚的 Analyze 失敗訊息，雖比直接丟 NumPy 例外易讀，仍沒有新圖可替換同源的舊分析。

代裁範圍是 MIST frequency、gain、preparation frequency，reset check、Single-shot T1 與 T1 with tone。各入口需自行保留座標與分支。圖標 `classified fractions` 並說明 `Readout correction unavailable`，log 記數值原因。圖是已分類的 shot 比例，不是原始 IQ、純態布居或新校準樣本。沿用 [figures-only 發布](2026-11-22-figures-only-analyze.md)：呼叫回 `None`，GUI／MCP 保留同次採集行，[按操作查詢的數值摘要為 `{}`](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)，沒有 fit、reset 統計或沿用的 Writeback。完成只表示發布圖。

點有限就保留未截斷的點；只有 SEM 不有限就省掉該棒，不按條件數設門檻。原本缺測不是溢位，原本沒有矩陣仍走既有路徑。偽逆、live library 或把分類比例當校正值，都會換掉估計量或來源。當時沒找到需要程式解碼的新狀態，未加 RPC 結果型別。

## 為什麼不把 centroid3 一起改

一維 Raman（frequency、gain）、STIRAP delay 若改成空數值摘要，既有兩個具名 recipe 無法按原型別消費。只翻譯錯誤也不出圖，還要把 Raman 一維、二維錯誤分開。當時保留這些入口與二維分析的原契約；兩個 recipe 失敗後仍嘗試保存 counts，不把失敗改成成功。當時沒找到需要改 centroid3 recipe 契約的呼叫者，留待有診斷需求再定具名結果；後來[另定無校正分類圖和摘要](2026-11-23-classified-raman-stirap-analysis.md)。

## 依據

使用者對有限點、可估棒及[圖上報事實、不報寫回建議](2026-11-23-inverted-error-bars-and-figure-facts.md)的裁定提供原則，不等於選了這條 fallback。當時也沿用使用者對分析與寫回的隔離：「分析是客觀的，可以有擬合品質之類的，完全不知道寫回的概念，這是有意的認知隔離。」[ADR-0092 的三種分析生命週期](../adr/0092-experiment-figure-presentation.md#三種分析生命週期)說明既有發布分工；[ADR-0074 的 saved cfg 校準來源](../adr/0074-flat-readout-module.md#classifier-隨-readout-保存)也照舊。與 [Fast-flux 頻譜擬合失敗](2026-11-22-fastflux-distortion-fit-failure.md)不同，分類比例只用各點 counts，不倚賴失敗的反解或跨列參考。當時調查及分辨奇異、近奇異有限解和溢位的驗算未入庫。
