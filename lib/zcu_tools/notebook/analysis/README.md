**讀者：** lab-author、framework-dev。按資料和要做的分析選 Notebook 工具。

# Notebook 分析

| 要做什麼 | 入口 |
| --- | --- |
| 對齊磁通頻譜、拾點、搜尋能譜參數 | [fluxdep](fluxdep/README.md) |
| 從 echo 或弛豫資料擬合物理參數 | [T1 曲線](t1_curve/README.md)、[T2 曲線](t2_curve/README.md) |
| 組合樣本或調整座標、權重、擬合診斷 | [fit_tools](fit_tools/README.md) |
| 篩選模型候選或分析 HFSS sweep | [design](design/README.md) |
| 搜尋和手動調整 dispersive 參數 | [`zcu_tools.notebook.analysis.dispersive`](dispersive.py) |
| 處理能量摺疊、不連續與碰撞遮罩 | [`zcu_tools.notebook.analysis.mist.tool`](mist/tool.py) |

呼叫端安排分析步驟及人工確認。本目錄不管理量測 session 或 GUI tabs，也不建立另一套實驗 records。要取得實驗資料，從 [Notebook 實驗入口](../README.md#共用實驗入口)開始；不需要互動步驟時可直接使用 [analysis 的數值入口](../../analysis/README.md#子模組)。分析庫、Notebook 與前端的分工見 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)。
