---
date: 2026-11-22
status: superseded
superseded_by: 2026-11-23-figure-fixed-geometry.md
related:
  - ../adr/0092-experiment-figure-presentation.md#experiment-figure-area
  - ../adr/0092-experiment-figure-presentation.md#圖形產物與呈現
  - ../../lib/zcu_tools/gui/app/measure/README.md#figure-presentation
  - ../../lib/zcu_tools/gui/app/measure/ui/README.md
basis:
  repo_commit: 72c25702f3966f779aac2d5d7c72dd518f62c88e
  gallery_precedent: 4912c7f146543c77fc274e9d4efcd90cccc22200
  in_page_selection_precedent: 5dbc9a9995139505aac50ae569d93fce1274ff87
  external_sources: none
---

# 在 Measure Data 頁讀原圖

## 結論

2026-11-22，designer 代裁讓操作員用滑鼠或鍵盤從 Data 縮圖開 `View figure`，在同頁看選中的原生 Figure，收起回原頁次與焦點。使用者同日覆核保留這個入口。隔天[改用固定存檔幾何](2026-11-23-figure-fixed-geometry.md)，取代當時的捲動閱讀與 R7 驗法，縮圖分組、分頁與選圖不變。

## 為什麼保留縮圖，另開閱讀面

使用者提醒含 Save 操作的 Data 頁可能較窄，不能一律按 4:3 或一味縮字。當時 313×234 的 Qt 卡上，兩張 MIST 圖的字都讀不清。加 DPI 再縮回原尺寸不會放大字；放大所有卡片會失去多圖概覽。要在按 Save 前讀清刻度、單位、圖例和色棒。切回 Run／Analysis 或讀已存 PNG 都不是在 Data 核對，況且 Run Save 不產生 PNG。

舊 gallery 可保留概覽。同頁選圖的先例讀已存 PNG，並按視窗尺寸不限幅度地縮圖；這次只借手勢，改由 Qt owner thread 以同一張選中的 Figure 重繪 raster，字級不隨窄頁縮小，放不下就在閱讀面捲動。沒有搬 canvas 或 Save writer。原 pane 的 canvas 可直接看單圖，取代 gallery 後多圖仍有窄兩欄問題，還會牽涉原 pane 的選取和互動狀態。

## 當時的驗收要求

共用驗收要求用合成 adapter 檢查預設及縮窄頁寬。MIST 是舊卡讀不清的案例；另用 Lookback 的既有 HDF5 和原 Analyze 選項重畫兩張圖，不重採集，從 Data 核對 I/Q、0.3944 µs、刻度與圖例。共用框架通過不代表個別實驗的圖可讀。調查工作檔未入庫，兩個先例版本見本文開頭。

下列文件說明現行操作，不含當時的驗收輸入。[Measure 的呈現說明](../../lib/zcu_tools/gui/app/measure/README.md#figure-presentation)記固定幾何的圖磚與保存契約；[Qt 的 Data 閱讀面操作文件](../../lib/zcu_tools/gui/app/measure/ui/README.md)說明 Data 的鍵盤讀圖、關閉與焦點還原。[ADR-0092 的 FigureArea 分工](../adr/0092-experiment-figure-presentation.md#experiment-figure-area)及[原生 Figure 與保存的分工](../adr/0092-experiment-figure-presentation.md#圖形產物與呈現)未因入口設計搬移。
