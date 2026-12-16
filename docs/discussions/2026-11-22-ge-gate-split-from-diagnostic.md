---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-22-families-partial-delivery.md
  - 2026-11-22-data-figure-reading.md
  - ../adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版
  - ../adr/0072-module-boundaries.md
  - ../../zcu_lab/v2/figure-style.md
basis:
  repo_commit: 5b2133fbba212e9409651b4aae06c820c5ff9b3b
  external_sources: none
---

# GE 寫回保護先於診斷圖交付

## 結論

2026-11-22，designer 先裁定獨立交付 GE 寫回保護，把仍碰字的診斷圖整批留到續作；使用者同日覆核分開交付。直方圖、同次擬合 SNR 與等比例 IQ 的要求不取消，也不能把分流當成診斷圖已驗收。

## 為什麼寫回可先交

GE 低訊雜比擬合可能通過 r²、殘差及寬度檢查，g／e 中心仍估不準。兩個 adapter 原先會預選這類寫回。改為檢查兩個中心的相對誤差，沒通過仍留提議，由操作員確認。既有 fit 已有需要的數值，不必先改診斷圖。[ADR-0072 的接線分工](../adr/0072-module-boundaries.md#實驗計算與-gui-接線)也不讓分析或繪圖讀寫回 note。

當時合併候選恢復四格診斷圖，但 `Fraction per bin` 和 `Prepared assignment` 相碰。14 pt 與唯一一次 12 pt 覆驗都在 360×375 px 的離線 mux 磚碰字，12 pt 的 High Q2、Low Q1、High Q1 仍碰，對應後存的工作樹 `b5161fa9b`。這只證明參考尺寸沒過，不能歸因於 Qt 或當桌面驗收。再縮字已超出一次覆驗，改叫 `Counts` 則會把按準備各自歸一的每 bin 比例說成計數。

## 為什麼分流，不一起等

`06ca3a034` 的四檔提交已能單獨做中心檢查。從最新 main 重建兩葉 GE 的 adapter 和 guide，保留期間新增的摘要與行為，代價是要重做公開 note 的合成對照、唯讀 Load／Analyze／Post 的提議檢查，以及全樹檢查與審查。低增益來源原本就因寬度或 Post 條件不預選，只用來查新中心理由；高增益核對仍預選。中心檢查是否能單獨擋預選用合成對照驗。

同批交付可免重建，但得找到不遮字、不刪圖資訊的版型，再驗正常、窄幅、Data 閱讀與 Save。當時沒有可交的版型；直接重排或拆出 population 又會改掉使用者偏好的圖，須另定版型與驗法。全部暫停不用重建，但會拖延能獨立驗收的保護。當時沒找到使用者要求兩項同批交付的依據。這和[presentation-families 第 11 步的部分交付](2026-11-22-families-partial-delivery.md)一樣把沒驗的範圍留成缺口，但本次不直接採原合併候選。

## 交付邊界與後記

圖候選、修正與失敗收據都確認可取回後，才退休舊工作樹。續作一起驗直方圖、同次 SNR 的誤差和警示、等比例 IQ、圖名碰撞修正。原 R7 要實看 Analysis、Data 的 `View figure`、Save 和存檔 PNG；離線例外不延用。[11-23 的 R7](../../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)取代版面驗法，仍須在 GUI 驗整圖嵌入。續作恢復四格圖與 SNR 標準誤，[使用者撤掉的是圖上中心門檻判定](2026-11-22-ge-diagnostic-layout.md#後記2026-11-23)，不是寫回保護。

當時 `review-done` 只表示寫回保護已驗完，不算已合併，也不簽收診斷圖或第 11／12 步。寫回保護與 presentation-families 都實際合併後，noise-isotropic 才按原流程驗證合併，FTF preset 仍等 noise-isotropic。中心距除以共用寬度的定義不變。

## 依據

使用者原要求：「我需要看那个 histogram，没有 histogram，只看散点图根本看不出什么」。原始離線圖、調查及批次收據未入庫。[當時的 Data 讀圖討論](2026-11-22-data-figure-reading.md)說明為何閱讀面另驗，不代替 Analysis 或 Save；[後來固定幾何的驗法](2026-11-23-figure-fixed-geometry.md#為什麼只縮放不重排)改驗整圖嵌入。
