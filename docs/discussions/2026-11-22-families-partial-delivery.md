---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-22-presentation-rules.md
  - 2026-11-22-data-figure-reading.md
  - 2026-11-22-mux-iq-moments-and-r11.md
  - 2026-11-22-fastflux-distortion-fit-failure.md
  - ../../zcu_lab/v2/figure-style.md
basis:
  repo_commit: a90cb66bbaa7e5269572d375fef321936dbeb3cc
  external_sources: none
---

# Families 部分交付與代表 R0 缺口

## 結論

2026-11-22，designer 依流程授權選擇只交付已驗證的實驗呈現、存檔接合與 mux reducer。Mux Amp Rabi、Len Rabi、T1 保留[同批校正 IQ 矩](2026-11-22-mux-iq-moments-and-r11.md#結論)；Mux Ramsey、Mux Echo、單 tone Echo 和 MIST 單功率軌跡成套退回當時進版的 main，不把新畫法與未驗的取數、設定或保存接合拆開交。呈現工作的第 11 步只記部分交付，原家族代表和 [R0 不讀程式碼判讀驗收](../../zcu_lab/v2/figure-style.md#r0不讀程式碼也能判讀)不變。未驗的代表不補位、不寫通過。翌日的[一維反演量與圖上事實討論](2026-11-23-inverted-error-bars-and-figure-facts.md#圖報數值writeback-報建議)和[存檔幾何討論](2026-11-23-figure-fixed-geometry.md#結論)分別取消「把寫回判定上圖」的條件，並把版面驗收從實際 pane 改到固定存檔 PNG。現行規則見 [ADR-0092〈呈現規範〉](../adr/0092-experiment-figure-presentation.md#呈現規範)。

## 為什麼拆開交付與驗收

| 缺口 | 當時證據與處置 |
| --- | --- |
| Singleshot GE、T1 tone sweep | 窄窗 GE 的 Live／Primary 裁掉圖題或 counts。T1 RF 在一般和窄 pane 都重疊，gain 與它共用 core。先補實測圖能回答的缺口；350×480 只作壓力圖，不當成正常或窄 pane 的實測。仍不可讀的原路徑不上新呈現。 |
| Coherence | 審查先發現寫回理由進 core 或由 adapter 疊到圖上。修正後 Mux Ramsey Q2 的 R² 為 0.8972，低於 0.9；門檻判斷只留在 Writeback，當時仍有 R0 C 缺口。原續作要另驗選取 owner 把既有理由傳給繪圖 owner，不在本批臨時加介面。 |
| MIST 單功率軌跡 | 近似誤差棒不對應圖上的非線性位移幅值。拿掉後只有普通 probe，缺最終版同次 FTF Run 的 Live 進度、末格與 Analyze 圖及摘要。舊圖和不同 Run 不能補。 |
| JPA | Freq 缺有 pump-to-readout 耦合的同次來源。Power 的舊圖例遮住 −10 dBm 峰，唯一 Analyze-only 補證在開始 Analyze 前被排序檢查擋下。使用者當時以模擬器沒有 JPA 為由，要求先不處理，不在本批加 FTF pump 模型。 |
| Fast-flux Distortion Freq | 舊檔能讀但 fit 失敗，先校準，不臨時加 fitter fallback。見[當時的失敗處置](2026-11-22-fastflux-distortion-fit-failure.md)。 |
| Chain Amp Rabi | 完整 16-read 取證超過 600 秒窗口，還需證明原工作量的耗時上界。 |

不採用只註缺口卻交付已知壞圖，也不拿 Writeback 代替當時 R0 C 所需的圖上說明。本批不拿普通 stage、舊圖或不同 Run 代替代表讀者包。當時對 [Data 共用閱讀介面](2026-11-22-data-figure-reading.md#當時的驗收要求)的驗收也不能抵個別 pane 的缺口。離線驗證不算實機驗收。

## 當時未驗收

GE、Mux Ramsey、MIST 單功率軌跡、JPA Freq、Fast-flux Distortion Freq 和 Chain Amp Rabi 的代表 R0 都沒驗收。當時 JPA 和 Fast-flux 的代表驗收移出本輪；Chain 併入第 6 步的模擬器效能工作，等完整 Run 能在窗口內做完再驗。JPA 耦合與 GE、T1 tone sweep 的遮擋另處理。本批以當時的 R3b 和 R7 驗收；[呈現指南](../../zcu_lab/v2/figure-style.md)的同名條文已包含翌日的修改。原始圖、probe 與答卷未入庫。
