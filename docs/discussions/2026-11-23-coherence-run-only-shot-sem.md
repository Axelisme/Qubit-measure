---
date: 2026-11-23
status: superseded
superseded_by: 2026-11-23-coherence-native-shot-moments.md
related:
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - 2026-11-22-amp-rabi-shot-moments.md
  - ../../zcu_lab/v2/mux/t2ramsey/guide.md
  - ../../zcu_lab/v2/mux/t2echo/guide.md
  - ../../zcu_lab/v2/twotone/time_domain/t2echo/guide.md
basis:
  repo_commit: 7f51de892318b9d75685acff8dee438c51a810e6
  external_sources: none
---

# Coherence 的 shot SEM 只隨當次 Run 交接

## 結論

Designer 依使用者 2026-11-23 的授權，在當日夜間代裁，待使用者追認：Mux Ramsey、Mux Echo 和單 qubit Echo 用同批完成 rounds 的校正 shots 求平均與 SEM，累加矩只在當次 Run 的記憶體結果交給 Analyze，不寫 Native 或 Labber。從檔案重做分析仍有平均 IQ 和可得的擬合，但不畫棒；原先匯出的圖不變。

這是當時任務凍結保存格式下的窄例外。11 月 22 日的代裁本來讓 Mux Ramsey、Mux Echo 新檔可選存矩，使用者 11 月 23 日覆核時接受這項保存條件；夜間代裁暫撤這一部分。驗收仍核對同批、完成輪、實際實驗入口和 Echo Stop。存檔 owner 不改，Mux Amp Rabi、Len Rabi 和 T1 已存的矩也不改。單 qubit Echo 不在較早的 mux 裁定內。使用者同日改採[三個實驗的 Native 新檔均可保存六矩](2026-11-23-coherence-native-shot-moments.md)。檔首的三份實驗 guide 說明現行 SEM 與重載，不是當晚暫行方案的驗收資料。

## 為什麼交接矩而不是先算棒

舊 Run 只有平均 IQ，沒交出估計 shot SEM 所需的變異資訊。另一批 shots 的誤差不能配在舊平均上；只補 Live 又會讓同次 Analyze 少一項可估的誤差。Mux 用多 tone reducer 按參與順序交接六矩，單 qubit Echo 用單 ADC reducer、不借 mux Result。Live、結果和 Echo Stop 用同一累加器的平均；Analyze 按自己的選點與投影算棒。每 tone 每點多留六個 float64，單 Echo 沒有 tone 軸。欄位預設缺席，原建構方式、mean-only caller 和 workflow 不改，也不另加 adapter cache。

- 若 Run 先算好 SEM，每 tone、每點可少留五個 float64，但 Run 得重做 Analyze 的略點、有效值和投影 fallback，仍可能配錯點或方向。
- 每個 mux 實驗各建私有 Result 子型別會重複表達暫態欄位，Run 和原 Load builder 的欄位集也會分開。
- Native 可選矩可讓重載結果重算，舊檔仍可讀，但會新增持久變數，超出當時凍結的格式。只保持 Labber 選集不變無法消除這項 Native 變更。

## 依據

使用者 2026-11-22 指定點平均的 shot SEM，未批准本次保存例外；2026-11-23 另選[平均 IQ 的主軸投影慣例](2026-11-23-mean-iq-plot-projection.md)。[誤差棒規則](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)說明缺統計量不畫棒，也不拿擬合或別的反演量的誤差代替。當時若不追認，就另案恢復 Mux Ramsey／Echo 的可選 Native 矩，驗新舊檔和原 Labber 選集。不從已存的圖補矩，也不改其他已存矩的實驗。原始裁決和選項調查未入庫。
