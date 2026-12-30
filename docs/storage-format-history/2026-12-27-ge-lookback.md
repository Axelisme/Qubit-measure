**讀者：** operator、lab-author、framework-dev、agent。辨識 GE Lookback 的兩條平均 IQ 和 ADC 取樣時間，避免把它當成普通 Lookback 的到達時間。

# GE Lookback 的未加權時域資料

2026-12-27 的 `8895fcd9b` 新增 tag `twotone/ge/ro_optimize/weights`。在 Measure 開 `twotone/ro_optimize/weights` 讀取。當時沒有同名舊檔，不需要轉換。以下是 Native major 3 格式；新 Run 見[讀出最佳化的 Native major 4 格式](2026-12-29-twotone-ro-optimization-native-v4.md)。

`vars/data/values` 是形狀 (2, N) 的 complex128 平均 IQ，未套用積分權重或顯示濾波。外軸 `Prepared State` 的 0 表示省略 π pulse，1 表示施加 π pulse。中止時未完成的列為 NaN，不能用來產生權重。

內軸 `Time` 從 ADC 窗起點 0 開始。盤上用秒，載入後用 µs，不加 trigger offset。N 點對應的完整 ADC 窗長是 N 倍取樣間距，不是最後一點的時間。

`docs/cfg` 的 `schema_version` 是 `3.0`。取數設定與兩條 trace 一起保存。只要資料完整且時基有效，即使還原不到 cfg，也能[重新分析](../../zcu_lab/v2/twotone/ro_optimize/weights/guide.md#read-the-figures)。分析摘要保留擬合係數和候選窗長，不把整段權重寫進 Run。
