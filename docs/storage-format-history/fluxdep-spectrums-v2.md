# Fluxdep spectrums v2

**讀者：** operator、framework-dev。辨識已退役的 processed spectrum v2 格式。

## 版面與意義

檔案根 attrs 為 `format=zcu.fluxdep-spectrums`、`version=2`。
每筆光譜 group 的 attrs 為 `offset`、`period`、`device`、`unit`。
`offset` 是被掃儀器值為零時，這筆數據的 reduced flux。
它包含當時其他儀器的固定貢獻與 flux jump，不代表 component 的目前校準。
`period` 是帶號且非零的原生儀器值／Φ0。
換算式為 `flux = offset + dev_value / period`。

`spectrum/` 與 `points/` 保留原有陣列與換算後的 `fluxs`。
選填 `type` attr 保存 OneTone／TwoTone。
選填 `device_snapshot/` 每台儀器一個 scalar dataset，dataset attr `unit` 記錄單位。
Snapshot 不再加到上述換算式，避免被掃儀器重複計算。
沒有 snapshot 的檔案省略整個群組，有記錄但沒有儀器的 snapshot 保留空群組。
Fluxdep 載入 Labber 譜時保存使用者填的 `device` 與 `unit=native`。舊檔升級使用 `device=unnamed_device`、`unit=native`。

當時的 app 以 half／integer 線對齊。
存檔使用 `offset = 0.5 - flux_half / flux_period`。
讀取以 `device_value_at_flux` 投影 φ=0.5 與 φ=0 還原兩線。
兩線可能與舊檔相差一個週期，光譜與點位的 flux 陣列不變。

Fluxdep app 另寫 predictor v2 時，以明示 device 當第一台儀器。
被掃 period 取擬合正值 `2*abs(integer-half)`，其他儀器 periods 抄 component 並保留符號。
這不改變 component P1 的被掃 period 保留原方向規則，也不改寫 checkpoint 內保存的 signed period。
Predictor offset 扣除其他 snapshot 儀器的貢獻，被掃儀器只取 half，不重加 snapshot。
被掃 unit 取掃描軸，snapshot 中該儀器的 unit 原樣保存，不與 frame 核對。
反解使用的其他 scalar unit 與 frame unit 須精確相同，缺 unit 視為 native，不換算。
Component P1 另核對掃描軸單位與 planner receipt.device 的 context unit，不符就拒絕輸出。

## 明確升級

當時的工具從未標版檔案計算 `offset = 0.5 - flux_half / flux_period`，保留 period 與譜、點陣列，移除三個舊校準 datasets。現行 GUI 和 Notebook 不讀 v2；請用[離線升級指令](fluxdep-spectrums-v3.md#離線升級)先預覽，再從 v2 或未標版直接轉為 v3。
