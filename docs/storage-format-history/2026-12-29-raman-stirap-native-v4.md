**讀者：** operator、lab-author、framework-dev。查 Raman 與 STIRAP 的計數、座標及舊檔讀取方式。

# Raman 與 STIRAP 的 Native major 4

新 Run 寫 `zcu.container` 4.0。Run 仍要求指定 ADC 的 centroid3 校準，每發只做一次終端分類。不新增原始 IQ 或量測參考。Tag、cfg schema 版本及 Labber 匯出不變。

## 計數與座標

`/vars/Class counts` 存 float64 原始計數，單位為 `count`。每個點按 `/vars/Class counts.Readout class` 的 `g`、`e`、`f` 順序排列。讀取會核對標籤，不把三欄的 g/e/Other 當成 g/e/f。未量測點保留 `NaN`，已量測而某類沒有 shots 時保留 `0`。

| Tag | Cfg schema | 計數的掃描維度（由外到內） | 座標（存檔單位） |
| --- | --- | --- | --- |
| `twotone/raman_gf` | `5.0` | `Point` | `Two-photon detuning`（Hz）、`Drive gain`（a.u.）。兩者都對應 `Point`，記實際取數值；detuning 在外、gain 在內。 |
| `twotone/stirap/amplitude` | `3.0` | `Pump gain`、`Stokes gain` | 兩個要求的 gain（a.u.）。 |
| `twotone/stirap/delay` | `3.0` | `Stokes lead` | 要求的 lead（s）。 |
| `twotone/stirap/detuning` | `3.0` | `Stokes detuning`、`Pump detuning` | 兩個要求的 detuning（Hz）。 |

`/vars/Class counts.Readout class.Confusion matrix` 若存在，沿同一份標籤列出真實準備類別（列）與判讀類別（欄）的機率。Analyze 仍須有合法的 saved cfg；有可用校準時，用計數所帶的矩陣做不截斷的校正。Raman 也從 cfg 讀 scan mode。沒有分類器或無可用矩陣時，只報分類比例。錯型的分類器仍拒絕分析。現行實作見 [Raman 與 STIRAP 共用的計數宣告](../../zcu_lab/v2/twotone/_centroid3_counts.py)。

## 舊檔怎麼讀

Native major 3 按原宣告讀取。`counts`（Raman、STIRAP amplitude 和 detuning）或 `data`（STIRAP delay）原本就約定固定 g/e/f 順序，不從欄寬猜類別。這些檔案的校正仍讀取 saved cfg；具體 cfg 不相容時保留 Result，但不能 Analyze。Raman 的 3.x cfg 版本仍不能還原為 5.0 cfg，較早的 raw-shot 檔仍不接納。

不批次轉檔。明示另存舊 Run 時，若矩陣仍只在 saved cfg，Native major 4 的 `/vars/Class counts` 用 `attrs.calibration_in_legacy_cfg = true` 保留來源。不為舊計數補造一份矩陣。Labber 繼續輸出原本的數字 `State` 軸及掃描通道，不匯出 Native 的文字標籤或校正矩陣。
