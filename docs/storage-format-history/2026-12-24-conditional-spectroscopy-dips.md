**讀者：** operator、lab-author、agent。查兩個條件頻譜實驗的分析 JSON 在新舊版本裡差在哪裡。

# 條件頻譜的分析 JSON 寫出線寬和沒擬合到的原因

受影響的是 `two_qubit/conditional_spectroscopy` 與 `two_qubit/conditional_spectroscopy_heralded` 存檔時寫的 `analysis/*.json`。檔頭仍是 `format: zcu.analysis-result`、`format_version: "1.0"`。`data.h5`、cfg 版本和圖都不變。

`summary` 的 `gg`、`ge`、`eg`、`ee` 改變如下，頻率單位都是 MHz：

| 初態 | 舊檔 | 新檔 |
| --- | --- | --- |
| 有擬合 | `center_mhz`、`error_mhz` | 多了 `fwhm_mhz`、`fwhm_error_mhz`，`reason` 是 `null` |
| 沒擬合 | `null` | 同樣五個欄位，四個數值是 `null`，`reason` 寫原因，例如 `No dip passes Min SNR 5` |

判斷某個初態有沒有擬合時，舊檔看它是不是 `null`，新檔看 `reason` 是不是 `null`。

## 舊檔怎麼讀

GUI 不讀回這份 JSON，所以舊檔不用轉換。要取得舊 Run 的線寬或原因，Load 它的 `data.h5` 再 Analyze 一次。
