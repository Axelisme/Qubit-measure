**讀者：** operator、lab-author、agent。拿到舊的 `params.json`、T1 結果檔、工作流樣本或 dispersive 檔，要給現在的分析 Notebook 用時，從這裡查差別和轉法。

# 分析步驟改用各自的結果檔

以前 Fluxdep、Dispersive 和 T1 的擬合值共用一份 `params.json`。現在每一步存自己的檔，下一步直接讀。以下是當時的位置，[隔天改了資料夾](2026-12-31-entry-layout.md)：

```text
result/<entry>/predictors/<Q>.json        Fluxdep GUI 匯出，zcu.predictor v2，格式沒變
result/<entry>/dispersive/<Q>.json        Dispersive GUI 匯出，zcu.dispersive v1，少一個欄位
result/<entry>/t1_curve/<Q>.json          T1 Notebook 存，zcu.t1-curve v2
result/<entry>/records/components/<Q>.jsonl   樣本，工作流的欄名改了
```

## params.json 停用

沒有程式再讀寫 `params.json`。它不記儀器名稱和單位，轉換時要自己指定。`fluxdep_fit.flux_half` 和 `flux_period` 換成 `offset = 0.5 - flux_half / flux_period` 和同一個 `period`。

## T1 結果檔 v2

v1 的 `params` 是一整包擬合設定，v2 只留擬合值、標準誤和固定的參數：

```json
{"format": "zcu.t1-curve", "version": 2,
 "params": {"Q_cap": 4.1e5, "Temp": 0.06},
 "stderr": {"Q_cap": 9.0e3, "Temp": null},
 "fixed": ["Temp"]}
```

樣本約束不了的標準誤是 `null`。初值、上下界、cost 和 `source` 不再保存。

## 工作流樣本的欄名

三個工作流改用單次 Run 的欄名，診斷留在原來的巢狀欄位：

| 舊 | 新 |
| --- | --- |
| `t1.us`、`t1.err_us` | `t1_us`、`t1_err_us` |
| `t2ramsey.us`、`t2ramsey.err_us` | `t2r_us`、`t2r_err_us` |
| `t2echo.us`、`t2echo.err_us` | `t2e_us`、`t2e_err_us` |
| `frequency.freq_mhz`、`frequency.err_mhz` | `freq_mhz`、`freq_err_mhz` |
| `flux`（`device`、`value`、`unit`） | `flux_setpoint` |

全部欄名見[樣本欄名](../../lib/zcu_tools/resources/record_table/README.md#樣本欄名)。

## Dispersive 檔少一個欄位

`params.plot_transitions` 不再寫入，版本仍是 1。舊檔照樣讀得到，這個欄位會被略過。重新匯出到舊檔時，裡面手寫的標註會消失。

## 舊資料處理

用[轉換工具](../../migrations/README.md#convert-old-analysis-files)處理前三項，一次一個元件。它預設只預覽，不改 `params.json`，也不覆寫已經存在的新檔。躍遷標註和不認得的區塊只會列出來。

只有 `dev_value`、`dev_unit` 的舊樣本列，先依[儀器歸屬升級](../record-device-upgrades.md)補上儀器名稱。
