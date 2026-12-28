**讀者：** operator、lab-author、framework-dev、agent。辨認 AC Stark 和 Reset check 的新舊 Native 資料。

# AC Stark 和 Reset check 保存讀出類別

2026-12-27，`9c52967a8`。涵蓋 `singleshot/ac_stark` 與 `singleshot/reset_check`。兩者的 tag、cfg 版號 4.0、座標名稱與單位不變。

| 位置 | 舊檔 | 新檔 |
| --- | --- | --- |
| `/vars/counts` 的 `Population` 軸 | 固定三欄 g、e、other | 座標只表示欄序。Linear 有兩欄；circle 和 centroid3 有三欄 |
| `/docs/run_values` 的 `readout_classes` | 沒有 | `labels` 記欄序，例如 `["g", "e", "f"]`。`confusion` 記讀錯機率表，列是真實類別，欄是判讀類別；沒有表時為 `null` |

舊 Native 沒有類別清單，Load 指出缺項並拒絕，不轉檔、不改動原檔。需要讀取舊檔時，用 `0f41afbcc` 離線開啟。

## Reset check 分析摘要

2026-12-28，`7407478fe`。在 `singleshot/reset_check` 的 `analysis/*.json` 中，`summary` 的五個欄位改名。

| 舊欄名 | 新欄名 |
| --- | --- |
| `reset_mean_excited_population` | `mean_p_e` |
| `reset_max_excited_population` | `max_p_e` |
| `reset_max_other_population` | `max_p_other` |
| `worst_sample_gain` | `worst_gain` |
| `analyzed_reset_points` | `n_points` |

先前沒有 Other 時省略該欄，現在 `max_p_other` 為 `null`。舊摘要不轉檔。可載入的 Run 重新 Analyze 後能產生[新摘要](../../zcu_lab/v2/singleshot/README.md#reset-check)。

[回到歷程](INDEX.md)
