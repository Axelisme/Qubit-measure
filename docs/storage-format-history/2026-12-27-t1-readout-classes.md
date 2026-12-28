**讀者：** operator、lab-author、framework-dev、agent。辨認單發 T1 的新舊 Native，讀取舊檔。

# 單發 T1 的計數改為每類一欄，並存類別名稱

2026-12-27，`dbc119109`。涵蓋普通 T1（tag `singleshot/t1`）和固定 tone T1（tag `singleshot/t1/t1_with_tone`）。兩者的 cfg 仍是 5.0，用下列內容辨認，不用 cfg 版號。

| 位置 | 舊檔 | 新檔 |
| --- | --- | --- |
| `/vars/counts` 的 `Population` 軸 | 固定三欄，依序是 g、e、other | 當次讀出有幾類就幾欄：linear 兩欄，circle 和 centroid3 三欄。座標只表示第幾欄 |
| `/docs/run_values` 的 `readout_classes` | 沒有 | 每個讀出一項。`labels` 是依欄序的名稱，例如 `["g", "e", "f"]`；`confusion` 是校準的讀錯機率表，列是真實類別，欄是判讀類別，沒有就是 `null` |
| 分析 JSON 的 `summary` | `t1`、`t1_b` | `decay_times`，單位 µs，主模在前。Linear 只有一個 |

舊檔不轉換。Load 指出缺少 `readout_classes` 並拒絕，不改原檔。舊檔的第三欄不一定是 other：當時也能用 centroid3 量測，f 會存在同一欄，要看 `/docs/cfg` 的 classifier `mode` 才知道。要重新分析舊檔，用 `22f236a4b` 離線讀取。

[回到歷程](INDEX.md)
