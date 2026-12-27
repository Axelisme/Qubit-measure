**讀者：** operator、lab-author、framework-dev、agent。辨認 AC Stark 和 Reset check 的新舊 Native 資料。

# AC Stark 和 Reset check 保存讀出類別

2026-12-27，`9c52967a8`。涵蓋 `singleshot/ac_stark` 與 `singleshot/reset_check`。兩者的 tag、cfg 版號 4.0、座標名稱與單位不變。

| 位置 | 舊檔 | 新檔 |
| --- | --- | --- |
| `/vars/counts` 的 `Population` 軸 | 固定三欄 g、e、other | 座標只表示欄序。Linear 有兩欄；circle 和 centroid3 有三欄 |
| `/docs/run_values` 的 `readout_classes` | 沒有 | `labels` 記欄序，例如 `["g", "e", "f"]`。`confusion` 記讀錯機率表，列是真實類別，欄是判讀類別；沒有表時為 `null` |

Reset check 的分析 JSON 只在讀出有 Other 時包含 `summary.reset_max_other_population`。舊 Native 沒有類別清單，Load 指出缺項並拒絕，不轉檔、不改動原檔。需要讀取舊檔時，用 `0f41afbcc` 離線開啟。

[回到歷程](INDEX.md)
