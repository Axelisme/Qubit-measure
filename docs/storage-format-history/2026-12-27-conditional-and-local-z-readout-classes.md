# 條件頻譜、條件相位和 Local Z 保存終端讀出類別

**讀者：** operator、lab-author。查四個一般版雙 qubit 實驗的存檔和舊檔處理。

## 寫入

四個實驗的 tag、`sums` 名稱和座標的順序、名稱、單位不變。`terminal_qubit1` 和 `terminal_qubit2` 座標是欄序，各有當次讀出的類別數。`docs/run_values/values/readout_classes` 依 Qubit1、Qubit2 保存類別名稱和各自的讀錯機率表。沒量的點仍是 NaN；量過但沒有那一類的發數是 0。缺少讀錯機率表不影響讀取；校正需要兩顆都有可用的表。

| Tag | `cfg_schema_version` |
| --- | --- |
| `two_qubit/conditional_spectroscopy` | 10.0 → 10.1 |
| `two_qubit/conditional_spectroscopy_flux_dep` | 1.0 → 1.1 |
| `two_qubit/conditional_phase` | 9.1 → 9.2 |
| `two_qubit/local_z` | 8.0 → 8.1 |

Cfg 欄位不變，但新值可用 linear、circle 或 centroid3，兩顆可以混用。獨立 Heralded 入口不變。

## 讀取

缺 `readout_classes` 的檔案拒絕 Load，不猜類別、不改原檔。需要看舊資料時，用變更前的 `73ee73f31` 離線讀取。

若存檔有類別資料，但 saved cfg 不相容，Load 仍保留 Result 和讀出校正資料。固定偏壓 Conditional spectroscopy 和 Local Z 可用 Result 和掃描軸完成 Analyze；Local Z 寫回仍需要當次的 gate。Conditional phase 需要 saved cfg 指定 target。Conditional spectroscopy 的 flux 掃描版需要 saved cfg 指定偏壓來源及單位。這兩個入口無法分析缺 cfg 的檔案。
