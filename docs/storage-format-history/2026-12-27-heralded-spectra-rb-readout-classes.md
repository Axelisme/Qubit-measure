# Heralded 條件頻譜與 RB 保存四個讀出的類別

**讀者：** operator、lab-author、framework-dev、agent。辨認 Native 分類欄位和舊檔的讀取限制。

| Tag | `cfg_schema_version` |
| --- | --- |
| `two_qubit/conditional_spectroscopy_heralded` | 6.0 → 6.1 |
| `two_qubit/conditional_spectroscopy_flux_dep_heralded` | 1.0 → 1.1 |
| `two_qubit/rb_heralded` | 7.0 → 7.1 |

兩顆 qubit 可各自用 linear、circle 或 centroid3。`sums` 的掃描軸、X mask、座標名稱與單位不變。最後四軸依序是 herald Qubit1、herald Qubit2、terminal Qubit1、terminal Qubit2。每軸有兩欄或三欄，座標表示欄序。`docs/run_values/values/readout_classes` 依序保存各軸的類別名稱和讀錯機率表。未量的點是 NaN，有該類但沒有發數是 0。

校正使用隨計數保存的表，不查現有校準。任一張表缺少或不能反解就使用實測比例。即使 saved cfg 不相容，仍可由 `stats` 校正；三個入口的完整 Analyze 仍須 saved cfg。

缺少 `readout_classes` 的舊檔拒絕 Load，不猜測類別、不改原檔。需要查閱時用 `d74e72625` 離線讀取。
