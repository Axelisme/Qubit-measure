**讀者：** operator、lab-author、framework-dev、agent。辨認 Heralded Local Z 改名前的檔案，並查為什麼打不開。

# Heralded Local Z 的 tag 改為 `two_qubit/local_z_heralded`

New Tab 的四個 `heralded` 實驗併入 `two_qubit`，名稱加 `_heralded`。存檔 tag 只有 Heralded Local Z 改變：

| 實驗 | 檔案中的舊 tag | 現行 tag | 舊檔 |
| --- | --- | --- | --- |
| Heralded Local Z | `heralded/local_z` | `two_qubit/local_z_heralded` | Load 拒絕 |
| Heralded conditional spectroscopy | `two_qubit/conditional_spectroscopy_heralded` | 不變 | 不受這次改名影響 |
| Heralded conditional phase | `two_qubit/conditional_phase_heralded` | 不變 | 不受這次改名影響 |
| Heralded RB | `two_qubit/rb_heralded` | 不變 | 不受這次改名影響 |

Local Z 的 `sums`、各軸和 cfg 欄位都沒有變，`cfg_schema_version` 仍是 3.0。使用者 2026-12-20 裁定不做舊檔相容，所以不接受舊 tag，不加別名，也不轉檔。既有檔案不動。需要讀取時，用 `1ef6d8f9b` 離線開啟。
