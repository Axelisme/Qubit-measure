**讀者：** operator、lab-author、agent。辨識 Idle ZZ 的分類計數和舊檔讀取方式。

# Idle ZZ 的終端分類依各顆 qubit 保存

`two_qubit/idle_zz` 和 `two_qubit/idle_zz_flux_dep` 仍保存 `sums`。終端分類軸各有 2 或 3 欄，依各顆 qubit 的讀出校準而定。軸名和單位不變。

`docs/run_values` 的 `readout_classes` 依 Qubit1、Qubit2 的順序保存類別名稱和當次讀錯機率表。沒有表時存 `null`。分析不從 cfg 或目前的 library 重新取得表。

Cfg schema 分別由 9.0 升為 9.1、由 1.0 升為 1.1，因為原欄位可接受更多 classifier 種類。

缺 `readout_classes` 的檔案不接受 Load，也不轉檔或改寫。需要讀舊檔時，用 `0f41afbcc` 離線讀取。
