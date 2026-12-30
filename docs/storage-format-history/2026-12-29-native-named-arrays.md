**讀者：** operator、lab-author、framework-dev、agent。辨認 Native 容器主版，為舊檔選擇讀取入口。

# Native major 4：座標和訊號各存一份具名陣列

2026-12-29，`aa2ba5807` 新增 Native major 4 codec。從 HDF5 根屬性讀 `format="zcu.container"` 與 `format_version`。不要從檔名、實驗 cfg 版號或 `/vars` 的結構猜測容器版本。

| 主版 | `/vars/<name>` | 讀取方式 |
| --- | --- | --- |
| 3 | 含 `values` 及 `axes` 的 group | 先[轉成 major 4](../../migrations/README.md#convert-native-major-3-to-major-4)。不能轉的檔按下節處理。 |
| 4 | 明寫 `dims` 與 `unit` 的 dataset。座標可在沒有訊號時獨立存在。 | `zcu_tools.datafile.load` |

兩個版本的結構化文件都在 `/docs`，根屬性的表示不變。見 [major 4 的讀寫範例](../../lib/zcu_tools/datafile/README.md#native-major-4獨立具名陣列)與[主版相容規則](../adr/0080-datafile-generic-container.md#版本與相容規則)。

## 一般讀取只接受 major 4

2026-12-29，`1d3059446`、`79a907bcf` 將所有現役實驗切到同一份 [RunSpec 與 Result 宣告](../../lib/zcu_tools/experiment/README.md#讀寫明確路徑)。GUI 與 Notebook 不再按 tag 嘗試舊版。Workflow 重播、光譜讀取與文件選讀也先驗 major 4，分別見 `7fd345d49`、`7a5b08848`、`354c8b2fd`。這不改變 cfg 或 Labber 的版號。

不要只改檔頭。[轉檔工具](../../migrations/README.md#convert-native-major-3-to-major-4)先備份，再逐檔轉成 major 4。被拒絕的檔保留原樣，可用當時支援該版面的程式讀取副本。下列情形另有處理方式：

- [只有平均的 One-tone 窄掃](../../migrations/README.md#reanalyze-mean-spectra-offline)可用歷史版本重做擬合，不補發數或矩。
- [只有平均的 Gain Amp Rabi](../../migrations/README.md#amp-rabi-mean-only-csv-export)可以另存 CSV，不產生新版 Native。
- 整樹匯入與 [ZigZag gain 轉換](../../migrations/README.md#legacy-zigzag-gain-to-native)已[退役](2026-12-30-migration-baseline.md)。它們產生的 Run 是 major 3，同樣用轉檔工具升級。

[回到歷程](INDEX.md)
