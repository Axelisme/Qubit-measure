**讀者：** operator、lab-author、framework-dev、agent。辨認 Native 容器主版，為舊檔選擇讀取入口。

# Native major 4：座標和訊號各存一份具名陣列

2026-12-29，`aa2ba5807` 新增 Native major 4 codec。從 HDF5 根屬性讀 `format="zcu.container"` 與 `format_version`。不要從檔名、實驗 cfg 版號或 `/vars` 的結構猜測容器版本。

| 主版 | `/vars/<name>` | 容器讀取入口 |
| --- | --- | --- |
| 3 | 含 `values` 及 `axes` 的 group | `zcu_tools.datafile.load` |
| 4 | 明寫 `dims` 與 `unit` 的 dataset。座標可在沒有訊號時獨立存在。 | `zcu_tools.datafile.load_v4` |

兩個版本的結構化文件都在 `/docs`，根屬性的表示不變。見 [major 4 的讀寫範例](../../lib/zcu_tools/datafile/README.md#native-major-4獨立具名陣列)與[主版相容規則](../adr/0080-datafile-generic-container.md#版本與相容規則)。

既有 major 3 檔案保留原樣，仍可用原容器入口。容器不做雙向轉換，也不替實驗決定能否還原 Result。每個實驗另定切換時間與舊檔政策。使用 `RunSpec` 的實驗由 Result 轉換具名陣列；仍用 `AxesSpec` 或 `GroupedAxesSpec` 的實驗維持 major 3。見 [實驗的讀寫入口](../../lib/zcu_tools/experiment/README.md#讀寫明確路徑)。

[回到歷程](INDEX.md)
