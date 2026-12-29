**讀者：** operator、lab-author、framework-dev。查雙 qubit 相位與 CZ 校準的 Native 陣列和歷史 Load 規則。

# 雙 qubit 相位與 CZ 校準的 Native major 4

以下七個 tag 保留原 registry key 和 cfg 版號。新 Run 用 `format="zcu.container"`、`format_version="4.0"`，不改取數、遮罩或分析條件。

| Tag | Cfg 版號 | 掃描座標 dataset（磁碟類型、單位） | `Class counts` 的分類前維度（NumPy 順序） |
| --- | --- | --- | --- |
| `two_qubit/chevron` | 7.2 | `Common drive frequency`（float64，Hz）；`Drive duration`（float64，s） | `Drive coordinate`, `Drive duration` |
| `two_qubit/constructive_phase` | 7.2 | `Qubit2 relative to Qubit1 phase`（float64，deg）；`Drive duration`（float64，s） | `Drive coordinate`, `Drive duration` |
| `two_qubit/cz_amplitude` | 8.2 | `Common gain scale`（float64，無單位） | `Common gain scale` |
| `two_qubit/conditional_phase` | 9.2 | `CZ gate count`（int64，無單位）；`Common CZ frequency`（float64，Hz） | `Spectator preparation`, `Projection`, `CZ gate count`, `Common CZ frequency` |
| `two_qubit/conditional_phase_heralded` | 7.1 | `CZ gate count`（int64，無單位）；`Common CZ frequency`（float64，Hz） | `Projection`, `CZ gate count`, `Common CZ frequency`, `X mask` |
| `two_qubit/local_z` | 8.1 | `CZ gate count`（int64，無單位） | `Target`, `Projection`, `CZ gate count` |
| `two_qubit/local_z_heralded` | 4.1 | `CZ gate count`（int64，無單位） | `Target`, `Projection`, `CZ gate count`, `X mask` |

`Drive coordinate` 的數值取自同維度的頻率或相對相位 dataset。固定維度不另存座標：`Spectator preparation` 依 I、Xπ，`Projection` 依 X、Y，`Target` 依 Qubit1、Qubit2，`X mask` 依 II、IX、XI、XX。[存讀與分析的步數檢查](../../zcu_lab/v2/two_qubit/README.md#固定步數的檢查)：`X mask` 長度為 4，其他固定維度長度為 2。Result 沿用 MHz、µs 和 deg。

`/vars/Class counts` 是 float64 未正規化計數，單位 `count`。普通版的分類維度依序是 `Class counts.Terminal Qubit1`、`Class counts.Terminal Qubit2`；Heralded 版在其前面多 `Class counts.Herald Qubit1`、`Class counts.Herald Qubit2`。每個分類維度有同名的字串 dataset，依當次的分類順序保存；可用的校準另存 `.Confusion matrix`，列是實際類別，欄是判讀類別。不從三欄推定 Other 或 f，也不從 cfg 補缺表。已量測但某類無樣本存 0，未量測的點保留 NaN。

## 舊檔與 Labber

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。Major 3 使用 `/vars/sums` 的附軸資料及 `/docs/run_values` 內的 `readout_classes`。缺少歷史分類清單的檔案仍不可直接 Load，依原紀錄選用可讀的版本：[Chevron／Constructive phase／CZ amplitude](2026-12-27-target-state-rb-readout-classes.md)、[Conditional phase／Local Z](2026-12-27-conditional-and-local-z-readout-classes.md)、[兩個 Heralded 版](2026-12-28-heralded-phase-local-z-readout-classes.md)。

Labber 從同一份 Result 匯出原來的 `sums` 通道、數字步進軸與 SI 座標，不含標籤或讀錯機率表。要重做分類條件分析，使用 Native Run。
