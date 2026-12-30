**讀者：** operator、lab-author、framework-dev。查 Twotone 脈衝校準、RB 與 ZigZag 的存讀契約。

# Twotone 脈衝控制的 Native major 4

新 Run 寫 `zcu.container` 4.0。實驗 tag 與 `cfg_schema_version` 不變。各掃描座標存為同名的一維陣列。下表按 NumPy 順序列維度，最右側最快變動。

| Native tag | Cfg schema | 量測陣列及座標 |
| --- | --- | --- |
| `twotone/ge/allxy` | `3.0` | `IQ sums`：`Gate Pair Index`、`IQ sums.Moment`。Gate pair 依 AllXY 的 21 組固定順序，以標籤屬性保存，[不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。 |
| `twotone/ge/rabi_length` | `3.0` | `IQ sums`：`Length`、`IQ sums.Moment`。Length 是實際掃描長度，float64，盤上 s、Result µs。只取平均的 workflow 改存 `Signal`，只有 `Length` 維。 |
| `twotone/ge/rb` | `5.0` | `data`：`Seed`、`Arm (0=reference, 1=interleaved)`、`Depth`。三條座標均為 int64。Seed 與 Arm 無單位，Depth 沿用 `a.u.`。 |
| `twotone/ge/zigzag` | `3.0` | `IQ sums`：`Times`、`IQ sums.Moment`。Times 為 int64 重複次數（`a.u.`），從 0 開始。 |
| `twotone/zigzag_scan/freq` | `4.0` | `Signal`：`Times`、`Frequency`。Times 同固定設定；Frequency 是硬體量化的 float64 值，盤上 Hz、Result MHz。 |
| `twotone/zigzag_scan/gain` | `4.0` | `Signal`：`Times`、`Gain`。Times 同固定設定；Gain 是硬體量化的 float64 振幅，盤上和 Result 均用 `a.u.`。 |

`IQ sums` 用 float64 保存經 ADC offset 校正的同發二階總和，末維由 `IQ sums.Moment` 的 `1`、`I`、`Q`、`I²`、`IQ`、`Q²` 標識。Live、分析和 Labber 從同一份總和算平均 IQ，不在 Native 重複寫入平均。只含平均的來源只存 `Signal` 或 `data`（complex128，`a.u.`），不補 shots 或矩。NaN 仍表示缺測格點。RB 的 seed 是對應序列的亂數種子；reference-only 的 Arm 為 `[0]`，interleaved 增加 `1`，不交換兩個 arm。

## 舊檔與 Labber

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。離線還原時，AllXY、LenRabi、固定 ZigZag 如有 `iq_moments`，須與 `data` 共用座標，特徵索引須為 0–5。離線工具逐點從矩重建具名統計和平均 IQ。發數缺測的點沿用舊平均，重存時只在這些點寫入 `Signal` 的值，其他位置填 NaN。若只有 `data`，保留原平均及座標。RB 仍不接受多一條 round 軸的舊檔。兩種 ZigZag 掃描仍不直接讀舊的共用 tag；合規的舊 gain 掃描用歷史版本的[離線轉換](../../migrations/README.md#legacy-zigzag-gain-to-native)。不改寫歷史檔案。

Labber 仍匯出 mean IQ 的 `data` 通道與原有步進軸，不匯出 IQ sums。兩種掃描的 Labber 橫軸仍叫 `Sweep value`，分別存 Hz 和 `a.u.`。LenRabi workflow 的 `rabi.h5` 用[實驗的宣告](../../zcu_lab/v2/twotone/rabi/len_rabi/core.py)保存和讀回，匯出的長度為 s。
