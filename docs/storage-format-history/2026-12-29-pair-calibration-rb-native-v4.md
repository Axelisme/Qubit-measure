**讀者：** operator、lab-author、framework-dev。查雙 qubit GE、RB 與 Heralded RB 的 Native 陣列和舊檔讀取方式。

# 雙 qubit GE 與 RB 的 Native major 4

新 Run 用 `format="zcu.container"`、`format_version="4.0"`。Tag 仍與 registry key 同名，cfg 版號和取數方式不變。下表維度依 NumPy 順序。

| Tag | Cfg 版號 | 量測 dataset | 掃描及批次維度 |
| --- | --- | --- | --- |
| `two_qubit/singleshot_ge` | 1.0 | `Signal`（complex128，a.u.） | `Qubit`, `Preparation`, `Shot Index` |
| `two_qubit/rb` | 9.1 | `Class counts`（float64，count） | `Seed`, `Arm`, `Clifford depth` |
| `two_qubit/rb_heralded` | 7.1 | `Class counts`（float64，count） | `Seed`, `Arm`, `Clifford depth`, `X mask` |

GE 的 `Qubit` 依序是 Qubit1、Qubit2；`Preparation` 依序是 gg、ge、eg、ee，第一個字母是 Qubit1。兩者以 `Signal` 的標籤屬性保存。`Shot Index` 從 0 起。三個維度都[不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。兩顆的 IQ 在同一準備態、同一 shot index 是同一發。IQ 除以 ADC 積分長度，不扣 offset。被篩掉的發和未量的準備態保留 NaN。Analyze 仍從逐發觀測校準，不要求 cfg。

兩個 RB 的 `Seed` 和 `Clifford depth` 是無單位的 int64 座標。`Arm` 的索引 0、1 分別是 reference、CZ interleaved。`X mask` 的索引 0–3 依序是 II、IX、XI、XX。Arm 與 mask 不另存座標。[存讀與分析的步數檢查](../../zcu_lab/v2/two_qubit/README.md#固定步數的檢查)：兩個 RB 的 `Arm` 長度都是 2，Heralded RB 的 `X mask` 長度是 4。

普通 RB 的分類維度是 `Class counts.Terminal Qubit1`、`Class counts.Terminal Qubit2`。Heralded 版在其前面多 `Class counts.Herald Qubit1`、`Class counts.Herald Qubit2`。每條分類維度有同名 dataset，存當次有序類別名稱。有可用的讀錯機率表時另存 `.Confusion matrix`，列是實際類別，欄是判讀類別。沒有表時不由 cfg 補表，不把三類推定成 g/e/Other 或 g/e/f。

RB 保存未正規化的計數。有量測但零發是 0，未量座標是 NaN。普通版的返回率分母包含所有保留的終端類別。Heralded 版依 herald g/e 與 X mask 決定準備態，分母包含該組的所有終端類別；不把 herald Other 或 f 算成準備態。兩個 RB 的完整 Analyze 都仍需要 cfg。

## 舊 Native 與 Labber

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。Major 3 的 GE 使用附軸 `data`。兩個 RB 使用 `sums` 和 `docs/run_values/values/readout_classes`。原檔不改寫、不轉檔。缺少類別清單或分類前軸不相容的舊 RB 仍不可直接 Load，分別參照 [普通 RB 的類別變更](2026-12-27-target-state-rb-readout-classes.md)、[Heralded RB 的類別變更](2026-12-27-heralded-spectra-rb-readout-classes.md)與 [Heralded RB 的 X mask 變更](2026-12-21-rb-heralded-x-mask.md)。

Labber 沿用歷史單通道：GE 是 `data`（a.u.），軸依序是 `Qubit`、`Preparation (0=gg, 1=ge, 2=eg, 3=ee)`、`Shot Index`；兩個 RB 都是 `sums`（無單位），依序是 `Seed`、`Arm`、`Clifford depth`、Heralded 版的 `X mask (0=II, 1=IX, 2=XI, 3=XX)`，最後接各讀出的數字分類軸。Labber 的軸均無單位。不把 Native 類別名稱或機率表匯成通道；要重做校正與分析時用 Native Run。
