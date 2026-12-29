**讀者：** operator、lab-author、framework-dev。查 Twotone 頻譜與診斷的座標、版本和舊檔讀取方式。

# Twotone 頻譜與診斷的 Native major 4

新 Run 寫 `zcu.container` 4.0。`/vars/data` 是原有的複數平均 IQ（`complex128`，`a.u.`），不另取 raw shots 或 IQ 矩。NaN 仍表示未量測點。每個掃描維度有一個同名的一維實數座標。維度名稱按 NumPy 順序保存，Load 不從長度判斷方向。

| Native tag | Cfg schema | `/vars/data` 維度（由外到內） |
| --- | --- | --- |
| `twotone/freq` | `3.0` | `Frequency` |
| `twotone/flux_dep/freq` | `3.1` | `Flux device value`、`Frequency` |
| `twotone/power_dep` | `3.0` | `Power`、`Frequency` |
| `twotone/ge/ckp` | `3.0` | `Initial State`、`Resonator Frequency`、`Qubit Frequency` |
| `twotone/ge/dispersive` | `3.0` | `Amplitude`、`Frequency` |
| `twotone/ge/ac_stark` | `4.0` | `Stark Pulse Gain`、`Frequency` |
| `twotone/ge/ac_stark_ramsey` | `4.0` | `Stark Pulse Gain`、`Time` |

所有頻率在盤上是 Hz，Result 與 Analyze 圖用 MHz。Ramsey 時間在盤上是 s，Result 用 µs。`Power` 和 `Stark Pulse Gain` 是 DAC 振幅（`a.u.`），不是 dBm。`Flux device value` 保留裝置值、不換算；座標沿用 `a.u.`，實際 bias 單位讀同次 `cfg.flux_unit`。

`Initial State`（CKP）和 `Amplitude`（Dispersive）的索引 0、1 各自表示略過及施加準備脈衝。它們不是讀出分類或純度，順序以標籤屬性保存，[不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。Load 核對標籤與 `data` 維度；即使 Dispersive 的頻率也只有兩點，互換掃描維度名稱仍會拒讀。

## Load 與匯出

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。`twotone/freq` 的 major 3 頻率存 MHz；其他頻率軸原本就存 Hz。GUI registry key、持久 tag 和 cfg schema 版號不變。若歷史 cfg 的具體設定無法重建，保留可用 Result，不借用目前表單。舊檔不轉寫；歷史 Labber 檔仍走[離線遷移](../../migrations/README.md)，不由 Notebook 或 Measure Load 直接匯入。

Labber 匯出仍只包含 `data` 與其步進軸，CKP 保留同一個三維 log。匯出頻率使用新宣告的 Hz；CKP 和 Dispersive 的準備軸單位改為空字串。獨立校準 workflow 的單次頻率掃描使用同一份 `twotone/freq` 宣告。Trace 讀取 `data`，頻率用 Hz，保留原複數值。
