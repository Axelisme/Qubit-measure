**讀者：** operator、lab-author。查閱 Bath reset、Flux reset 與 Rabi check 的保存欄位與舊檔相容性。

# Bath、Flux reset 與 Rabi check 的 Native major 4

新的 Run 用 Native major 4 寫 `/vars` 具名陣列。六個入口保留原有的 `twotone/reset/` tag 與 cfg schema `3.0`。切換不改取數方式，也不改寫既有資料。

| Tag 後綴 | 主陣列維度，依 NumPy 順序，不含末軸 IQ 特徵 | 座標 |
| --- | --- | --- |
| `bath/freq_gain` | `Pi2 Phase`, `Cavity drive Gain`, `Cavity Frequency` | 相位偏移 0、90、180、270 deg，增益 a.u.，頻率以 Hz 存、以 MHz 讀回 |
| `bath/length` | `Length`, `Pi2 Phase` | 量化的 qubit tone 長度以 s 存、以 µs 讀回，絕對相位 0、90、180、270 deg |
| `bath/phase` | `Phase` | 量化的絕對相位，deg |
| `flux/gain` | `Before reset pi`, `After reset pi`, `Flux reset gain` | 開關索引 0 為未施加、1 為施加，增益 a.u. |
| `flux/length` | `Before reset pi`, `After reset pi`, `Flux reset length` | 同上，長度以 s 存、以 µs 讀回 |
| `rabi_check` | `Reset`, `Amplitude` | 分支依序為 Rabi、Rabi + reset、Rabi + reset + Rabi，增益 a.u. |

`Pi2 Phase`、兩個 pi 開關和 `Reset` 的順序固定，[改以標籤屬性保存，不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存)。

只有 `bath/freq_gain` 的主陣列是平均 `Signal`。其餘入口存 `IQ sums`，末軸 `IQ sums.Moment` 標示 `[1, I, Q, I², IQ, Q²]`。各列累加結尾讀出經 offset 校正的同發特徵。Run 與 Load 都用該列的實收發數求平均，不另存同點的複數 IQ。沒量到的統計為 NaN；零發的平均也為 NaN。`Average IQ` 只存沒有對應總和的平均，其餘位置為 NaN。Bath length 的 Run 對每個量到的點都存總和；只有離線還原的舊檔會用到 `Average IQ`。

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。離線還原舊資料時核對 `data` 軸序及選填 `iq_moments` 的座標。只有平均的點不推估發數或矩。六個入口的 Labber 都保留單一通道 `data`，內容是平均 IQ 與原掃描座標，不匯出矩或統計欄序。`bath/freq_gain` 的 `Signal` 是 Native 陣列名，不是 Labber 通道名。
