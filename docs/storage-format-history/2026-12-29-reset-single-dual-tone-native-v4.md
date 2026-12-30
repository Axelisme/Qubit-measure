**讀者：** operator、lab-author。查單音與雙音 reset 的座標、保存欄位與舊檔支援。

# 單音與雙音 reset 的 Native major 4

五個入口用 `RunSpec` 寫 Native major 4。持久 tag 的前綴仍是 `twotone/reset/`，cfg schema 仍是 `3.0`。不改取數、不轉換既有資料。

| Tag 後綴 | 主陣列 | NumPy 掃描維度 | 座標 |
| --- | --- | --- | --- |
| `single_tone/freq` | `Signal` | `Frequency` | Reset drive 的 RF 頻率，存 Hz、讀回 MHz |
| `single_tone/length` | `IQ sums` | `Length` | Reset pulse 的長度，存 s、讀回 µs |
| `dual_tone/freq` | `Signal` | `Frequency1`、`Frequency2` | Tone 1、tone 2 的 RF 頻率，存 Hz、讀回 MHz |
| `dual_tone/length` | `IQ sums` | `Length` | Tone 1 的長度，存 s、讀回 µs；tone 2 保持 cfg 的長度差 |
| `dual_tone/power` | `Signal` | `Power1`、`Power2` | Tone 1、tone 2 的 gain，存檔和讀回皆為 a.u. |

頻率與 gain 掃描的 `Signal` 是複數平均 IQ，沒有逐發統計。雙音圖的兩條座標各自保存，等長也不共用。Dual-tone freq 用 host 逐點設定 tone 2 時，將取數順序轉回 tone 1 在前、tone 2 在後；板上掃兩軸時直接取得此順序。

兩種長度掃描的 `IQ sums` 以 `IQ sums.Moment` 為末軸。欄序為 `1`、`I`、`Q`、`I²`、`IQ`、`Q²`，各欄累加結尾讀出經 offset 校正的同發特徵。Run 和 Load 都可用 `result.stats.readout` 取得具名總和、實收發數和平均。Native 不另存同點的平均。缺測以 NaN 表示；零發不能求平均或 SEM。分析仍沿共同 IQ 主軸投影；有足夠 shots 才可估 shot SEM。

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。離線還原頻率與 gain 掃描時讀原有 `data`；長度掃描另外讀選填的 `iq_moments`，並核對歷史矩欄序與 `data` 的長度座標。長度只有平均時，重新保存只寫 `Average IQ`，不推估發數或矩。舊檔同時有兩者時，有總和的點以總和求平均；無總和但有平均的點保留在 `Average IQ`，其他位置填 NaN。

五個入口的 Labber 檔仍只匯出一個名為 `data` 的複數平均 IQ 通道，訊號單位為 a.u.。匯出仍用原座標名稱與單位。雙音圖的 Labber step 先列內層 tone 2，再列外層 tone 1。Labber 不匯出 Native 的 `Signal` 名稱或 IQ 總和欄。
