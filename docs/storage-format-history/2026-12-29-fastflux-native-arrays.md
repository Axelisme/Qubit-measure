**讀者：** operator、lab-author、framework-dev、agent。辨認 Fastflux Run 的座標、單位與可用的舊檔讀取入口。

# Fastflux 改用 Native major 4

六個 Fastflux 入口的新 Run 寫 `format="zcu.container"`、`format_version="4.0"`。實驗 tag 及 `cfg_schema_version="3.0"` 不變。`/docs/cfg` 保留要求的掃描。`/vars` 保存 Result 的硬體量化座標，不以要求值替代。

## 具名陣列

`/vars/data` 保存複數平均 IQ，dtype 是 `complex128`，單位是 `a.u.`。未取得的點保持 NaN。不新增發數、矩或分類資料。下表的每個維度都有一份同名座標 dataset，dtype 是 `float64`。維度依 NumPy 順序排列。

| 實驗 tag | `data.dims`，含座標存檔單位 | 座標的意義 |
| --- | --- | --- |
| `fastflux/distortion/acc_phase` | `Wait Time`（s）、`Phase`（deg） | 第一支 π/2 開始前的等待、第二支 π/2 的投影相位 |
| `fastflux/distortion/freq` | `Wait Time`（s）、`Frequency`（Hz） | Qubit probe 開始前的等待、probe 載波頻率 |
| `fastflux/distortion/phase` | `Wait Time`（s）、`Phase`（deg） | π/2 脈衝對開始前的等待、第二支 π/2 的投影相位 |
| `fastflux/mist` | `Flux Pulse Gain`（a.u.）、`Mist Pulse Gain`（a.u.） | 兩支脈衝各自的 DAC gain，不是 gain 平方或光子數 |
| `fastflux/t1` | `Flux Pulse Gain`（a.u.）、`Time`（s） | Flux pulse 的 DAC gain 與脈衝時長 |
| `fastflux/twotone` | `Flux Pulse Gain`（a.u.）、`Frequency`（Hz） | Flux pulse 的 DAC gain 與 qubit probe 載波頻率 |

Result 仍用 µs 與 MHz。Analyze 用已保存的脈衝設定，將失真掃描的等待座標移到相應的脈衝中心或脈衝對中點。Accumulated phase 的相位與 detuning 結果分別用 rad 與 MHz；local phase 圖用 deg。兩者存入 `Phase` 的都是投影掃描座標，不是分析結果。即使兩張圖有相同形狀，Load 也會拒絕與目前入口 tag 不符的 Run。

## 舊檔與 Labber

在原實驗入口直接 Load 同 tag 的 Native major 3，無須轉檔。`RunSpec.native_v3` 保留原附軸和 cfg 對應；離線舊資料匯入仍使用這套映射。兩種 Native 版本都不從當前表單補歷史 cfg。要按脈衝設定分析的失真實驗在 cfg 不可用時仍可讀取 Result，但不能執行 Analyze。

Labber 照常匯出單一 `data` 通道及兩條實際掃描座標，單位不變。座標不是額外的訊號通道。

[回到歷程](INDEX.md)
