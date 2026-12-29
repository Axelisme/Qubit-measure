**讀者：** operator、lab-author、framework-dev。查 Twotone 時域量測的存讀格式、單位與歷史檔案的處理。

# Twotone 時域量測的 Native major 4

這六個入口的新 Run 寫 `zcu.container` 4.0。持久 tag 和 `cfg_schema_version` 不變。下表的維度按 NumPy 順序列出。

| Native tag | Cfg schema | 變數與維度 |
| --- | --- | --- |
| `twotone/ge/t1` | `4.0` | `IQ sums`：`Time`、`IQ sums.Moment`。線性與 decay 格點同契約。 |
| `twotone/ge/t1_with_tone` | `3.0` | `Signal`：`Time`。只取平均，與一般 T1 共用 Result。 |
| `twotone/ge/t1_with_tone_sweep` | `4.0` | `Signal`：`Readout Gain`、`Time`。Gain 為 float64，單位 a.u.。 |
| `twotone/ge/t2echo` | `4.0` | `IQ sums`：`Time`、`IQ sums.Moment`。時間是兩個半延遲加總的格點。 |
| `twotone/ge/t2ramsey` | `4.0` | `IQ sums`：`Time`、`IQ sums.Moment`。時間是單一 Ramsey 等待格點。 |
| `twotone/ge/cpmg` | `4.0` | `Actual time`、`Requested time`、`Signal`：`Number of Pi`、`Time point`。 |

`Time` 是一維 float64，Result 用 µs，Native 存 s。CPMG 的時間也使用這組單位。其 `Requested time` 是每個 count 的要求格點，`Actual time` 是分析用的板卡量化格點。兩份時間陣列都和 IQ 用同一索引。各 count 的格點可以不同。`Number of Pi` 是 int64，單位 count，依取數順序保存。不另存 `Time point` 座標。

`IQ sums` 以 float64 保存同一批 shots 的 offset 校正二階總和。`IQ sums.Moment` 的欄序是 `1`、`I`、`Q`、`I²`、`IQ`、`Q²`。從 `result.stats.readout` 讀發數、平均與矩；分析用這批總和估計 shot SEM。Native 不重複存平均。只取得平均的來源，包括 Coherence 與單 qubit Overnight，存 complex128 `Signal`，單位 a.u.，不補發數或矩。缺測點仍是 NaN。

Echo 和 Ramsey 的 `Actual detune` 是當次量化的 phase ramp 頻率，不是擬合的頻率。Result 用 MHz，Native 用 Hz，陣列是零維。未知時沒有 dataset，已知為 0 時保存零。不用 cfg 的名目 detune 填補。

## 歷史 Load 與 Labber

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。離線還原時，T1、Echo 和 Ramsey 的舊 `iq_moments` 須使用 0–5 欄序並對齊 `data` 的時間。離線工具由這些總和還原具名統計。只有平均的來源仍讀原值。若只有部分點缺少總和，`Signal` 只保留這些點的平均，其他位置填 NaN。Echo 和 Ramsey 從歷史 `docs/run_values` 還原當次 detune，沒有記錄時還原為 `None`。舊 CPMG 只還原已存的量化時間，要求時間不從 cfg 回填。

除 CPMG 外，Labber 仍輸出單一 `data` 通道。Inner-first 先列 `Time`，掃 tone 再列 `Readout Gain`。CPMG 保留 `lengths`、`signals` 兩個通道，inner-first 為 `Time Index`、`Number of Pi`，兩個 Labber 軸維持 a.u.。`lengths` 保存以秒為單位的量化時間。Labber 不輸出要求時間、當次 detune 或矩。

[Coherence 的重新匯出](../../zcu_lab/workflows/definitions.md#獨立-run-轉換)用各 lifetime 的宣告重讀明確點名的來源。只讀 major 4，交付 `data` 及以秒為單位的實際 `Time`。
