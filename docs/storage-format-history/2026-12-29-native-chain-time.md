**讀者：** operator、lab-author、framework-dev、agent。辨識讀出鏈 Rabi 和時域實驗的新舊 Native 檔。

# 讀出鏈 Rabi 和時域實驗的 Native major 4

六個入口新寫 `format="zcu.container"`、`format_version="4.0"`。實驗 tag 與 cfg 版號不變。以下名稱是 `/vars` 下的 dataset。長度和時間都存實際播放值或實際等待值，不從名目 cfg 重算。

| Tag | `cfg_schema_version` | 掃描 dataset | 存檔單位 |
| --- | --- | --- | --- |
| `chain/amp_rabi` | `2.0` | `Gain` | 無因次，1 代表滿刻度 |
| `chain/len_rabi` | `2.0` | `Length` | `s`，含 flat-top 的固定前後沿 |
| `chain/t1` | `4.1` | `Delay` | `s`，不打 X180 |
| `chain/t2echo` | `2.0` | `Time` | `s`，π 前後兩段等待的總長 |
| `chain/t2ramsey` | `2.0` | `Time` | `s`，兩個 π/2 之間的等待 |
| `chain/x180_t1` | `2.0` | `Time` | `s`，X180 後的等待 |

`sums` 是 `float64`，維度依序為上表的掃描軸和 `Statistic`。`sums` 的 HDF5 屬性 `attrs.labels.Statistic` 保存 49 欄的名稱和順序，對應 [ReadoutChainSums](../../lib/zcu_tools/analysis/readout_chain/stats.py)。`a`、`b` 是同區塊的兩次讀出，`m` 是它們的平均，`n` 是同一輪下一個區塊的平均。標籤只命名欄位，不存第二份 IQ 平均。Load 拒絕欄數不是 49 的檔案。檔案有這項屬性時，也拒絕欄序不符的檔案。早期的開發版把標籤另存成 `Statistic labels` dataset，見[讀出鏈欄名改存為屬性](2026-12-30-native-fixed-dimensions.md#讀出鏈欄名改存為屬性)。

`block_counts` 和 `pair_counts` 是共用掃描軸的 `int64` 計數，單位為 `count`。兩次讀出組成一個區塊，相鄰區塊的配對不跨掃描點或輪次。未量測點的 `sums` 全為 NaN，兩種計數皆為零。不保存逐發 IQ。這六個入口不使用讀出調參的五讀區塊。

Echo 和 Ramsey 另存 `Actual detune`。它是硬體量化後的相位斜坡頻率，單位為 `Hz`，是零維純量。未知時不寫；已知是零就寫零。Echo 在 Analyze 用這個值固定條紋頻率，未知時不以 cfg 代填。Ramsey 本身擬合條紋頻率，寫回使用保存的實際斜坡。

## 歷史 Native 與 Labber

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。Major 3 的統計欄位按舊順序排列，Echo 和 Ramsey 的斜坡記在 `docs/run_values`。`chain/t1` 的 cfg `4.0` 若沒有 `sampling`，仍還原為 `linear`。不批次轉檔，不改寫舊檔；退役的同名 `1.0` 實驗與前一版 `readout_chain_t1` tag 不因此恢復支援。

Labber 仍各自匯出 `sums`、`block_counts`、`pair_counts` 三個 log。`sums` 的 `Statistic` 是數值索引 0–48；Labber 不另匯出標籤或 `Actual detune`。Native 檔才是 Load 和重分析的正本。
