# T1 讀出鏈樣本紀錄的單側上限

**讀者：** operator、lab-author、framework-dev、agent。辨識只有上限的 T1 讀出鏈樣本，並在分析前篩除。

本條目記錄歷史格式。現行寫入規則見[標準誤格式](2026-12-17-readout-chain-t1-standard-error.md)，既有紀錄保持原樣。

當時新寫入的 `readout_chain_t1` 樣本紀錄新增 `t1_upper95_us`。三個欄位都以 µs 為單位。

| T1 區間 | `t1_us` | `t1_err_us` | `t1_upper95_us` |
| --- | --- | --- | --- |
| 雙側 68% | 點估計 | 68% 區間寬度的一半 | null |
| 只有單側 95% 上限 | 點估計 | null | 上限 |

要排除只有上限的樣本，篩掉 `t1_upper95_us` 有值的列。舊列缺少這個欄位，不能用它辨識舊的單側上限。舊紀錄不重寫或補欄。這個欄位只存在樣本紀錄；Run 的變數與 cfg 版本見 [49 維存檔格式](2026-12-12-readout-chain-t1-stats49.md)。
