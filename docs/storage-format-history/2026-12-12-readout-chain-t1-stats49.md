# T1 讀出鏈的 49 個總和

**讀者：** operator、lab-author、framework-dev、agent。辨識新舊 T1 讀出鏈存檔與各變數的意義。

Tag 仍是 `readout_chain_t1`，`cfg_schema_version` 從 3.0 升為 4.0。
存檔不保留單發 IQ，總和沿用量測的 IQ 單位，不做正規化。

| 變數 | 內層優先的軸 | 形狀、型別與意義 |
| --- | --- | --- |
| `sums` | Statistic（0–48，無單位）、Delay（s） | 點數 × 49，float64；依 [統計量定義](../../lib/zcu_tools/analysis/readout_chain_stats.py) 排列的總和。索引 0 存第 1 維。 |
| `block_counts` | Delay（s） | 點數，int64，單位 count；每點的雙發讀出區塊數。 |
| `pair_counts` | Delay（s） | 點數，int64，單位 count；每點的相鄰區塊配對數。 |

Result 中的等待時間用 µs。未量測的點在兩個計數欄都是 0，總和為 NaN。
相鄰配對跨 cycle，不跨等待點或輪，所以配對數等於區塊數減去該點已完成的輪數。

現行程式不讀含 `n90_sums` 的 [N90 格式](2026-12-06-readout-chain-t1-and-tuning.md#t1-讀出鏈)。後續 [IQ 正規化](2026-12-13-readout-normalization.md) 保留這個 49 維格式，只改 `sums` 所用的 IQ 單位。
Load 顯示 `/vars: missing variables ['block_counts', 'pair_counts', 'sums']`。
舊檔的總和定義不同，只存 cycle 數，無法推回新的相鄰區塊總和與配對數。
要讀取舊結果，請使用更換統計量前的 commit `480c1e279`。
