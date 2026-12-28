# Chevron、Constructive phase、CZ amplitude 與 Paired RB 的終端讀出類別

**讀者：** operator、lab-author、framework-dev、agent。辨認這四個一般版實驗的 Native 檔案與讀取限制。

| Tag | `cfg_schema_version` |
| --- | --- |
| `two_qubit/chevron` | 7.1 → 7.2 |
| `two_qubit/constructive_phase` | 7.1 → 7.2 |
| `two_qubit/cz_amplitude` | 8.1 → 8.2 |
| `two_qubit/rb` | 9.0 → 9.1 |

`sums` 保留原本的掃描座標、標籤和單位。最後兩軸是 Qubit1 和 Qubit2 的分類欄，每軸有 2 或 3 欄。`docs/run_values` 的 `readout_classes` 依這個順序保存各軸的類別名稱與讀錯機率表。Analyze 使用當次保存的表，不取目前校準。未量的點仍為 NaN。Heralded 版 RB 不變。

缺 `readout_classes` 的檔案不接受 Load，不猜測類別，也不轉檔。用 `0f41afbcc` 離線讀取舊檔。若類別與計數可讀但 cfg 版本不相容，仍可由已存統計校正終端比例；需要掃描與目標設定的完整 Analyze 會明確拒絕。
