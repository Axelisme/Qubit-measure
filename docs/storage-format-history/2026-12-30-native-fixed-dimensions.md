**讀者：** operator、lab-author、framework-dev。辨認 Native 4 的固定索引標籤，判斷無標籤或長度不符的檔案能否讀取。

# Native 4 固定維度的長度與標籤

`format_version` 仍為 `4.0`。固定標籤存放在使用該維度的每個 dataset 上。以 `/vars/Class counts` 為例，HDF5 屬性 `attrs.labels.Projection` 是依序列出 X、Y 的字串向量。沒有新增座標 dataset，Labber 的通道與數字軸不變。

| 資料 | 可辨認的變化 |
| --- | --- |
| [雙 qubit 聯合計數](../../zcu_lab/v2/two_qubit/README.md#固定步數的檢查) | 依實驗在 `Class counts` 標示 `Spectator preparation`、`Projection`、`Target`、`Prepared Qubit1`、`Prepared Qubit2`、`X mask` 或 `Arm`。步數錯誤的檔案現在讀回時就會失敗。 |
| [GE 讀出最佳化](2026-12-29-twotone-ro-optimization-native-v4.md) | Freq、FreqGain、Length 和 Auto 的 `IQ sums` 用 `attrs.labels.Prepared State` 標示 g、e。Auto 的 `Confirmation IQ sums` 存在時也有這項屬性。 |
| [讀出鏈 Auto](2026-12-29-native-chain-tune.md#auto-的搜尋點與確認點) | `points` 和選填的 `confirm_point` 各自以 `attrs.labels.Parameter` 標示 Frequency、Gain、ADC window。 |

## 讀取舊檔

缺固定標籤時，[Result](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result) 仍檢查長度，不升版、不補寫原檔。長度正確不能證明原來的順序，請核對當時的實驗定義。若檔案的標籤與宣告不符，保留原檔，用寫入時的版本核對，不要刪掉標籤強行載入。

當次分類標籤、IQ 特徵欄名和讀出鏈的 `Statistic labels` 仍須存在。只有長度限制的維度不會多出標籤，例如 Single-shot T1 的兩種準備和 Power QND 的八個分支。
