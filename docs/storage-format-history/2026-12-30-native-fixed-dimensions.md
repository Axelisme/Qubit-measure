**讀者：** operator、lab-author、framework-dev。辨認 Native 4 的固定索引標籤，判斷無標籤或長度不符的檔案能否讀取。

# Native 4 固定維度的長度與標籤

`format_version` 仍為 `4.0`。固定標籤存放在使用該維度的每個 dataset 上。以 `/vars/Class counts` 為例，HDF5 屬性 `attrs.labels.Projection` 是依序列出 X、Y 的字串向量。沒有新增座標 dataset，Labber 的通道與數字軸不變。

| 資料 | 可辨認的變化 |
| --- | --- |
| [雙 qubit 聯合計數](../../zcu_lab/v2/two_qubit/README.md#固定步數的檢查) | 依實驗在 `Class counts` 標示 `Spectator preparation`、`Projection`、`Target`、`Prepared Qubit1`、`Prepared Qubit2`、`X mask` 或 `Arm`。步數錯誤的檔案現在讀回時就會失敗。 |
| [GE 讀出最佳化](2026-12-29-twotone-ro-optimization-native-v4.md) | Freq、FreqGain、Length 和 Auto 的 `IQ sums` 用 `attrs.labels.Prepared State` 標示 g、e。Auto 的 `Confirmation IQ sums` 存在時也有這項屬性。 |
| [讀出鏈 Auto](2026-12-29-native-chain-tune.md#auto-的搜尋點與確認點) | `points` 和選填的 `confirm_point` 各自以 `attrs.labels.Parameter` 標示 Frequency、Gain、ADC window。 |
| [讀出鏈的 Rabi 與時域實驗](2026-12-29-native-chain-time.md)、[讀出鏈調參](2026-12-29-native-chain-tune.md) | `sums` 以 `attrs.labels.Statistic` 依序標示 49 或 56 個統計欄名。Auto 的 `confirm_sums` 存在時也有這項屬性。 |

## 讀取舊檔

缺固定標籤時，[Result](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result) 仍檢查長度，不升版、不補寫原檔。長度正確不能證明原來的順序，請核對當時的實驗定義。若檔案的標籤與宣告不符，保留原檔，用寫入時的版本核對，不要刪掉標籤強行載入。

當次分類標籤和 IQ 特徵欄名仍須存在。只有長度限制的維度不會多出標籤，例如 Single-shot T1 的兩種準備和 Power QND 的八個分支。

## 讀出鏈欄名改存為屬性

早期的開發版檔案把 49 或 56 個欄名存成 `/vars/Statistic labels`，沒有 `attrs.labels.Statistic`。現行程式不寫也不讀這個 dataset。這類檔案仍可讀，但只核對欄數。例外是把座標或確認點分欄存放的 Auto 檔，見[讀出鏈 Auto 的舊檔](2026-12-29-native-chain-tune.md)。要確認欄序，請直接拿檔案裡的 `Statistic labels` 與[讀出鏈的欄名](../../zcu_lab/v2/chain/README.md#統計欄名的存讀)比對。
