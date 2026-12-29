**讀者：** operator、lab-author、framework-dev。辨認 Native 4 的固定索引標籤，判斷無標籤、多出座標或長度不符的檔案能否讀取。

# Native 4 固定維度的長度與標籤

`format_version` 仍為 `4.0`。固定標籤存放在使用該維度的每個 dataset 上。以 `/vars/Class counts` 為例，HDF5 屬性 `attrs.labels.Projection` 是依序列出 X、Y 的字串向量。標籤不另存成座標 dataset，Labber 的通道與數字軸不變。

| 資料 | 可辨認的變化 |
| --- | --- |
| [雙 qubit 聯合計數](../../zcu_lab/v2/two_qubit/README.md#固定步數的檢查) | 依實驗在 `Class counts` 標示 `Spectator preparation`、`Projection`、`Target`、`Prepared Qubit1`、`Prepared Qubit2`、`X mask` 或 `Arm`。步數錯誤的檔案現在讀回時就會失敗。 |
| [GE 讀出最佳化](2026-12-29-twotone-ro-optimization-native-v4.md) | Freq、FreqGain、Length 和 Auto 的 `IQ sums` 用 `attrs.labels.Prepared State` 標示 g、e。Auto 的 `Confirmation IQ sums` 存在時也有這項屬性。 |
| [讀出鏈 Auto](2026-12-29-native-chain-tune.md#auto-的搜尋點與確認點) | `points` 和選填的 `confirm_point` 各自以 `attrs.labels.Parameter` 標示 Frequency、Gain、ADC window。 |
| [讀出鏈的 Rabi 與時域實驗](2026-12-29-native-chain-time.md)、[讀出鏈調參](2026-12-29-native-chain-tune.md) | `sums` 以 `attrs.labels.Statistic` 依序標示 49 或 56 個統計欄名。Auto 的 `confirm_sums` 存在時也有這項屬性。 |

## 固定座標不再另存

下列實驗的新檔少了固定座標或純索引的 dataset。陣列的維度名稱、順序和數值都沒變。固定順序改記在使用該維度的陣列上，屬性名是 `attrs.labels.<維度>`。純索引從 0 起依序編號，由陣列長度就能得知。

| Tag | 不再有的 dataset | 標籤，依索引順序 |
| --- | --- | --- |
| `mux/singleshot/ge` | `Probe On`、`Shot Index` | `Probe On`：Off、On |
| `singleshot/ge` | `Prepared State`、`Shot Index` | `Prepared State`：Probe off、Probe on |
| `singleshot/qutrit_population` | `Prepared State`、`Shot Index` | `Prepared State`：g、e、f |
| `singleshot/reset_check` | `Reset State` | Before reset、Reset only、Reset + Rabi |
| `singleshot/amp_rabi`、`singleshot/len_rabi` | `Shot Index` | 純索引，無標籤 |
| `singleshot/check` | `shot` | 純索引，無標籤 |
| `two_qubit/singleshot_ge` | `Qubit`、`Preparation`、`Shot Index` | `Qubit`：Qubit1、Qubit2。`Preparation`：gg、ge、eg、ee |
| `twotone/ge/allxy` | `Gate Pair Index` | 21 組 gate，例如 `X180, Y180`，先打的在前 |
| `twotone/ge/ckp` | `Initial State` | g、e |
| `twotone/ge/dispersive` | `Amplitude` | Pulse off、Pulse on |
| `twotone/ge/ro_optimize/weights` | `Prepared State` | g、e |
| `twotone/reset/bath/freq_gain` | `Pi2 Phase` | Offset 0 deg、Offset 90 deg、Offset 180 deg、Offset 270 deg |
| `twotone/reset/bath/length` | `Pi2 Phase` | 0 deg、90 deg、180 deg、270 deg |
| `twotone/reset/flux/gain`、`twotone/reset/flux/length` | `Before reset pi`、`After reset pi` | 兩個維度都是 Off、On |
| `twotone/reset/rabi_check` | `Reset` | Rabi、Rabi + reset、Rabi + reset + Rabi |
| `jpa/check` | `JPA Output` | Off、On |
| `jpa/auto_optimize` | `Iteration` | 純索引，無標籤 |

早期的開發版檔案仍有這些 dataset，沒有對應的標籤。現行程式仍讀得到量測陣列。它只核對長度：固定維度要有宣告的格數，多出的 dataset 要和同名維度等長。它不核對多出的 dataset 內容，也不放進 Result。要確認順序，請直接看檔案裡的 dataset。

Labber 匯出的通道、數字軸和單位不變。匯出時才產生這些軸。[離線遷移](../../migrations/README.md)讀舊檔時要求索引軸是 0 到 N−1，否則拒讀。Single-shot GE、Rabi、Check 和 JPA Check 原本只要求整數。

`twotone/ge/rb` 的 `Arm (0=reference, 1=interleaved)` 和三個 ZigZag 的 `Times` 仍是座標 dataset。前者依當次設定有一或兩支，後者是實際掃描的重複次數。

## 讀取舊檔

缺固定標籤時，[Result](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result) 仍檢查長度，不升版、不補寫原檔。長度正確不能證明原來的順序，請核對當時的實驗定義。若檔案的標籤與宣告不符，保留原檔，用寫入時的版本核對，不要刪掉標籤強行載入。

當次分類標籤和 IQ 特徵欄名仍須存在。只有長度限制的維度不會多出標籤，例如 Single-shot T1 的兩種準備和 Power QND 的八個分支。

## 讀出鏈欄名改存為屬性

早期的開發版檔案把 49 或 56 個欄名存成 `/vars/Statistic labels`，沒有 `attrs.labels.Statistic`。現行程式不寫也不讀這個 dataset。這類檔案仍可讀，但只核對欄數。例外是把座標或確認點分欄存放的 Auto 檔，見[讀出鏈 Auto 的舊檔](2026-12-29-native-chain-tune.md)。要確認欄序，請直接拿檔案裡的 `Statistic labels` 與[讀出鏈的欄名](../../zcu_lab/v2/chain/README.md#統計欄名的存讀)比對。
