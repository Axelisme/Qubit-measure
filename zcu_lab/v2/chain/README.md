**讀者：** lab-author。依量測目的選實驗，查 IQ 正規化與分析圖。

# 讀出鏈實驗

查相鄰讀出能否配對，讀 [49 維讀出鏈統計](../../../lib/zcu_tools/analysis/readout_chain/README.md#49-維讀出鏈統計)。判斷擬合是否考慮跨點相關，讀[輪首與跨點相關的限制](../../../lib/zcu_tools/analysis/readout_chain/README.md#輪首與跨點相關的限制)。

## 按量測目的選實驗

| 要做什麼 | 入口 |
| --- | --- |
| 量不需 qubit drive 的 T1 | [Readout chain T1](t1/guide.md) |
| 不等熱平衡就校準 π 與 π/2 gain | [Readout-chain amplitude Rabi](amp_rabi/guide.md)（New Tab → chain → amp_rabi）掃驅動 gain，擬合讀出對之間的轉移機率。 |
| 不等熱平衡就校準 π 與 π/2 長度 | [Readout-chain length Rabi](len_rabi/guide.md)（New Tab → chain → len_rabi）掃 const 或 flat_top 的總長，擬合讀出對之間的轉移機率。 |
| 不等熱平衡就量 T2* 和 Ramsey 條紋 | [Readout-chain Ramsey](t2ramsey/guide.md)（New Tab → chain → t2ramsey）掃兩個 π/2 脈衝之間的等待。 |
| 不等熱平衡就量 T2 echo | [Readout-chain echo](t2echo/guide.md)（New Tab → chain → t2echo）在 π 脈衝前後各掃一半等待。 |
| 量冷 qubit 的 T1 和 X180 翻轉機率 | [Readout-chain X180 T1](x180_t1/guide.md)（New Tab → chain → x180_t1）在每對讀出前打 π 脈衝並掃等待。 |
| 用讀出重複性調增益、長度或頻率 | New Tab → `chain` → `ro_optimize`。[Power](ro_optimize/power/guide.md)、[Length](ro_optimize/length/guide.md)、[Frequency](ro_optimize/freq/guide.md) 只把掃描軸獨立成欄位；其他設定跟著所選 Readout 模組。各 guide 說明選點和寫回流程。 |
| 檢查固定長度下的頻率 × gain 全圖 | [`chain/ro_optimize/freq_gain`](ro_optimize/freq_gain/guide.md) 用連讀重複性掃兩軸。完成單軸與 auto 後，用於檢查邊界或可疑的峰、初看新樣品，或有時間看全圖時。Agent 可用 [`readout_tune_freq_gain`](../../recipes/README.md#讀出調參)。 |

自動搜尋三個參數見 [Auto](ro_optimize/auto/guide.md)。振幅超過滿刻度時見[振幅 Rabi 寫回](../measure-authoring.md#振幅-rabi-寫回)。

## 讀出鏈實驗的位置與名稱

**規則。** 振幅 Rabi、長度 Rabi、Ramsey、echo、X180 T1 與 T1 六個讀出鏈實驗放在 `chain/`。目錄、registry key 與存檔 tag 相同，例如 `chain/t1`；MCP recipe 名稱以 `readout_chain_` 開頭，例如 `readout_chain_t1`。讀出調參的 tag（`readout_tune_*`）不在這條規則內。

**依據。** 使用者 2026-12-17 裁定。

## 讀出鏈的 IQ 正規化

T1 與脈衝讀出鏈用第一輪第一個掃描點的第一個 cycle（16 發）當參考。讀出調校用第一輪第一格的前四個五發區塊，不足四個就用該格全部。這裡的 cycle 或區塊是 [`ReadoutNormalizer`](../../../lib/zcu_tools/analysis/readout_normalization.py) 的 repetition，不是[轉移統計用的兩發區塊](../../../lib/zcu_tools/analysis/readout_chain/README.md#49-維讀出鏈統計)。每發 IQ 在累加前用同一中心、尺度正規化，公式及零尺度的失敗條件見 [ReadoutNormalizer 的契約](../../../lib/zcu_tools/analysis/readout_normalization.py)。

Readout auto tuning 以粗看第一格的前四個五發區塊為參考，搜尋各輪與終點補量沿用同一中心和尺度。

檔案不保存參考中心或尺度。T1 與脈衝讀出鏈的 `readout.centers_iq` 與 `readout.noise_sigma` 是本次量測的相對值，不可跨次比較，見[存檔格式紀錄](../../../docs/storage-format-history/2026-12-13-readout-normalization.md)。

## 統計欄名的存讀

**規則。** 欄數相同不代表每一欄的意思相同，所以 `sums` 的最後一維用 [`Dim`](../../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result) 宣告欄名。Rabi 與時域實驗用 [`READOUT_CHAIN_STATISTICS`](../../../lib/zcu_tools/analysis/readout_chain/stats.py) 的 49 個欄名，讀出調參用 [`FIVE_READ_STATISTICS`](../../../lib/zcu_tools/analysis/readout_tuning.py) 的 56 個。兩份欄名各自跟決定加總順序的程式放在一起。

檔案把欄名存在 `sums` 的 `attrs["labels.Statistic"]`，Auto 的 `confirm_sums` 也有一份。欄數不符，或檔案的欄名內容、順序不同就拒讀。檔案沒有欄名時只核對欄數，無法證明欄序。Labber 的步進軸仍是數字。

實驗直接繼承 `BaseResult`，不覆寫 `save()` 或 `load()`。

**依據。** 使用者 2026-12-30 裁定。

## Rabi 與時域實驗的保存

六個 `chain/` Rabi 與時域入口新寫 Native major 4。`sums` 保留原本的 49 個總和，每欄都有[欄名](#統計欄名的存讀)。`block_counts` 和 `pair_counts` 分別是區塊數和相鄰區塊配對數。兩種 T1 分別保留無脈衝的 `Delay` 與 X180 後的 `Time`，不共用 tag 或分析模型。

Load 只接受 Native major 4。[格式紀錄](../../../docs/storage-format-history/2026-12-29-native-chain-time.md)列出各入口的座標、實際 detune 與 Labber 選集。

## 讀出調參的保存

五個 `readout_tune_*` 實驗只讀寫 Native major 4，tag 和 cfg 版號不變。`sums` 最內層的 `Statistic` 有 56 個[具名欄位](#統計欄名的存讀)，依序是五讀區塊數、各次讀出的 IQ 和二階矩總和，以及同區塊的讀出對總和。這不是單發分類計數或 g/e 分離 SNR。未量測的格保留 NaN。

單軸掃描保留 Frequency、Gain 或 Length 座標；雙軸固定先 Frequency、後 Gain。Auto 的 `result.points` 每列是一個搜尋點，依序為頻率（MHz）、帶正負號的 gain、ADC 窗長（µs）。用同一個列索引從 `result.iterations` 取輪次，從 `result.sums` 取該點的總和。同一輪可以有多個搜尋點。終點可能不在已測點上。`result.confirm_point` 另存這三個值，順序和單位與 `result.points` 的一列相同。兩份陣列各自用 [`labels.Parameter`](../../../docs/storage-format-history/2026-12-30-native-fixed-dimensions.md) 標示欄序。

未選出終點時，`confirm_point` 和 `confirm_sums` 都是 `None`。若在補量時停止，保存終點座標及全 NaN 的補量陣列。兩種座標都不換算單位，[離線 probe](../../../lib/zcu_tools/experiment/README.md#offline-experiment-probe) 逐值精確比較。完整陣列、單位和 Labber 通道見[格式紀錄](../../../docs/storage-format-history/2026-12-29-native-chain-tune.md#auto-的搜尋點與確認點)。

## 讀出鏈的共用取數與位數

[`chain.cycle`](cycle.py) 把實驗提供的操作與兩次相同讀出排成八段 cycle。它接收各實驗已量化的掃描座標，負責正規化、逐輪累加及即時相關圖。各實驗仍決定掃描軸和操作。

[`chain.figures`](figures.py) 把結果框的值取三位有效數字，標準誤寫到同一位，太小會顯示零。標準誤大於值的絕對值時，改由標準誤的三位有效數字決定末位；若非零值會剩不到兩位，只有值多寫到兩位。超出一般十進位顯示範圍時用科學記號。寫回與 MCP 保留原始數值。

## 脈衝讀出鏈的分析圖

讀出鏈家族提供 [`draw_pulsed_chain_fit`](figures.py) 作為可選工具。它畫從 g 開始的轉移機率，每個掃描點附固定讀出參數下的標準誤，擬合線畫在點上。縱軸固定 −0.05 到 1.05，結果框及圖例分別在圖外右上和右下。從 e 開始的轉移也參與擬合與 `J/dof`，但不畫在圖上。

每個實驗在自己的 `core.py` 選擇是否使用這個版面。要自訂時，可以用 [`draw_chain_transitions`、`place_chain_result_box` 與 `place_chain_legend`](figures.py) 組圖，也可自行安排各部分的位置。

振幅與長度 Rabi 使用 [`draw_rabi_markers`](figures.py) 以深灰虛線標 π、點線標 π/2，並各畫 ±1 標準誤的陰影帶。橫軸納入掃描範圍外的標線。圖例標出「π」與「π/2」，數值留在結果框。

## T1 寫回

[Readout-chain T1](t1/guide.md) 的寫回候選是 `$qubit.t1`（µs）、`$qubit.ext.thermal_e_population` 與三態結果的 `$qubit.ext.thermal_f_population`（分數）。各候選帶估計值與一個標準誤，說明與 `note` 都是 `{標籤} ({單位}) — {Status}`。熱布居預先勾選。T1 的標準誤不大於 T1 才預先勾選。未收斂時仍提出這些候選。

有裝置快照且已綁定 `$qubit` 時，另提出 T1 樣本紀錄。`t1_us` 是估計值，`t1_err_us` 是標準誤，兩者都以 µs 保存。樣本紀錄的預選狀態跟 T1 相同。

## T1 讀出鏈的圖例與結果框

**規則。** 分析視窗為 12 × 9 in。上排整列畫讀出對相關，右上是結果框，壽命與熱布居以值 ± 一個標準誤顯示，位數沿用[讀出鏈的共用規則](#讀出鏈的共用取數與位數)。圖例緊接結果框下方，依序列 `Measured`、`Model fit`，以及有畫出的 `T1 decay alone` 或 `T1b decay alone`。結果框或圖例會蓋到資料時，才提高 y 軸上緣，直到兩者都和資料留出空隙。單一衰減虛線與 `Model fit` 的最大差不到拉高前 y 軸高度的 1% 時，省略虛線及其圖例。量測圖沒有結果框，圖例放右上。

下排左格從 g 開始，右格從 e 開始。各格畫等待後的布居，g 藍、e 紅、f 綠。點與擬合線同色；為了讓密集取樣時仍看得出線，點、誤差棒與圖例標記的不透明度設為 0.35，擬合線維持不透明。兩格的 y 軸都固定 0.0 到 1.0，超出的部分裁掉；誤差棒跨進範圍時，仍看得到範圍內的一段。某點幾乎沒有起始態的資訊時，估計值可達 10⁸，自動縮放會讓其他點擠成一條線。兩格共用一列布居圖例，放在上排 x 軸標籤與下排之間。三格的擬合線都畫在點和誤差棒上方。不畫從 f 開始的布居，因為這類起點少，估計的散布太大。

**依據。** 使用者 2026-12-12 裁定結果框與圖例的位置和順序，2026-12-17 裁定三格版面與 ± 標準誤，並在看過分析圖後裁定上排避讓、擬合線置頂、省略近重合虛線與共用布居圖例，並裁定調淡下排的點、誤差棒與圖例標記。2026-12-22 裁定下排的縱軸範圍，取代先前依點和線縮放。實作見 [Readout chain T1 core](t1/core.py)。
