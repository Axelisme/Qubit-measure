**讀者：** operator、agent。從已校準的雙線 CZ 出發優化脈衝，再用獨立 seeds 驗收。

# CZ 優化

每發先執行可選的 Reset，每個隨機 Clifford 後播放一個 CZ，最後執行 recovery 和終端 mux 讀出。所有評估使用同一組 seeds。分數是各 seed 的終端 P(g,g) 等權平均，不是閘保真度。

## Run 前

1. 核對[位置與完整 mux](../guide.md#bind-qubit-positions-and-readout-tones)，為兩個位置選已校準的 Xπ/2、Xπ 和 circle classifier。各 X pulse 與同位置 CZ pulse 要用同一 generator。若用 mux herald，核對[讀出與保留條件](../guide.md#herald-reset-and-dedicated-heralded-entries)。
2. **Gate** 引用 `$coupler.module.cz`。缺 slot 或任一 local Z correction 為 null 時，表單顯示 Invalid。要暫換起點，先對 Gate 按 **Convert to inline**。兩線需用相同形狀和時長的 `cosine`、`gauss`、`drag`、`const`、`arb` 或 `flat_top`。Run 比較兩線在各自 generator 上的編譯總長，包含編譯器加在末尾的零振幅段。兩線的帶號 gain 和 phase 可以不同。
3. **Interleaved Clifford depth** 選在已量的 IRB 衰減中段。**Clifford sequence seeds** 填 3–5 個不同整數。**Optimizer random seed** 控制候選，不改 Clifford 序列。
4. **Avoid frequencies (MHz)** 可填絕對實驗室頻率，例如量到但不想驅動的躍遷。留空時頻譜不畫頻帶。這個欄位不加入最優化目標。

評估 0 直接播放原 pulse 並套用原 local Z。原 `arb` 不對稱時也照原樣播放。若原 pulse 是 FAST-DRAG 資產，在 **FAST-DRAG start weights** 填入生成該資產的 `c1`、`c2`、`c3` 及有號 β（ns）。CMA 直接用這四個值建立起點，不從資產樣本擬合。留空時，`cosine` 起點只用 `c1`，β 為零；其他波形先把 I 投影到三個諧波，再選使 Q 殘差最小的 β。

設 `T` 為兩線共用的編譯總長。I 是前三個 `1 − cos(2πnt/T)` 項的加權和，Q 為 `(β/2π)·dI/dt`。兩端 I 的值與斜率為零，Q 的值為零，Q 的斜率不受限。CMA 固定起點絕對值最大的 I 權重及其符號，只搜尋另外兩個權重相對於它的比例。這樣不重複搜尋整體振幅。每次 Run 合計兩個比例、β、場倍率 `g` 和兩個 local Z，共六個搜尋座標。

| 欄位 | 控制的物理量 |
| --- | --- |
| Initial I harmonic ratio spread | 兩個自由 I 權重相對於固定權重絕對值的初始標準差。 |
| Initial FAST-DRAG β spread | β 的初始標準差，單位 ns，預設 10 ns。β 可正可負。 |
| Minimum / Maximum field multiplier g；Initial gain spread | `g` 是兩線共用場倍率。範圍須包含 1，spread 用 ln g。兩線的 raw gain 在起點換算一次。FAST-DRAG 和 cosine 用原包絡峰，其他波形用投影包絡峰；之後只乘 `g`。任一線的最大 raw gain 超出 ±1 時，Run 在取數前報錯。 |
| Initial local Z spread | 每個 CZ 後套用的兩個 virtual Z 角，單位 deg。 |

非零候選的 I、Q 共同除以複數包絡峰，保持兩者比例。全零候選記零分，不取數，也不參與勝選。初始 I 包絡全零時，Run 在取數前報錯。候選時長固定在起點總長。每個候選都用單一完整的記憶體 arb 包絡，尾端補零到 16 samples 的倍數。記憶體用量約等於整段樣本數。若超過容量，QICK 在上傳時報錯。

總評估數為 `1 + Optimizer generations × Candidates per generation`。每個實測候選以相同的 seed 數與 Reps 取數。每個 seed 以保留 shots 為分母，包含 other。某個 seed 沒有保留 shots 時，Run 報出該 seed。Stop 時，未完成候選已保留的 shots 仍存入結果，但不算該候選的目標值。

## 比較圖與重載

- **Fit** 標出最高的完整實測評估。右欄顯示該次評估的 P(g,g)、retained-shot SEM 與具名物理參數。圖上的誤差棒是同一種 SEM，不是 seeds 間散布。評估 0 勝出時，參數列的是 CMA 初始均值，不是原 pulse 的設定。
- **Envelopes** 疊畫評估 0 的顯示包絡、CMA 初始均值和最佳 CMA 候選。時間用 µs，幅度用 Qubit1 的 DDS gain 等效尺度，包含原 `flat_top` ramp 與平台的相對幅度。
- **Spectrum** 用複數 I/Q 比較評估 0 和最佳評估。0 MHz 是 CZ 載波，各曲線以自己的載波分量為 0 dB。避免頻率換算成相對載波偏移後以 ±0.5 MHz 帶標出。

**Save All** 用 Native tag `two_qubit/cz_optimize/fourier-v2` 保存分類計數、起點包絡、複數峰及具名參數。三個 I 權重 `i_coeff_1` 至 `i_coeff_3` 都保存，重畫不需要知道哪一項固定。β 用秒、角度用 rad。起點時長在 `/docs/run_values` 的 `duration` 欄，單位也是秒。Labber 只匯出具名參數和峰值。

**Load** 不讀舊節點版結果，會指出需要 `fourier-v2`。舊檔請用原寫檔版本開啟。新版檔案缺少起點時長時也會拒讀。若只有 cfg 無法還原，仍可看圖，但沒有避免頻率帶，也不能寫回。

起點引用 `arb` 資產時，Native 檔也保存資產路徑和 SHA-256，包括 `flat_top` 的資產 ramp。若資產缺檔或內容已變更，Analyze 摘要會指出路徑和原因。分析用已保存的時長和樣本，不用目前資產重建起點。

## 審閱寫回並驗收

CMA 候選勝出時，提案包含一筆兩線共用的 arb 資產與兩行校準：整個 gate 寫到 `$coupler.gates.cz`，`$coupler.module.cz` 指向它。Gate 內兩支 inline pulse 共用新資產，gain 按最佳 `g` 和新舊包絡的輸出換算，兩個 local Z correction 也隨 gate 更新。載波、phase 和延遲取自該次 Run，不從目前表單或 Library 重讀。

評估 0 勝出時不新增資產，兩行提案保留該次 Run 的原 gate 設定。若原 gate 引用的資產缺檔或內容已變更，Analyze 摘要指出路徑和原因，不提案原樣寫回。只有最佳分數高於評估 0 才預選提案。審閱後一起套用相依項目，再核對收據。

用[普通 paired RB／IRB](../rb/guide.md)驗收。核對新 gate 的 pulse 和 correction，確認 slot 指向它。換一組未參與搜尋的 seeds，再比較 gate error 與 CI。不要用搜尋期間最高的 P(g,g) 當作改善證據。

共用操作見[量測流程](../../operator-workflow.md)。
