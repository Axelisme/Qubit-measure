**讀者：** framework-dev、lab-author。設定能譜搜尋，判讀計分、微調與倍數解。

# 頻譜搜尋

躍遷定義和能量單位見[模型輸入](README.md#transition-and-model-inputs)。用腳本串接採點與搜尋時，見 [J4](guide.md#j4-search-the-database)。

## Database search

[`search_database`](search.py) 先為每筆可行的資料庫參數掃共同尺度，再用全部的點重算領先候選。粗搜已用全部的點時不重算。用 [Cauchy 微調](#refine-a-starting-estimate) 更新分數最高的三組相異候選。分數是模型解釋的 flux 長度扣掉碰巧量後的總和；沒解釋的點不倒扣。所有填入的躍遷用相同規則。

回傳微調後的參數、分數、解釋的點數和每條躍遷的點數。第二名至少有一個參數與第一名相差 5%；沒有就回傳 `None`。`entry_params` 與 `entry_scores` 保留每筆粗搜的最佳尺度參數與分數。不可行的資料庫列是 NaN。

沒有點、bounds 內沒有候選、或沒有模型能解釋資料時，搜尋報錯，不回傳 fit。可傳 `SearchExecution(cancel_requested=...)`，在掃描批次之間及微調重算能譜前檢查。取消拋 `SearchCancelled`；`KeyboardInterrupt` 直接傳出。兩者都不回傳部分結果。

[資料庫 metadata](../../gui/app/fluxdep/database.py) 不需讀能量陣列。數值搜尋直接使用 HDF5 的既有邊界債務見 [ADR-0080〈獨立性〉](../../../../docs/adr/0080-datafile-generic-container.md#獨立性)。

## Refine a starting estimate

[`spectrum_points`](search.py) 把各張譜的選點分開保留。傳入 `SpectrumResult` mapping 和串接後的選點遮罩，或省略遮罩以使用全部拾點。頻率窗取自原始掃描，點權重用相鄰 trace 的絕對 flux 間距中位數。這樣，同樣長度的曲線不會只因掃得密就多得分。

[`refine_params`](search.py) 從指定的 `(EJ, EC, EL)` 出發，在 bounds 內微調。每個點歸給 50 MHz 內最近、走向相容的線。每條線的加權得分先扣掉在掃描頻率窗內碰巧命中的基準和不確定度。只有淨分大於零的線算解釋了點，沒有歸屬的點不倒扣。

每輪以 Cauchy loss 微調前重新歸點，只用被解釋的點。若該輪用完 least squares 評估次數，沿用當時的參數繼續。少於 10 點時停止微調。回傳最後的參數和重新計算的淨分總和（Φ/Φ0）。取消或 `KeyboardInterrupt` 不回傳部分結果。[Notebook 微調入口](../../notebook/analysis/fluxdep/README.md#能譜搜尋與微調)只取參數。

## 搜尋裁定

### 搜尋不假設譜裡有哪些躍遷

**規則。** [`search_database`](search.py) 只是頻譜搜尋。使用者填的每條線從粗搜到微調都用相同規則。不先用固定幾條線找候選，也不要求使用者把線分成「確定有」和「可能有」，因為兩種做法都要先知道譜的內容。GUI 與 Notebook 共用這項規則。

**依據。** 使用者 2026-12-17 裁定。

### 搜尋按解釋的 flux 長度計分，扣掉碰巧量

**規則。** 離線 50 MHz 內且走向相容的點才得分，越近越高，每個點只歸給一條線。得分乘上所屬譜的 trace 間距；按點數計分會讓掃得密的窄譜壓過寬譜。每條線先扣掉碰巧會蓋到的量與波動，不到零就當作沒填。不另設每條線的最低點數，以免丟掉點少但正確的線。粗搜用總點數的 12.5%，至少 1000 點。計分步驟見 [Refine a starting estimate](#refine-a-starting-estimate)。

**邊界。** 以下數值由實驗選定，不是使用者裁定：判定局部走向用的前後 4 條 trace 與 4 MHz、走向容許差 2 GHz/Φ₀ 加觀測斜率的 15%、尺度格距 0.4%。改動它們時，用已有可信 fit 的真實譜重新驗收，比較 EJ、EC、EL 是否都在該 fit 的 5% 內。

**依據。** 使用者 2026-12-17 裁定。

### 搜尋不分辨 two-photon 的倍數解

**規則。** 填了 two-photon 躍遷時，EJ、EC、EL 同乘兩倍可以畫出相同的線，分數分不開。這是已知限制，搜尋不處理。Search 頁預設不填 two-photon 躍遷。

**依據。** 使用者 2026-12-17 裁定。
