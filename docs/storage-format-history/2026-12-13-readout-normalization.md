**讀者：** operator、lab-author、framework-dev、agent。辨識讀出鏈檔案中 `sums` 的讀值單位。

# 讀出鏈的總和改用正規化後的 IQ

`readout_chain_t1`、`readout_tune_freq`、`readout_tune_power`、`readout_tune_length` 先正規化每發 IQ，再累加到 `sums`。T1 用第一輪第一個等待點的第一個 cycle（16 發）；調校用第一輪第一格的前四個五發區塊，不足四個就用該格全部區塊。所有掃描點和輪都減去同一個 IQ 平均，再除以同一個 RMS 距離。不存這兩個參考值，無法由新檔換回原始 IQ 單位。

欄名、順序、dtype、軸與 cfg schema 版本不變。T1 仍是 4.0，保存 49 個和及 `block_counts`、`pair_counts`；三個調校實驗仍是 3.0，每格保存 56 個值，首項是區塊數。`sums` 所用的統計量定義不變。

同版舊檔的和使用原始的擷取單位。檔頭和欄位無法區分這兩種意義；現行讀取不辨識、不換算舊檔，也不提供舊檔相容處理。不要把不同次量測的和或相對的 IQ 擬合值當成同一套單位比較。
