**讀者：** operator、lab-author、framework-dev、agent。辨識掃 coupler bias 的 Idle ZZ 檔案，並和舊的 Idle ZZ 掃描檔分開。

# Idle ZZ vs. coupler bias

新增 tag `two_qubit/idle_zz_flux_dep`，`cfg_schema_version` 是 `1.0`。沒有同名的舊格式，不需要轉檔。

變數 `sums` 是 float64 計數，各輪直接相加，不除以 shots。檔內的軸依序是 `DC source value`、spectator state（0=I、1=Xπ）、Delay、Qubit1 終端分類和 Qubit2 終端分類。DC 值用電源自己的單位，單位記在 cfg 的 `dc_unit`。中止時沒有量完第一輪的 bias 是 NaN。

`two_qubit/idle_zz` 的 [8.0 檔](2026-12-20-idle-zz.md)也可能有 DC 掃描軸，但 tag 不同，兩個實驗都不讀對方的檔案。

這裡記錄附軸的 Native major 3。現行寫法見[條件頻譜與 Idle ZZ 的 Native major 4](2026-12-29-pair-spectra-native-v4.md)。
