**讀者：** operator、lab-author、framework-dev、agent。辨識 two-qubit single-shot GE 的檔案，並查 NaN 代表什麼。

# Two-qubit single-shot GE

新增 tag `two_qubit/singleshot_ge`，`cfg_schema_version` 是 `1.0`。沒有同名的舊格式，不需要轉檔。

變數 `data` 是 complex128，逐發保存原始 IQ，除以積分長度，不扣 offset。檔內的軸依序是 qubit（1、2）、準備態（0=gg、1=ge、2=eg、3=ee，Qubit1 在前）和 shot index。兩顆在同一個準備態、同一個 shot index 的值來自同一發。

NaN 有兩種來源：被 herald 篩掉的 shot，或因為中止而沒有量的準備態。後者整列都是 NaN。檔案不另存篩選遮罩，用 NaN 計算各準備態保留的數目。

這是 Native major 3 的版面。現行寫檔與相容讀取見 [GE 與 RB 的 Native major 4](2026-12-29-pair-calibration-rb-native-v4.md)。
