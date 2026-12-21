**讀者：** operator、lab-author、framework-dev、agent。辨識掃 coupler bias 的條件頻譜檔案，並和固定 bias 的檔案分開。

# Conditional spectroscopy vs. coupler bias

新增兩個 tag，`cfg_schema_version` 都是 `1.0`。沒有同名的舊格式，不需要轉檔。變數 `sums` 是 float64 計數，各輪直接相加，不除以 shots。DC 值用電源自己的單位，單位記在 cfg 的 `dc_unit`。中止時沒有量完第一輪的 bias 是 NaN。

| Tag | `sums` 的軸，由外到內 |
| --- | --- |
| `two_qubit/conditional_spectroscopy_flux_dep` | `DC source value`、準備的 Qubit1 態、準備的 Qubit2 態、Probe frequency、Qubit1 終端分類、Qubit2 終端分類 |
| `two_qubit/conditional_spectroscopy_flux_dep_heralded` | `DC source value`、Probe frequency、X mask（0=II、1=IX、2=XI、3=XX）、Qubit1 herald 分類、Qubit2 herald 分類、Qubit1 終端分類、Qubit2 終端分類 |

固定 bias 的 `two_qubit/conditional_spectroscopy` 在 [10.0 之前](2026-12-21-conditional-spectroscopy.md)也可能有 DC 掃描軸，但 tag 不同，新舊實驗都不讀對方的檔案。

新版定義見一般版的 [`SpectroscopyFluxDepExp.AXES_SPEC`](../../zcu_lab/v2/two_qubit/conditional_spectroscopy_flux_dep/core.py) 和 Heralded 版的 [`HeraldedSpectroscopyFluxDepExp.AXES_SPEC`](../../zcu_lab/v2/two_qubit/conditional_spectroscopy_flux_dep_heralded/core.py)。
