**讀者：** operator、lab-author、framework-dev。查條件頻譜與 Idle ZZ 的 Native 陣列及舊檔讀取方式。

# 雙 qubit 條件頻譜與 Idle ZZ 的 Native major 4

以下六個入口保留原 Native tag 和 cfg 版號。新 Run 寫 `format="zcu.container"`、`format_version="4.0"`。取數與分析不變。

| Tag | Cfg 版號 | 掃描座標 dataset | `Class counts` 的分類前維度（NumPy 順序） |
| --- | --- | --- | --- |
| `two_qubit/conditional_spectroscopy` | 10.1 | `Probe frequency` | `Prepared Qubit1`、`Prepared Qubit2`、`Probe frequency` |
| `two_qubit/conditional_spectroscopy_flux_dep` | 1.1 | `DC source value`、`Probe frequency` | `DC source value`、`Prepared Qubit1`、`Prepared Qubit2`、`Probe frequency` |
| `two_qubit/conditional_spectroscopy_heralded` | 6.1 | `Probe frequency` | `Probe frequency`、`X mask` |
| `two_qubit/conditional_spectroscopy_flux_dep_heralded` | 1.1 | `DC source value`、`Probe frequency` | `DC source value`、`Probe frequency`、`X mask` |
| `two_qubit/idle_zz` | 9.1 | `Delay` | `Spectator preparation`、`Delay` |
| `two_qubit/idle_zz_flux_dep` | 1.1 | `DC source value`、`Delay` | `DC source value`、`Spectator preparation`、`Delay` |

座標是 float64。`Probe frequency` 在 Result 用 MHz、檔內用 Hz；`Delay` 是實際量化的時間，在 Result 用 µs、檔內用 s。`DC source value` 保持要求的掃描座標，不換算，陣列標記為 `a.u.`，實際單位依保存的 cfg `dc_unit`（A、V 或 native）。掃描前的電源值來自保存的 `device_snapshot`，不是掃描首點。Idle ZZ 的目標 qubit 和 Ramsey detuning 仍取自保存的 cfg；detuning 用 MHz，分析得到的 ζ 與誤差用 kHz。

`Prepared Qubit1`、`Prepared Qubit2` 各依 g、e 排列。`Spectator preparation` 依 I、Xπ，`X mask` 依 II、IX、XI、XX。這些固定索引沒有額外座標 dataset。[存讀與分析的步數檢查](../../zcu_lab/v2/two_qubit/README.md#固定步數的檢查)：`X mask` 長度為 4，準備軸長度各為 2。

`/vars/Class counts` 的單位是 `count`，存 float64 累加計數，不另存比例或平均。普通版的末兩維是 `Class counts.Terminal Qubit1`、`Class counts.Terminal Qubit2`。Heralded 版在其前面多 `Class counts.Herald Qubit1`、`Class counts.Herald Qubit2`。每條分類維度有同名的標籤 dataset，按當次分類順序保存，也各自保存可用的 `.Confusion matrix`。矩陣的列是實際類別，欄是判讀類別。已量測但未出現的類別計數為 0；未量測點保留 NaN。不從分類欄數推斷標籤，不從 cfg 補矩陣。

## 舊檔與 Labber

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。Major 3 使用 `/vars/sums` 的附軸資料與 `/docs/run_values` 的分類清單。若舊檔缺清單，仍須用歷史版本：[普通條件頻譜](2026-12-27-conditional-and-local-z-readout-classes.md)、[Heralded 條件頻譜](2026-12-27-heralded-spectra-rb-readout-classes.md)、[Idle ZZ](2026-12-27-idle-zz-readout-classes.md)。不支援的舊掃描形狀也不新增讀取方式。

Labber 從同一份 Result 匯出原有 `sums` 通道、數字分類軸與原有座標單位。不輸出分類標籤或讀錯機率表。要做分類條件分析，使用 Native Run。
