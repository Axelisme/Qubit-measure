# Gain Amp Rabi 改存 IQ 總和

**讀者：** operator、lab-author、agent。辨識 TwoTone Gain Amp Rabi 與其校準 workflow 的 Native 檔案，並選舊檔處理方式。

## 新格式

[TwoTone Gain Amp Rabi](../../zcu_lab/v2/twotone/rabi/amp_rabi/core.py) 與 [Coherence／MIST 的增益校準](../../zcu_lab/workflows/common/amp_calibration.py) 都寫 Native major 4。Tag 仍是 `twotone/ge/rabi_gain`，`cfg_schema_version` 仍是 `3.0`。校準在 `amp-rabi.h5` 使用同一份保存宣告，但由 workflow 自己取數。

| Dataset | 維度 | 單位與內容 |
| --- | --- | --- |
| `/vars/Gain` | `Gain` | `unit=""`，DAC 全刻度的比例 |
| `/vars/IQ sums` | `Gain`、`IQ sums.Moment` | `unit=""`，每個 gain 的逐發特徵總和，以扣除 IQ offset 後的資料計算 |
| `/vars/IQ sums.Moment` | `IQ sums.Moment` | `unit=""`，依序為 `1`、`I`、`Q`、`I²`、`IQ`、`Q²` |

未量測的 gain 保留原座標，總和為 NaN；零發以計數 0 表示。分析的 skip 只影響擬合，不裁切存檔。Native 不再寫平均 IQ；Labber 仍匯出一條從總和推導的複數 `data` 曲線，橫軸是 `Gain`。

## 舊檔怎麼讀

現行一般 Load 不接受本實驗的 major 3，包括舊校準檔。[major 4 轉檔工具](../../migrations/README.md#convert-native-major-3-to-major-4)也拒絕這些檔，原檔保持不變。

- 舊檔只有 `data` 時，用 [Amp Rabi CSV 匯出](../../migrations/README.md#amp-rabi-mean-only-csv-export)另存 gain、平均 I、平均 Q。不能用平均還原發數、二階總和或 shot SEM。Tag 為 `TimeDomain/amp_rabi` 的檔案不在此匯出範圍。
- 舊檔也有 `iq_moments` 時，保留原檔。若要另存新格式，先核對 gain 座標、原欄序、IQ 校正和兩份平均的一致性，再明定浮點容差並驗證新 Load。證據不足不轉換。
- [原版面對照](../../migrations/amp_rabi_native.py)只讀出平均和選填的六矩，不依現行 Result 猜欄位。
