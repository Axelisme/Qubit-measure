**讀者：** operator、lab-author、framework-dev、agent。辨認 One-tone 窄掃的新舊 Native，選擇分析入口。

# One-tone 窄掃改存逐點 IQ 總和

2026-12-27，`9399f657a`。實驗 tag 仍是 `onetone/freq`，cfg 仍是 3.0。本表說明 Native major 3 的變數。新寫檔見 [One-tone 與 Lookback 的 Native major 4](2026-12-29-onetone-lookback-native.md)。

| Native 變數 | 內容 | 怎麼分析 |
| --- | --- | --- |
| `/vars/sums` | float64，NumPy 維序是 Frequency（Hz）、Moment（無單位）。Moment 座標 0 到 5 依序代表 N、ΣI、ΣQ、ΣI²、ΣIQ、ΣQ²。 | [一般 Load](../../zcu_lab/v2/onetone/README.md#freq-的統計與保存) 可還原平均與逐點協方差。 |
| `/vars/data` | 一維複數平均，Frequency（Hz）。 | 用 [MEAN_SPEC 離線讀取與重分析](../../migrations/README.md#reanalyze-mean-spectra-offline)。缺少可用 cfg 仍可分析，不提供寫回。 |

兩種格式不互轉。舊檔沒有實收發數或二階矩，無法從平均推回 shot SEM。舊 Labber 匯入列 pending。新 Labber 只匯出平均曲線。這次變更不涵蓋 `signal`、`OneTone/single` 或廣掃。

同日，`819b05406`。窄掃的分析 JSON 在 `summary` 增加 `j_per_dof`，記錄[總擬合的殘差診斷](../../zcu_lab/v2/onetone/README.md#freq-的分析與寫回)。無法估計時寫 `null`。舊 JSON 沒有這個欄位，不補值。

[回到歷程](INDEX.md)
