**讀者：** lab-author、operator。核對 Mux Rabi、coherence 和 GE 的 Native 讀回及 Labber 匯出。

# Mux 時域與 GE 的 Native major 4

六個入口用 `RunSpec` 寫 `format="zcu.container"`、`format_version="4.0"`。持久 tag 與 cfg 版本不變。所有 Result 的 `Tone` 是 int64 一維陣列，按當次 participants 的順序記原始零基 tone 索引。讀回不按 ADC、頻率或目前表單重排。

| tag | cfg 版本 | Native 座標（磁碟單位） | IQ 的維度，不含矩欄 |
| --- | --- | --- | --- |
| `mux/rabi/amp` | 5.0 | `Pulse gain`，`(Tone, Point)`，無單位的滿刻度比例 | `(Tone, Point)` |
| `mux/rabi/len` | 5.0 | `Pulse length`，`(Tone, Point)`，s | `(Tone, Point)` |
| `mux/t1` | 5.0 | `Delay`，`(Delay,)`，s | `(Tone, Delay)` |
| `mux/time_domain/t2echo`、`mux/time_domain/t2ramsey` | 4.0 | `Requested delay`，`(Requested delay,)`，s；`Actual detune`，`(Tone,)`，Hz | `(Tone, Requested delay)` |
| `mux/singleshot/ge` | 4.0 | 只有共用的 `Tone`。`Probe On` 以標籤 Off、On 保存順序，`Shot Index` 是零基索引，兩者[不另存座標](2026-12-30-native-fixed-dimensions.md#固定座標不再另存) | `(Tone, Probe On, Shot Index)` |

Rabi 掃描各 tone 的配對點，不展開為 Cartesian product。Gain 保存編譯後的量化值；Length 保存量化的要求總長度，不是波形實測時長。Len Rabi 的硬體 table 與 host 掃描都沿用這個座標契約。T1 線性採樣保存要求時間；非等距 decay 採樣保存量化 table。Echo、Ramsey 的延遲保持要求值，實際 detune 另存一次，不沿延遲展開。未知 detune 留 NaN，已知零留 0；carrier 仍在當次 cfg。記憶體中時間用 µs，detune 用 MHz。

## 逐 tone 統計與 GE 原始資料

Rabi、T1、Echo、Ramsey 保存 float64 `IQ sums`。最後一維 `IQ sums.Moment` 列 `1, I, Q, I², IQ, Q²`，第一欄總和是該點實收發數。每個 tone 各自用校正後的同一發 I、Q 算特徵，不做跨 tone 外積。用 `result.stats.iq` 讀具名統計。Run 和 Load 的 `result.signals` 都從同一份總和計算，Labber 也讀這個平均。Result 和 Native 都不保留第二份平均。零發的 count 是 0，缺測點的 count 是 NaN，兩者的平均都是 NaN。已有的平均來源只存 complex128 `Signal`，單位 a.u.，不從平均補出發數或矩。

GE 的 complex128 `Signal` 保留 ADC 積分長度正規化後的 raw IQ。兩個 probe 準備陣列各自取數；同一準備態的同一 shot 索引仍跨 tone 對齊。Probe off/on 不保證純 g/e，也不是聯合 assignment calibration。缺少的準備資料留 NaN。Load 後用原始資料做 GE fit 和逐 tone 的 3×3 g/e/other 診斷，不把模型輸出寫回原始 IQ。

## 歷史 Load

[一般 Load 只接受 major 4](2026-12-29-native-named-arrays.md#一般讀取只接受-major-4)。以下是 major 3 的離線判讀規則。舊 Rabi 以 `coordinates`、`signals` 保存量測格點和平均；舊 T1 與 GE 的變數為 `data`，舊 Echo/Ramsey 為 `signals`。Echo/Ramsey 的已存 detune 由 `/docs/run_values` 還原。若舊檔有合法 `iq_moments`，各點依實收發數還原平均與 SEM。發數缺測但已有平均的點保留原值，重存時只把這些點的平均寫進 `Signal`，其餘位置填 NaN。發數為零的點不以舊平均替代。cfg 不相容按共用 Load 規則處置，不讀目前表單補值。原檔不改寫；[舊 Labber 離線匯入](../../migrations/README.md#legacy-resultdatabase--native-storage)仍用歷史 mapping。

## Labber 與 overnight mux

Rabi 依序匯出 `coordinates`、`signals`，使用共用索引格 `(Tone, Point)`；Length 的座標值用 s。T1 只匯出 `data`，軸為 `(Tone, Delay)`。Echo/Ramsey 只匯出 `signals`，軸為 `(Tone, Requested delay)`。以上三種延遲以 s 表示，匯出的訊號是平均 IQ。GE 只匯出 raw IQ 的 `data`，軸為 `(Tone, Probe On, Shot Index)`。所有 IQ logs 單位為 a.u.。Labber 不匯出矩或實際 detune。

[Overnight mux](../../zcu_lab/workflows/definitions.md#mist-與-overnight) 繼續用自己的平均 IQ 取數，兩種 T1 採樣都不新增逐發讀取。每輪的 `t1.h5`、`t2echo.h5` 用相應入口的 Native 宣告保存 `Signal`，不是 `IQ sums`。零 detune Echo 保存真實零值。離線 sample 匯出仍讀提交紀錄和已存檔案的裝置快照，不重取數或重擬合。

[回到歷程](INDEX.md)
