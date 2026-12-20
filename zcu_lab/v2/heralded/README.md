**讀者：** lab-author、agent。選擇保留多類 herald 計數的實驗，查對分析入口和 Native tag。

# Heralded 實驗家族

只想篩選單一初態時，用普通實驗的 herald reset。此時 herald 分類只用來篩選，不保存成結果。兩種 `keep` 的格式和 Mux 條件見 [Program 的 Herald resets](../../../lib/zcu_tools/program/v2/modules/README.md#herald-resets)，操作見 [Two-qubit guide](../two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)。要分析多個初態時，在 New Tab 選 **heralded**。各入口直接取得 herald 與終端分類，不在 reset 階段丟掉其他初態。Native 保存每個已量座標的 81 格聯合計數：兩次讀出各有兩個 qubit，每個位置各分 g、e、Other。不保存逐 shot IQ。Herald Other 留在資料中，不進主估計；終端 Other 與缺類的處理查各 guide。

| Registry key／guide | 分析入口 |
| --- | --- |
| [`heralded/rb`](rb/guide.md) | 四類同類回返，共用每臂衰減；guide 說明自由偏移與固定偏移的估計。 |
| [`heralded/conditional_phase`](conditional_phase/guide.md) | 對齊各類的 spectator 與 X/Y 符號，再估斜率差與 π 交點。 |
| [`heralded/conditional_spectroscopy`](conditional_spectroscopy/guide.md) | 依實測 herald 分開畫條件頻譜。 |
| [`heralded/cz_amplitude`](cz_amplitude/guide.md) | 比較四類同類回返，用 gg 擬合首週 gain。 |
| [`heralded/cz_optimize`](cz_optimize/guide.md) | 在固定 depth、interleaved arm 與 seeds 下，比較候選的等權回返分數。[提案初選](cz_optimize/gui.py)只預選嚴格勝過起點的候選。 |
| [`heralded/chevron`](chevron/guide.md) | 以 ee herald、終端 gg 作 duration fit，其餘類別供對照。 |
| [`heralded/local_z`](local_z/guide.md) | 按 herald 調整 X/Y 符號，分 spectator 狀態估斜率。 |
| [`heralded/idle_zz`](idle_zz/guide.md) | 對齊 herald 後的 spectator 準備和 target 對比，估兩個有號頻率的差。 |

用相同合成終端計數對照普通與 heralded 分析，只能核對計算，不能證明實機採集或準備等效。例如 Chevron 的普通入口以 reset gg 篩選，heralded 入口取 ee 目標；這項對照在兩邊都看終端 gg。

## 開新 tab 與載入搬移前的結果

GUI New Tab 與 MCP `open_tab` 用 registry key，不用檔內的 Native tag。下表列搬移前的 tag 與應開啟的入口；前者不是仍註冊的別名。

| 開啟的 registry key | Native tag |
| --- | --- |
| `heralded/rb` | `two_qubit/rb_heralded` |
| `heralded/conditional_phase` | `two_qubit/conditional_phase_heralded` |
| `heralded/conditional_spectroscopy` | `two_qubit/conditional_spectroscopy_heralded` |

用新入口的 **Load** 讀取檔案。舊結果相容但 cfg 不相容時，資料仍可讀取，需要原 cfg 的 Analyze 則須用寫檔版本。詳見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。`heralded/cz_optimize` 另用 [`heralded/cz_optimize/fourier-v2`](cz_optimize/_result.py) tag；舊節點結果格式不相容，請用原寫檔版本。

要從 MCP 執行 recipe，查 [`heralded_rb`](../../recipes/two-qubit-guide.md#heralded_rb) 或 [`heralded_conditional_phase`](../../recipes/two-qubit-guide.md#heralded_conditional_phase) 的輸入與報告。Recipe 報告與實驗的主估計不一定列相同的分類欄位。

## 共用規則在哪裡

普通 `two_qubit` 和 `heralded` 不互相 import。各實驗保有 cfg、Result、取數政策、Analyze、圖與 Form。需要共用的計數或擬合工具時，進 `zcu_lab.v2.support`，不要跨家族借完整的分析或表單：

- [分類校準與計數](../support/paired_counts.py)處理 paired 分類，不讀 alias。兩顆 qubit 的 3×3 矩陣由 `qubit_confusions` 取得；修正後的比例用 `joint_populations`，四種 X mask 合併用 `heralded_populations`，誤差用同名的 covariance 函式。擬合單一終端結果的標準誤用 `outcome_fit_errors`。[Heralded projection](../support/heralded_projection.py)依 target、spectator 分類對齊投影，不代替實驗選要擬合的類別。
- RB 的編排從[序列](../support/paired_rb_sequence.py)和[排程](../support/paired_rb_scheduling.py)查起；[paired RB analysis](../support/paired_rb_analysis.py) 宣告 Notebook 也可 import 的 `RBOptions` 與 `RBEstimate`。
- [相位迴歸工具](../../../lib/zcu_tools/analysis/fitting/README.md#phase-regressions)提供斜率單位與週期代表值。[Duration fit](../support/rabi_duration.py) 與 [CZ return](../support/cz_return.py) 分別擬合 duration 與首週回返，不決定實驗的目標分類。
- [Measure support 的 Mux 綁定](../support/measure/README.md#mux-綁定驗證)驗固定表單 capture 和兩個位置。Readout 初值、是否要求 `$coupler` 及 gate 接線由各 leaf `form.py` 選擇，不共用整張 Form 工廠。改固定支援模組前查[重啟與重載邊界](../measure-authoring.md#實驗重載)。

何時另開 heralded 實驗、何時只用遮罩，見 [ADR-0093〈保留獨立 heralded 實驗的條件〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)。Core 與 Measure 接線依 [ADR-0072〈實驗計算與 GUI 接線〉](../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線) 分工。
