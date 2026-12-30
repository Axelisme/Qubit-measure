**讀者：** lab-author。選擇普通版或 Heralded 版，查校準來源、計數和寫回條件。

# Two-qubit 實驗

## Two-qubit 實驗清單

`qubit1`、`qubit2` 是位置，不是元件名。[Mux 綁定驗證](../support/measure/README.md#mux-綁定驗證)說明完整 group 如何驗證、如何在 ref／inline lowering 後核對 tone 數。操作員仍須按 [Two-qubit guide](guide.md#bind-qubit-positions-and-readout-tones) 核對接線及 tone 順序。FTF 控制鏈能執行不表示實機校準或 fidelity 已驗收。

下表是普通入口。除了 Two-qubit single-shot GE 保存逐 shot IQ，其餘保存兩個位置的終端聯合計數。兩顆分類器各自決定欄數。兩顆都是 linear 時有 4 格，一顆兩類、一顆三類時有 6 格，兩顆都是三類時有 9 格。要篩單一初態，或保存多類 herald 計數，先看[保留多類 herald 的實驗](#保留多類-herald-的實驗)選對入口。

| 實驗 | Registry key／guide |
| --- | --- |
| Two-qubit single-shot GE | [`two_qubit/singleshot_ge`](singleshot_ge/guide.md) |
| Conditional phase | [`two_qubit/conditional_phase`](conditional_phase/guide.md) |
| Chevron | [`two_qubit/chevron`](chevron/guide.md) |
| Conditional spectroscopy | [`two_qubit/conditional_spectroscopy`](conditional_spectroscopy/guide.md) |
| Conditional spectroscopy vs. coupler bias | [`two_qubit/conditional_spectroscopy_flux_dep`](conditional_spectroscopy_flux_dep/guide.md) |
| Constructive phase | [`two_qubit/constructive_phase`](constructive_phase/guide.md) |
| CZ amplitude | [`two_qubit/cz_amplitude`](cz_amplitude/guide.md) |
| Idle ZZ | [`two_qubit/idle_zz`](idle_zz/guide.md) |
| Idle ZZ vs. coupler bias | [`two_qubit/idle_zz_flux_dep`](idle_zz_flux_dep/guide.md) |
| Local Z | [`two_qubit/local_z`](local_z/guide.md) |
| Paired RB／IRB | [`two_qubit/rb`](rb/guide.md) |

### 保留多類 herald 的實驗

只想篩選單一初態時，用普通實驗的 herald reset。此時 herald 分類只用來篩選，不保存成結果。兩種 `keep` 的格式和 Mux 條件見 [Program 的 Herald resets](../../../lib/zcu_tools/program/v2/modules/README.md#herald-resets)，操作見 [Two-qubit guide](guide.md#herald-reset-and-dedicated-heralded-entries)。

要分析多個初態時，選名稱帶 `_heralded` 的入口。它們直接取得 herald 與終端分類，不在 reset 階段丟掉其他初態。Native 保存每個已量座標的聯合計數，不保存逐 shot IQ。每個 X mask 依兩顆的類別數保存 16、36 或 81 格。Herald 只有 g、e 參與分組，終端的 Other 和 f 只計入分母。

| Registry key／guide | 分析入口 |
| --- | --- |
| [`two_qubit/conditional_spectroscopy_heralded`](conditional_spectroscopy_heralded/guide.md) | Herald 後輪替四種 X mask，按 herald ⊕ mask 分四組，各擬合一個谷。 |
| [`two_qubit/conditional_spectroscopy_flux_dep_heralded`](conditional_spectroscopy_flux_dep_heralded/guide.md) | 同樣分四組，掃 coupler bias，四張熱圖共同找 integer 與 half flux。 |
| [`two_qubit/conditional_phase_heralded`](conditional_phase_heralded/guide.md) | 同樣分四組，target 從 e 開始的組把 X/Y 反號後合併，找每個 CZ 條件相位 180° 的頻率。 |
| [`two_qubit/local_z_heralded`](local_z_heralded/guide.md) | 同樣分四組，target 從 e 開始的組把 X/Y 反號，另一顆在 e 的組每個 CZ 扣 180°，共用斜率算出兩顆的 local Z 修正。 |
| [`two_qubit/rb_heralded`](rb_heralded/guide.md) | 同樣分四組，各看是否回到自己的起點，每條曲線共用衰減速率，算出 CZ fidelity。 |

用相同合成終端計數對照普通與 heralded 分析，只能核對計算，不能證明實機採集或準備等效。

要從 MCP 執行 recipe，查 [Two-qubit recipes](../../recipes/two-qubit-guide.md) 裡同名段落的輸入與報告。Recipe 報告與實驗的主估計不一定列相同的分類欄位。

何時另開 heralded 實驗、何時只用遮罩，見 [ADR-0093〈保留獨立 heralded 實驗的條件〉](../../../docs/adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)。

### Two-qubit 共用規則

各實驗保有 cfg、Result、取數政策、Analyze、圖與 Form，普通版和 heralded 版也不互相 import。Core 與 Measure 接線依 [ADR-0072〈實驗計算與 GUI 接線〉](../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線) 分工。只有 two-qubit 實驗用的工具放在家族的私有模組，例如[Conditional phase](_conditional_phase.py) 與 [Local Z](_local_z.py) 兩版共用的分析、[RB](_rb.py) 兩版共用的序列平均、[目標態與沒被驅動時的終端結果](_target_state.py)、[四張熱圖共同對齊 coupler flux](_coupler_alignment.py)、[掃 bias 的圖用的單位與掃描前的值](_coupler_bias.py)和[標題的值與誤差取相同小數位](_value_text.py)。其他共用工具在 `zcu_lab.v2.support`：

- 十個保存終端計數的普通入口用 `PairStats` 保存終端計數、類別名稱與讀錯機率表，用[分類比例與共變異數](../../../lib/zcu_tools/experiment/v2/README.md#v2-工具與實驗輔助)計算比例、對比和誤差。
- 五個 Heralded 入口用 [`HeraldedPairStats`](_readout.py) 保存四個讀出，以 `start` 配對各自的 herald 和終端讀出。RB、Conditional phase 與 Local Z 按各組發數加權合併，誤差計入跨組共變異數。
- [分類校準檢查](../support/paired_counts.py)驗證兩顆 qubit 的 tone 位置與分類器，不讀 alias。表單在 Run 前拒絕不可反解的矩陣。Chevron、Constructive phase 和 CZ amplitude 用 [`return_fit_errors`](_target_state.py) 計算單一終端結果的擬合誤差。
- [Ramsey 相位](../support/paired_ramsey.py)由 X、Y 投影算相位的變異。哪些組要反號由各實驗決定。
- RB 的編排從[序列](../support/paired_rb_sequence.py)和[排程](../support/paired_rb_scheduling.py)查起；[paired RB analysis](../support/paired_rb_analysis.py) 宣告 Notebook 也可 import 的 `RBOptions` 與 `RBEstimate`。
- [相位迴歸工具](../../../lib/zcu_tools/analysis/fitting/README.md#phase-regressions)提供斜率單位與週期代表值。
- [Measure support 的 Mux 綁定](../support/measure/README.md#mux-綁定驗證)驗固定表單 capture 和兩個位置。Readout 初值、是否要求 `$coupler` 及 gate 接線由各 leaf `form.py` 選擇，不共用整張 Form 工廠。改固定支援模組前查[重啟與重載邊界](../measure-authoring.md#實驗重載)。

### Two-qubit 持久名稱

- **校準來源。** `aliases.yaml` 把 point 的位置綁到實際元件。CZ gate 的 library key 與 slot 由 [Measure 支援的 CZ gate](../support/measure/cz-gate.md#寫回提案)產生。手動保存與重測 Local Z 見 [Two-qubit guide](guide.md#save-the-coupler-gate-and-remeasure-local-z)。
- **Native 軸和變數。** Chevron、Constructive phase、CZ amplitude、Conditional phase 和 Local Z（含兩個 Heralded 版）用 `RunSpec` 保存具名 `Class counts`，每條分類軸各存標籤和當次可用的讀錯機率表。座標和維度順序見[相位與 CZ 的存檔變更](../../../docs/storage-format-history/2026-12-29-pair-phase-native-v4.md)。Conditional spectroscopy 與 Idle ZZ（含 bias 掃描和 Heralded 頻譜）也用 `RunSpec` 保存 `Class counts`。實際量化的 Delay、Probe frequency、bias 單位及歷史 Labber 版面見[條件頻譜與 Idle ZZ 的存檔變更](../../../docs/storage-format-history/2026-12-29-pair-spectra-native-v4.md)。Native tag 和 registry key 同名。以 `heralded/local_z` 存的檔案見[改名紀錄](../../../docs/storage-format-history/2026-12-21-heralded-local-z-tag.md)。

### 固定步數的檢查

**規則。** Conditional phase、Local Z、Conditional spectroscopy、Idle ZZ 和 RB（含 Heralded 版與 bias 掃描）用 [`Dim` 的固定標籤](../../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)宣告聯合計數的步數與順序。直接分析可以不經存讀，因此分析也檢查步數。

例如 `X mask` 依序有 II、IX、XI、XX 四格。少一格或多一格時，`validate()`、存出、讀回和 `analyze()` 都會拒絕。四格都在而部分值為 NaN，表示有未量測的資料，不是步數錯誤。

**依據。** 使用者 2026-12-29 裁定分析核對步數，2026-12-30 裁定存讀也核對。

## 表單與讀出修正

下列取捨限於[普通入口](#two-qubit-實驗清單)和[多類 herald 入口](#保留多類-herald-的實驗)中的 Idle ZZ、Conditional spectroscopy（兩者都含 coupler bias 掃描）、Constructive phase、Chevron、CZ amplitude、Conditional phase、Local Z、Paired RB／IRB 及其表列 Heralded 版。Single-shot GE 共用精簡表單，但只產生校準，不修正自己的讀出。

**校準來源。** 各實驗只要求實際使用的 Xπ 或 Xπ/2 有對應 qubit 的校準，readout 取指定 mux 的校準。[CZ amplitude](cz_amplitude/guide.md) 用兩顆的 Xπ，[Conditional phase](conditional_phase/guide.md) 用 target 的 Xπ/2 和 spectator 的 Xπ。表單唯讀顯示這些值，臨時換脈衝須先改校準。CZ 脈衝本身是待調參數，沒有 CZ gate 也能填。掃描範圍、Reps 和 Rounds 仍可改。使用者 2026-12-20 裁定。

**修正條件。** 所有保存分類計數的入口接受 linear、circle 或 centroid3，兩顆可以混用。Analyze 用跟著計數保存的讀錯機率表。兩顆的表都可用才校正；缺表時顯示實測比例，表不可反解時另記警告。Idle ZZ 兩版另標明未校正。串擾弱時聯合 5×5 未必更準，還要新增校準欄位，實際需要時才重議。普通版只修正終端讀出，因為 reset 篩掉的分類沒有留下。Heralded 版同時修正 herald 和終端讀出，有 X mask 時先按 mask 分開修正，再換成準備態。保存原始計數，Analyze 可關閉修正，比例不截到 0–100%。使用者 2026-12-20 裁定校正條件，2026-12-27 將適用範圍擴至不同分類器的組合。

**版本選擇。** 目標以外三組參與分析或擬合，才考慮另開 Heralded 版，仍由使用者逐項決定。只畫出來對照不算。例如 Chevron 只擬合目標組，要看旁觀躍遷就換目標再量，避免每次多量三組。使用者 2026-12-20 裁定。

### GE 與 RB 的 Native 資料

[Single-shot GE](singleshot_ge/guide.md) 的 `RunSpec` 保存同發逐發 IQ，不把 IQ 換成分類或矩。RB 和 Heralded RB 的 `RunSpec` 保存原始聯合計數及每條分類軸的標籤和可用的讀錯機率表。座標順序、缺值及舊 Labber 通道見 [GE 與 RB 的存檔變更](../../../docs/storage-format-history/2026-12-29-pair-calibration-rb-native-v4.md)。

## Single-shot GE 寫回

[Two-qubit single-shot GE](singleshot_ge/guide.md) 在 Analyze 為每顆選 circle 或 linear，預設都是 circle。Core 用保存的逐發 IQ 產生每顆的完整 classifier，再用這兩份校準算聯合比例。

[Adapter](singleshot_ge/gui.py) 只在兩顆都有校準時提出一筆 mux 寫回，原樣使用 core 回傳的 classifier。它使用 [GE 初選工具](../measure-authoring.md#readout-分析與-writeback)的 `ge_post_review_note`。任一顆的中心偏移超過 g–e 距離的 10% 時在 `note` 提醒，不影響初選。

## Relaxation wait

使用者 2026-12-21 裁定，一般版（single-shot GE 除外）依 `$mux.module.reset` 是否已設定選擇等待初值，以免上一發的激發影響下一發的準備態。Heralded 版直接量出初態。兩版的數值、缺 T1 時的處理與二維掃描時間見 [Relaxation wait](guide.md#relaxation-wait)。

## cfg 掃描欄位

Conditional phase 和 Local Z 用 `gate_count`，RB 用 `depth` 和 `seed`。保留的 Heralded 版也用單數。這項命名規則不改 Result、存檔軸名、label 或 unit。

舊 cfg 與現行 major 不相容時，依 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)處理。結果相容時回報 `CfgUnavailableWarning`，cfg 為 `None`。保存的分類計數仍可做讀出校正。普通版固定偏壓 Conditional spectroscopy 和 Local Z 直接用 Result 的頻率或 gate counts 分析；其餘計數入口仍需 cfg 才能完成 Analyze。理由見[改名與舊 Run](../../../docs/discussions/2026-11-20-experiment-naming-and-display.md#改實驗-cfg-名稱時怎麼處理舊-run)。已移除的獨立 Heralded 入口不載入舊 run。
