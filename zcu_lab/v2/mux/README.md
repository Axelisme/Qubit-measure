**讀者：** lab-author。查多 tone 表單、座標與逐 tone 分析規則。

# Mux 實驗

## Mux readout 與表單初值

Mux 的 n 是全部 tone 共用點數，不接受每個 tone 各自指定點數。Mux participants 只決定執行順序，未參與 tone 仍須通過驗證。

完整 tone 清單、`participants` 的選取與 lowering 規則見 [ADR-0079〈固定具名元素與參與清單〉](../../../docs/adr/0079-form-field-transitions.md#固定具名元素與參與清單)，readout 路由與資料軸見 [ADR-0074](../../../docs/adr/0074-flat-readout-module.md)。

[Measure support 的 Mux 表單](../support/measure/README.md#mux-表單初值)說明固定 capture、`$participants`、group tone 初值與 one-tone spectroscopy 的 ringup 例外。Mux two-tone spectroscopy 的[表單](twotone_spectrum/form.py)另用固定 relax delay，不讀 T1。接線、功率與 timing 要由操作員核對，初值不是硬體安全保證。

單 resonator 的 `range_find` 與 `freq` 各有 core cfg；共用的是頻率格點和表單起始樹。掃描入口、初值、搜尋與寫回分工見 [One-tone 家族](../onetone/README.md#共用表單初值)。Mux 的頻率掃描改用選定 tones 共用的 MHz offset；在 [Mux one-tone guide](onetone/guide.md)查初值與分析來源，逐 tone 寫回的配對與缺資料行為查 [`mux.onetone.gui`](onetone/gui.py)。

Mux recovery 的初值選擇和缺失或無效 T1 的處理見 [`mux_relax_delay`](../support/measure/mux_forms.py)。

## Mux flux maps

要選 local 或 global 掃描，先分清是各 participant 的 DC 線還是 group 線：

| 掃描 | Local | Global |
| --- | --- | --- |
| 掃讀出頻率 | [`mux/onetone_flux_local`](onetone_flux_local/guide.md) | [`mux/onetone_flux_global`](onetone_flux_global/guide.md) |
| 掃 drive 頻率 | [`mux/twotone_flux_local`](twotone_flux_local/guide.md) | [`mux/twotone_flux_global`](twotone_flux_global/guide.md) |

用各 guide 查外層 DC 與內層頻率設定。Analyze 以原始 `tone` index 選 participant，校準目的地由[固定來源的 Fluxdep writeback](../support/measure/README.md#fluxdep-writeback)決定。Native 保留 tone-major IQ。`Frequency` 只隨 tone 與頻率點變動，不沿 bias 展開；`DC value` 只隨 tone 與 bias 點變動。Labber 保留兩個獨立的座標 logs，訊號按第一軸分成各 tone 的二維 logs。訊號 log 用點索引，實際頻率和 bias 值查對應的座標 log；異質和非等距格點不重採樣。見 [Labber 的維度限制](../../../lib/zcu_tools/datafile/README.md#labber)。

## Mux qubit numeric cores

Mux drive scan 用 [`RangeCfg`](../../../lib/zcu_tools/program/v2/sweep.py) 表示各 tone 的端點，點數由實驗共用。各參與 tone 的座標依點配對，不取 Cartesian product。座標與 IQ 陣列按 `tone_indices` 對應原始 tone 位置；partial IQ 的 NaN 不當成已取數。查各 core 的 cfg、`run` 與存檔宣告。例如 [`prepare_frequency_scan`](twotone_spectrum/core.py) 和 [`prepare_amplitude_scan`](amp_rabi/core.py) 準備每 tone 的量化格點，不執行取數；[Mux GE guide](singleshot_ge/guide.md#read-the-figures) 分開說明 Live 的 probe row 與 Analyze 的準備態配色。[GE 共用模型診斷](../../../lib/zcu_tools/experiment/README.md#ge-模型診斷)說明診斷圖，名稱由各 core 決定。Lab 的無 GUI 數值 helpers 不經 `support/measure/` 取得資料。

## 頻譜的保存與讀回

One-tone、two-tone 頻譜與四種 flux map 都寫 Native major 4，原 tag 與 cfg 版本不變。僅對照本次 Run 的 tone 索引，不依 ADC、頻率或目前的表單重排。連同未完成點的 NaN 保存平均 IQ，不新增 shot sums。已支援的 major 3 檔案仍可 Load，不改寫原檔。完整欄位、單位與 Labber 匯出格點見 [Mux 頻譜的格式變更](../../../docs/storage-format-history/native-v4-mux-spectra.md)。

## Mux OneTone

`MuxOnetoneExp.analyze` 擁有逐 tone 數值計算、失敗隔離與 `MuxOnetoneAnalysis.outcomes`。
GUI 只接線、解析固定 capture 的 route prior／resonator 來源及提出 writeback，不重建 fit。
Route prior 查詢錯誤使整次分析失敗，只有數值擬合例外按 tone 隔離。

### 表單與參與者

Mux OneTone 在 Open／Reset 走 [Mux 綁定驗證的 resonator bring-up 路徑](../support/measure/README.md#mux-綁定驗證)。配對錯誤沿用 [`validate_mux_bindings`](../support/measure/mux_bindings.py) 的診斷，不另加 framework 外部反紅機制。

Readout 選源、Open／Reset 的 `$participants` 名稱轉換與未綁處理見 [Mux 表單初值](../support/measure/README.md#mux-表單初值)。沒有已存來源時可手填有效 readout。`participants` 的型別、範圍與唯一性見 [`MuxOnetoneCfg`](onetone/core.py)。整數錯誤標紅並拒絕 cfg。其他無效 selection 沿宿主 result／Run 診斷定位 participants 並拒絕 Run。

### 資料與 tone 軸

Lab 按輸入順序投影 subset 交 program，RunRecord 保存完整 readout、labels 與 selection，不另存 resonators 或 group identity。Live 圖有 K 條線，legend 由 plotting owner callback 設定；原始 tone_indices 與 signals columns 同序，不重新編號。

### 逐 tone 分析

Capability 為 FIT，所有 active tones 共用同一組分析選項，欄位和預設值見 [`MuxOnetoneAnalyzeParams`](onetone/gui.py)。FIT 核對保存的 cfg、selection、原始座標與資料 shape，每個 column 使用原始 base frequency 加 nominal dfs 並去首尾點。`fit_i` 用原始序號命名，重複 label 不覆蓋圖。每個 active 的 typed outcome 保留成功 scalars 或失敗原因；inactive 不參與分析。缺 cfg 拒絕 FIT，不借目前表單。

### 逐 tone 寫回

Module proposal 從完整 run readout 建立，只換成功 active 的 freq；失敗和 inactive 保留原值，全失敗不提 module。Target 固定 `$mux.readout_rf`。
有 Run／Load capture 時，模組列後新增 `$mux.module.readout` ParameterWriteback，值為同份 capture 解析的 library key。
Apply 模組列與 slot 列後，slot 指向該 library key，下次開表單沿既有 slot 來源讀取。
Capture 為 None 時只保留 module 提案，不提 slot 或逐 resonator scalar。
Adapter 從 Run／Load capture 公開 lookup 取得 `$mux.resonators`，長度須等於完整 N，不是 active K。成功 tone i 以 resonators[i] 提 freq、kappa、ext.theta0 和可 persist 的 route-qualified ext.edelay，每個參數獨立一列。Resonators 長度不符時，保留 readout module 與 capture 可解析的 readout slot 提案，省略逐 resonator scalar，summary 顯示原因。Alias／來源故障仍傳播，不以長度不符掩蓋。
Prior 同樣只查 capture 的 resonator.ext.edelay，按原始 tone 的 generator／ADC route 比對。`edelay` 單位為 µs，留空時每個 active tone 各自使用有限的 route-matched prior 作 branch seed；沒有匹配時，該 tone 使用內部固定 100 µs 上限作 global 搜尋。明填有限數字時，所有 active tones 共用此 branch seed，0 與負數也有效。Seed 是擬合起點，不是固定 delay。非有限或非數字的 `edelay` 輸入會拒絕整次 FIT。Delay 只有 seeded 或非等距 grid 才可 persist，沿單 tone 政策。無 capture 仍可純計算，非空 Apply 沿既有拒絕。Load 用檔內的參數快照，不讀當前 aliases。Duplicate resonators 不去重，由既有 Apply 的重複 destination 驗證處理。

## 時域與 GE 的保存與讀回

Amp Rabi、Len Rabi、T1、Echo 和 Ramsey 各自保存每個 tone 的同發 IQ 特徵總和，不做跨 tone 外積。Native 從總和還原平均 IQ 和分析所需的矩，不另存平均。原本只有平均的來源仍只有平均。GE 保存 probe off/on 的 raw IQ，Load 後可重做逐 tone 校準。六個入口的 tag、cfg 版本與 Labber 選集不變；已支援的 major 3 仍可 Load。各座標、缺測值及 overnight mux 的平均資料見 [Mux 時域的格式變更](../../../docs/storage-format-history/native-v4-mux-time.md)。

## Mux Ramsey

斜坡判準見[共用寫回檢查](../measure-authoring.md#readout-分析與-writeback)。Mux Ramsey 保留原有的 T2、取樣與頻率相對誤差檢查，將斜坡檢查的原因加到同一則 `note`。斜坡檢查不改 T2 或樣本紀錄。T2 停在擬合界限這一項只擋 T2 與樣本紀錄；T2 誤差或殘差過大時，頻率仍不勾選。

## 振幅 Rabi

振幅超過滿刻度時，逐 qubit 套用[振幅 Rabi 寫回](../measure-authoring.md#振幅-rabi-寫回)。
