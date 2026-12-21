**讀者：** lab-author。查多 tone 表單、座標與逐 tone 分析規則。

# Mux 實驗

## Mux readout 與表單初值

Mux 的 n 是全部 tone 共用點數，不接受每個 tone 各自指定點數。Mux participants 只決定執行順序，未參與 tone 仍須通過驗證。

完整 tone 清單、`participants` 的選取與 lowering 規則見 [ADR-0079〈固定具名元素與參與清單〉](../../../docs/adr/0079-form-field-transitions.md#固定具名元素與參與清單)，readout 路由與資料軸見 [ADR-0074](../../../docs/adr/0074-flat-readout-module.md)。

[Measure support 的 Mux 表單](../support/measure/README.md#mux-表單初值)說明固定 capture、`$participants`、group tone 初值與 one-tone spectroscopy 的 ringup 例外。Mux two-tone spectroscopy 的[表單](twotone_spectrum/form.py)另用固定 relax delay，不讀 T1。接線、功率與 timing 要由操作員核對，初值不是硬體安全保證。

單 resonator 的 `range_find` 與 `freq` 各有 core cfg；共用的是頻率格點和表單起始樹。掃描入口、初值、搜尋與寫回分工見 [One-tone 家族](../onetone/README.md#共用表單初值)。Mux 的頻率掃描改用選定 tones 共用的 MHz offset；在 [Mux one-tone guide](onetone/guide.md)查初值與分析來源，逐 tone 寫回的配對與缺資料行為查 [`mux.onetone.gui`](onetone/gui.py)。

Mux recovery 在建 Form 時比較各顆的捕捉初值，保留最大者的 seed。缺 T1 以 30 µs 參與比較，缺值勝出時填入 150 µs 字面值。任一 T1 無效就留空。

## Mux flux maps

要選 local 或 global 掃描，先分清是各 participant 的 DC 線還是 group 線：

| 掃描 | Local | Global |
| --- | --- | --- |
| 掃讀出頻率 | [`mux/onetone_flux_local`](onetone_flux_local/guide.md) | [`mux/onetone_flux_global`](onetone_flux_global/guide.md) |
| 掃 drive 頻率 | [`mux/twotone_flux_local`](twotone_flux_local/guide.md) | [`mux/twotone_flux_global`](twotone_flux_global/guide.md) |

用各 guide 查外層 DC 與內層頻率設定。Analyze 以原始 `tone` index 選 participant，校準目的地由[固定來源的 Fluxdep writeback](../support/measure/README.md#fluxdep-writeback)決定。Native 保留 tone-major IQ；Labber 匯出按第一軸分成各 tone 的二維 logs，讀取端不重組，見 [Labber 的維度限制](../../../lib/zcu_tools/datafile/README.md#labber)。

## Mux qubit numeric cores

Mux drive scan 用 [`RangeCfg`](../../../lib/zcu_tools/program/v2/sweep.py) 表示各 tone 的端點，點數由實驗共用。各參與 tone 的座標依點配對，不取 Cartesian product。座標與 IQ 陣列按 `tone_indices` 對應原始 tone 位置；partial IQ 的 NaN 不當成已取數。查各 core 的 cfg、`run` 與 `AXES_SPEC`。例如 [`prepare_frequency_scan`](twotone_spectrum/core.py) 和 [`prepare_amplitude_scan`](amp_rabi/core.py) 準備每 tone 的量化格點，不執行取數；[Mux GE guide](singleshot_ge/guide.md#read-the-figures) 分開說明 Live 的 probe row 與 Analyze 的準備態配色。[GE 共用模型診斷](../../../lib/zcu_tools/experiment/README.md#ge-模型診斷)說明診斷圖，名稱由各 core 決定。Lab 的無 GUI 數值 helpers 不經 `support/measure/` 取得資料。

## Mux OneTone

`MuxOnetoneExp.analyze` 擁有逐 tone 數值計算、失敗隔離與 `MuxOnetoneAnalysis.outcomes`。
GUI 只接線、解析固定 capture 的 route prior／resonator 來源及提出 writeback，不重建 fit。
Route prior 查詢錯誤使整次分析失敗，只有數值擬合例外按 tone 隔離。

MuxGroup 的必填 resonators 保存有序 resonator 名稱。選填 qubits 由 model 檢查等長與重複 qubit。提供時，Mux OneTone 的 Form 在 Open／Reset 以固定 DocumentSetCapture 逐項檢查 component 存在、qubit／resonator kind 和 qubit.resonator 對應，缺失或 null 同樣拒絕。錯誤指名欄位、index 與實際值，不另加 framework 外部反紅機制。無 qubits 時不套這些跨 component 檢查，也不額外拒絕重複 resonator。

Mux OneTone 的 Readout 初值取 `$mux.module.readout`，沒有來源可手填有效 readout。participants 須非空、唯一且為完整 readout 範圍內的整數，不接受 bool、float 或字串。Open／Reset 依同次 capture 的 `$mux.resonators` 將 `$participants` 名稱轉成 indices，缺列、未綁或空清單選全部。外群名稱保留為可編輯的 invalid draft，整數錯誤標紅並拒絕 cfg。非空清單的未綁元素拒絕 Open／Reset，不 fallback。其他無效 selection 沿宿主 result／Run 診斷定位 participants 並拒絕 Run。Lab 按輸入順序投影 subset 交 program，RunRecord 保存完整 readout、labels 與 selection，不另存 resonators 或 group identity。Live 圖有 K 條線，legend 由 plotting owner callback 設定；原始 tone_indices 與 signals columns 同序，不重新編號。Capability 為 FIT，所有 active tones 共用 onetone/freq 的四欄設定：`model_type`、`fit_bg_amp_slope`、`fit_bg_phase_curvature`、`edelay`，預設依序為 `hm`、`True`、`False`、留空。FIT 核對保存的 cfg、selection、原始座標與資料 shape，每個 column 使用原始 base frequency 加 nominal dfs 並去首尾點。`fit_i` 用原始序號命名，重複 label 不覆蓋圖。每個 active 的 typed outcome 保留成功 scalars 或失敗原因；inactive 不參與分析。缺 cfg 拒絕 FIT，不借目前表單。
Module proposal 從完整 run readout 建立，只換成功 active 的 freq；失敗和 inactive 保留原值，全失敗不提 module。Target 固定 `$mux.readout.readout_rf`。
有 Run／Load capture 時，模組列後新增 `$mux.module.readout` ParameterWriteback，值為同份 capture 解析的 module root。
Apply 模組列與 slot 列後，slot 指向該 library root，下次開表單沿既有 slot 來源讀取。
Capture 為 None 時只保留 module 提案，不提 slot 或逐 resonator scalar。
Adapter 從 Run／Load capture 公開 lookup 取得 `$mux.resonators`，長度須等於完整 N，不是 active K。成功 tone i 以 resonators[i] 提 freq、kappa、ext.theta0 和可 persist 的 route-qualified ext.edelay，每個參數獨立一列。Resonators 長度不符時，保留 readout module 與 capture 可解析的 readout slot 提案，省略逐 resonator scalar，summary 顯示原因。Alias／來源故障仍傳播，不以長度不符掩蓋。
Prior 同樣只查 capture 的 resonator.ext.edelay，按原始 tone 的 generator／ADC route 比對。`edelay` 單位為 µs，留空時每個 active tone 各自使用有限的 route-matched prior 作 branch seed；沒有匹配時，該 tone 使用內部固定 100 µs 上限作 global 搜尋。明填有限數字時，所有 active tones 共用此 branch seed，0 與負數也有效。Seed 是擬合起點，不是固定 delay。非有限或非數字的 `edelay` 輸入會拒絕整次 FIT。Delay 只有 seeded 或非等距 grid 才可 persist，沿單 tone 政策。無 capture 仍可純計算，非空 Apply 沿既有拒絕。Load 用檔內的參數快照，不讀當前 aliases。Duplicate resonators 不去重，由既有 Apply 的重複 destination 驗證處理。

## Mux Ramsey

斜坡判準見[共用寫回檢查](../measure-authoring.md#readout-分析與-writeback)。Mux Ramsey 保留原有的 T2、取樣與頻率相對誤差檢查，將斜坡檢查的原因加到同一則 `note`。這項檢查不改 T2 或樣本紀錄。

## 振幅 Rabi

振幅超過滿刻度時，逐 qubit 套用[振幅 Rabi 寫回](../measure-authoring.md#振幅-rabi-寫回)。
