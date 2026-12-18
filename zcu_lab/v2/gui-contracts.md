# Measure GUI contracts

**讀者：** lab-author、framework-dev、agent。查閱 concrete adapter 的來源、分析、writeback 與 capability 契約。

使用者入口見 [tutorial](../tutorial/README.md)。

## 目錄

- [Ownership](#ownership)
- [共用 lifecycle hooks](#共用-lifecycle-hooks)
- [Mux OneTone](#mux-onetone)
- [OneTone、TwoTone 與 Lookback](#onetonetwotone-與-lookback)
- [Reset adapters](#reset-adapters)
- [Singleshot 與 Readout optimize](#singleshot-與-readout-optimize)
- [JPA adapters](#jpa-adapters)
- [分析輸出與 Form cfg](#分析輸出與-form-cfg)
- [Capability 宣告與實作](#capability-宣告與實作)
- [修改原則](#修改原則)

core.py 的 Experiment 擁有 run 與 analyze 的計算；gui.py 只接線、解析來源、決定 writeback 與 operator guide。
擬合、逐 tone 迴圈、失敗隔離與結果型別屬於 core。GUI 為 writeback 做的有限值檢查與摘要整理不算分析計算。
mux/onetone 的逐 tone 數值計算、outcomes 與單 tone 失敗隔離由 core 擁有。
gui.py 保留來源與 route prior 解析，以及 writeback。
修改實驗前讀 core.py、form.py 與 gui.py，分工規則見 ADR-0072。

`gui.py` 以具名參數組裝 Adapter。框架在 Open／Reset 呼叫 adapter 的 `make_form(ctx)`，表單定義留在 `form.py`。
PostAnalysis 的 writeback 與 primary 各自持有 opaque draft，adapter 不接觸 Writeback 實作。
`RecordWriteback` 只 append adapter 提供的 JSON object，framework 不補座標。
格式由 adapter 間的 policy 決定，見 [Record policy](measure-authoring.md#record-policy)。
Adapter 寫 record 時從 Run 複製完整 device snapshot；mux 的 global coil 與各 local 線都保留。
缺 metadata 或 snapshot 時，adapter 記 `no device snapshot` warning 並省略 record，其他 proposals 不受影響。
RPC kind 與 ID prefix 使用 `record`，written key 使用 `records`，不接受舊名稱。

## Ownership

實驗 Form 不提供首發等待。不要在輸入型別、隱藏欄位、Open／Defaults 初值或來源資訊保留 `initial_delay`。首發等待由[取數程式與 builder](experiment-authoring.md#builder-與-module-的生命週期)決定，不是操作員可調的 `relax_delay`。

T1、T2Echo、T2Ramsey、AmpRabi、LenRabi 與 GE 的 summary 包含 core-owned fit_quality。共用 mechanics 只投影數值與具體 summary 路徑，不重算品質。GUI 與 MCP 讀同一份結果，低 r2 不增加 accept 門檻。GE 保留 joint／ground／excited 身分，post 不產生新 fit。

- `zcu_tools.gui.app.measure.adapter.value.Adapter` 擁有共用的 framework implementation，不含實驗 policy，也不認得 Experiment。作者傳入 spec，experiment_tag 由 spec.tag 取得。此 package 提供實驗定義與 domain support。
- `lookback/`、`onetone/`、`mux/`、`twotone/`、`singleshot/`、`jpa/` 擁有 concrete experiment definitions。Leaf 的 `gui.py` 對應 `core.py`。專用 helper 留在 leaf；同群組共用的 helper 留在 family。
  `jpa/` 的六個 adapter（`freq` / `flux` / `power` / `auto_optimize` /
  `flux_onetone` / `check`）是單一可發現的 JPA 校準 family，依 bring-up 順序
  註冊於 `../definitions.py`。Concrete adapters 各自擁有 acquisition 初值政策，
  並共同暴露 `reps` / `rounds` / `relax_delay`。四個 qubit SNR adapter 的
  `relax_delay` 採 `1*T1`，透過 `support/measure/ctx_helpers.py` 的
  `t1_initial_time` 共用固定 capture 的來源分類 mechanics。有效 T1 回傳
  `Expr("<倍率> * <來源路徑>")` tree seed，保留呼叫端的名稱或 alias；Form
  以既有機制求值，`seed_sources` 保存 expression 與 available 狀態。
  缺值用 `倍率 × 30 µs` 字面值，無效值留空必填，來源故障傳遞 owner 的原錯誤。
  初值可覆寫，不寫回校準。純反射的 `flux_onetone` / `check` 等待維持
  `0.1 µs` / `0.5 µs`，六個 adapter 的 `reps` / `rounds` 不變。Auto optimizer 的 sweep `expts`
  是 allocation resolution hint，flux 則使用中性 device-value contract。完整家族
  契約見 `measure-authoring.md`。
- `support/measure/` 是公開支援 package，提供至少被兩個 concrete adapters 共用的 mechanics。
  已定案且供多個 Form 共用的初值政策也可集中在具名 domain helper，例如 T1 時間尺度、Rabi 候選與讀出掃描的長度差。
  Tone 掃描的 Stop 來源與初值政策見 [T1 與等待](measure-authoring.md#t1-與等待)。
  Mux recovery 在建 Form 時比較各顆的捕捉初值，
  保留最大者的 seed。缺 T1 以 30 µs 參與比較，缺值勝出時仍為 150 µs 字面值。
  任一無效 T1 留空。
  各 Form 仍明確選擇倍率或場景，並組合表單結構。校準政策不進入 generic framework，也不擴及 writeback 或實驗順序。
  本 package 不擁有 registry order，也不 import concrete adapter。
- `support/resonator.py` 不依賴 GUI，供 `onetone/freq` 的 One pole 與 `mux/onetone` 共用模型擬合。各 core 選擇 renderer 和擬合選項，各 adapter 解析 delay prior 並決定寫回。`onetone/freq` 選用投影擬合時，adapter 讀取回傳的 delay 診斷。Two poles 直接呼叫 [fitting 的雙 pole 入口](../../lib/zcu_tools/analysis/fitting/README.md#two-pole-iq-fitting)，不提出寫回。Core 不經 `support/measure/` 載入 GUI。
- `../definitions.py` 明確列出可重載的 adapter catalog；`../components/` 擁有 startup-only component schema 註冊。
- Reload experiments 會重建 concrete adapters 及 family helpers，但保留 framework `Adapter` 與 `support/measure/`。
  修改這些共用基礎層需重啟 app；concrete module import 不得有硬體或背景工作副作用。

儀器名稱欄位使用 `from zcu_tools.cfg_model import DeviceName`，例如 `flux_dev: DeviceName` 或 `dc_device: DeviceName | None`。`FieldMeta` 仍提供 label 與 description。Form adapter 自動列出 Open／Reset 時捕捉的儀器名稱，不使用 choices 驗證 membership，清單外字串仍可提交。預設顯示下拉，欄位右鍵的 Edit as text／Choose from list 執行欄位的 `toggle_text` command，agent 用 `draft_edit(target={"kind":"tab","tab_id":"t3"}, ops=[{"path":["flux_dev"],"command":"toggle_text"}])`。切換保留目前值，模式不寫 cfg 或保存。Reset 及重建 FormState 的 Refresh sources 回預設下拉。手寫 workflow FormModel 改從 `zcu_tools.gui.form_adapter` import `DeviceName`，由 alias 附加同一 provider。Component 名稱與 library key 不使用此標記。Provider 的欄位與建議值規則見 [Form adapter〈選擇入口〉](../../lib/zcu_tools/gui/form_adapter/README.md#選擇入口)。

## 共用 lifecycle hooks

作者宣告五種 frozen、keyword-only 值。完整簽名見
[Adapter 與 stage values](../../lib/zcu_tools/gui/app/measure/adapter/value.py) 和
[typed hooks](../../lib/zcu_tools/gui/app/measure/adapter/hooks.py)。

| 宣告 | 來源與結果契約 |
| --- | --- |
| `Adapter(spec, make_form, run, guide, analysis=None, post_analysis=None)` | 接上保存 spec、表單、Run 與 guide，不宣告 capability 或 artifact hooks。 |
| `Guide(markdown, schematic=None)` | 指名 operator guide 的 Markdown 與選填的 Guide 頁右側示意圖；之後的說明類宣告加在這裡，不加 Adapter 參數。寫法見 [Operator guide 格式](measure-authoring.md#operator-guide-格式)。 |
| `make_form(ctx)` | 回傳 Form[T_Input]，型別可不同於實驗 cfg。Open／Reset 用固定來源建 fresh input；Refresh 保留輸入與已解析初值。 |
| `run(inp, *, context)` | 接收 Form 輸出，自行轉成實驗 cfg、呼叫 core 並回傳 RunRecord。沒有轉換也宣告本地 run。Host 保留 record 與實際 cfg，不另外包 record。額外驗證在 run 開頭進行。 |
| `Analysis(fn, options=None, writeback=None, summary_lines=None)` | 同步分析接既有 typed request。options(source, env) 生成初值物件；其型別提供欄位。 |
| `Interactive(plugin, frontend, options=None, writeback=None, summary_lines=None)` | 與 Analysis 使用同一 primary 欄位，互斥只靠型別。Host 擁有 session 與 operation。 |
| `PostAnalysis(fn, options=None, writeback=None)` | 接已採用 primary 結果；options 另收該結果，writeback 使用獨立 draft。 |
| `restore`、`data_item`、`analysis_item` | Framework 依 spec 提供，作者不覆寫。不做 I/O、不讀目前表單或重捕歷史。 |

RunRecord 明確配對實驗 cfg 與 Result，framework 不從 opaque handle 猜 cfg 或資料。
Primary options 在成功 Run／Load 後建立表單時生成一次，post 在 primary 成功後生成一次。
Schema 查詢、JSON 重建與分析點擊不重跑生成函式。使用者編輯後的物件交給 fn。
無 options 時表單為空但分析仍可用。
要核對已發布的 Primary 結果使用哪些 options，見 [Completion and provenance](../../lib/zcu_tools/gui/app/measure/remote/README.md#completion-and-provenance) 的
`result_params`、`source_operation_id` 與帶 `operation_id` 的 `tab.get_analyze_result`。
Primary 發布時呼叫 `summary_lines(source)`。回傳有序的純文字 tuple；缺少來源值就省略該行。
GUI Analysis 依原順序顯示 adapter 摘要行。MCP 透過 RPC 的
[AnalysisPresentation](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)
回傳同一份摘要行與來源 Run ID。Save 不將摘要行放入原生分析 JSON。採集設定的範圍見[呈現指南](figure-style.md#r10圖放理論重點採集設定放摘要)。
Save／MCP 將 native 分析結果交給 [Measure 的共用摘要轉換](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)，不呼叫實驗 serializer，也不要求結果 base。
結果根須為 dataclass、pydantic model 或字串 key 的 Mapping，summary 固定為 strict JSON object。
Converter 依原生欄位名轉換，非有限數值轉為 null。Live RPC 的 `invalid` 回報對應路徑，
保存文件只含 pane、parameters、summary，不保存 invalid；重開存檔只看得到 null。

[`LoadService`](../../lib/zcu_tools/gui/app/measure/services/load.py) 保留目前表單與其固定來源，
不從 loaded record.cfg 回填。分析與寫回求值用檔內 `ParameterSnapshot`；缺快照用空內容，不讀取歷史 point 的現存值或目前 aliases。見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。
保存路徑、格式與檔案寫入由 framework 的
[`ArtifactHandover`](../../lib/zcu_tools/gui/app/measure/artifacts/handover.py) caller 與
[experiment artifacts owner](../../lib/zcu_tools/experiment/README.md#實驗介面與資料) 負責。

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

## OneTone、TwoTone 與 Lookback

OneTone Freq 提供 route-qualified delay calibration 與 readout writeback；GUI 的 `edelay` 是 seed，不是固定值。兩者的入口見 [One-tone〈Electrical delay〉](onetone/README.md#freq-的-hanger-初值與-delay)。
有效 pulse-readout module 提案後，有 capture 時新增 `$resonator.module.readout` ParameterWriteback，值為同份 capture 將 `$resonator.readout.readout_rf` 解析的具體 root。
Apply 模組列與 slot 列後，resonator 的 readout slot 指向該 library root，不需要 `$qubit` alias。
單 qubit 表單透過 `resonator: $qubit.resonator` alias 讀取 `$resonator.module.readout`，缺 slot 時使用 readout 範本，不讀 qubit 上的舊 slot。
Capture 為 None 時保留原有 scalar 與 module 提案，alias／來源故障沿 owner 契約傳播。
OneTone PowerDep 把 SNR stop control 放進 typed cfg。
OneTone FluxDep 的 run 將同次 cfg 與純 Result 配成 RunRecord，interactive plugin 明確取該 source 的資料並捕捉成唯讀 inputs。
GE 的 FIT／post 分別發布 `fit`／`post` 具名圖，post 使用已採用的 primary FIT；
OneTone FluxDep 用具名 2D `measurement` liveplot。互動 Done 從 committed state 呼叫 Qt-free kernel 與原生圖 builder，產生 GUI-owned 數值結果與 `pick` 圖。Qt 畫布只負責預覽。TwoTone FluxDep 的 run 也回傳 RunRecord，plugin 從 explicit source 捕捉 inputs，保留 phase 投影並共用這條終止 renderer。TwoTone Freq 的 FIT 回傳頻率與線寬及其誤差，fit 圖另交 Plots；TwoTone PowerDep 的 run 回傳 canonical records。Lookback FIT 只輸出 predict_offset scalar，具名 fit 另由 Plots 發布；GUI ratio0.1／smooth1.0 與 timeFly writeback 不變。其餘 adapters 同樣使用 explicit records，framework 不提供 pyplot 或舊簽名 fallback。
TwoTone AmpRabi／LenRabi 的 run 回傳 RunRecord，FIT 以 explicit source 與 typed options 分析，結果包含 scalar 與 core fit_quality，`fit` 圖交給 Plots。校準 pulse module writeback 只從該 source.cfg 複製 qub_pulse。缺 cfg 時，AmpRabi 不提案，LenRabi 只提出 `rabi_freq`。AmpRabi 的滿刻度處理見[振幅 Rabi 寫回](README.md#振幅-rabi-寫回)。
T2Echo／T2Ramsey 的 Form 使用具名 Input；adapter.run 將頂層 detune_ratio 轉成要求的 `cfg.detune`，並回傳同次 cfg／Result 的 RunRecord。Analysis 回傳 scalar 與 core fit_quality，並發布具名 fit。Ramsey 的操作員摘要從該次 cfg 讀 Reps × Rounds，從 Result 讀實際 detune。Ramsey q_f writeback 必須具有來源 cfg、實際 detune 與已提交的 fringe fit；canonical load 缺實際 detune 時省略此摘要行，寫回只提 t2r。
CKP 的 run 配對 cfg 與純 Result 為 RunRecord，兩張 measurement 熱圖分別呈現 ground／excited。FIT 只提交 chi／kappa／res_freq scalar與具名 fit 圖，保留 chi／rf_w／readout_f writeback。

## Reset adapters

Reset adapters 將同次 cfg／Result 配成 RunRecord，FIT 使用 explicit source 與本次 Plots。
SingleToneFreq、DualToneFreq、DualTonePower、BathFreqGain 與 BathPhase 將本次分析純量
依原順序寫到 `$qubit.ext.*`。七個 default readers 從固定 capture 的 ext 建立 tested_reset
或 sweep，missing/null/invalid 沿既有 lowering 失敗。BathFreqGain 保留 resonator/rabi seed。
SingleToneFreq 只換本次 tested_reset 的 frequency，DualTonePower 只換兩 gain，BathPhase
獨立複製兩 variant，只換 max/ground 與 min/excited phase。其他完整 schema 欄位保留，
不以 ext 或舊 library module 覆蓋實測 cfg，也不加缺 ext gate。
三個 finisher 提出 `$qubit.reset.reset_10`、`reset_120` 或 `reset_bath`/`reset_bath_e`
固定 roots，以及可選的 `$qubit.module.reset` row。Slot 值是同份 capture 解析的具體 root，
bath 預設 ground。Cfg 或 capture 為 None 時只保留純量，source/alias/materialization
錯誤仍傳播。三個 length adapter 無 fit，返回空 proposal collection，不提 cfg-only module。
DualToneFreq 與 BathFreqGain 不提 module。逐列 Apply 與 ledger 失敗政策由 framework owner
維持，不加聯動或跨檔交易。Dual Freq 的 adapter `run` 以 `cfg.with_updates(method="hard")`
建立實際執行的 cfg，交 core 並存入同次 RunRecord，不由 run kwargs 隱藏。

## Singleshot 與 Readout optimize

Singleshot Amp／Len Rabi、Check、ResetCheck、AC Stark 的 run 回傳 RunRecord，FIT 使用 explicit source／typed options／Plots，不在 GUI 數值結果保存 Figure。Rabi 保留完整 numeric fit 供共同 calibration writeback 判斷；ResetCheck 只投影 populations summary，不推導 reset fidelity。[Check 的 `CheckExp.analyze`](singleshot/check/core.py) 從保存的 readout classifier 取 GE centers；[AC Stark 的 Analyze 接線](singleshot/ac_stark/gui.py) 從固定參數來源取 chi／kappa／cutoff，再交 core options。
Singleshot T1／Tone／Tone sweep adapters 將同次 cfg／Result 配成 RunRecord。Analyze 使用保存的 readout 校準，向本次 Plots 發布 fit 圖。普通 T1 與固定 tone 版回傳同一型別，含 `t1`、`t1_b` 和同次 joint fit 的 `fit_quality`。兩版各自以主模 `t1` 提案寫回 `$qubit.t1` 與 `$qubit.ext.t1_with_tone`。Tone sweep 不回傳數值摘要或 writeback；光子數換算參數讀取分析的固定來源。
Singleshot MIST Freq／Power／PreFreq／FreqPower adapters 將 cfg 與 Result 配成 RunRecord。FIT 使用 explicit source 與 typed options，只提交空數值結果，fit 圖另交 Plots。只有 Power 使用 ac_stark_coeff／log_scale，FreqPower 不轉交無作用的參數。

上述 MIST adapters、固定 tone T1、Tone sweep、ResetCheck 和 AC Stark 從 Analyze 來源的 `RunRecord.cfg.readout` 呼叫 [`readout_confusion_matrix`](support/singleshot/util.py)，不讀目前 point 的讀出校準。直接呼叫 core 並提供 `options.confusion_matrix` 時，caller 也須從同一來源經該 reader 取得矩陣或 `None`，不可傳未經 reader 的矩陣或使用目前 point 的值。普通 T1 在 core 讀取同一來源。
[Readout AutoOpt](twotone/ro_optimize/auto/gui.py) 的 cfg 用連續範圍，不指定點數。Run 將 cfg 與 Result 配成 RunRecord，[grouped persistence spec](twotone/ro_optimize/auto/data.py) 保存搜尋點、搜尋紀錄與獨立補量。Analyze 需要同次保存的 cfg，並用紀錄畫 fit 圖、發布搜尋摘要，不重跑搜尋。只有補量得到有效分數時才提出最佳頻率、gain、長度與 readout_dpm 寫回。
Readout optimize Freq／FreqGain／Length／Power adapters 將 cfg／Result 配成 RunRecord，FIT 將表單 smoothing／duration／penalty 轉為 core options，只提交 best scalar 與獨立具名 fit。Writeback 保留 `$qubit.ext.best_ro_*` scalar；readout_dpm 以 source.cfg 的 pulse readout 配合固定 capture 補足缺少的最佳值，cfg=None 時略過 module，不以目前表單補來源。
五個 readout optimize adapter 的 module target 是 `$resonator.readout.readout_dpm`。有效 module 提案後，有 capture 時新增 `$resonator.module.readout` ParameterWriteback，指向同份 capture 解析的最佳化 root。Apply module 與 slot 後，後續使用該 resonator 的表單沿 slot 取得最佳化讀出。無 capture 時只提出 module；沒有 module 提案時不提出 slot。

## JPA adapters

JPA Freq／Flux／Power／Check／OneToneFlux 的 run 配對 cfg／Result。前四個 primary 使用 explicit source 與本次 Plots，前三者只回傳最佳 scalar，Check 為空數值結果。Flux／Power 保留 GUI 圖軸重標政策與 best_jpa_* writeback，缺 cfg 也可離線分析。AutoOptimize 也以 RunRecord 傳遞 grouped 結果，num_points 進 typed cfg；FIT 保留 phase 色彩與 neutral flux label，三個 best_jpa_* writeback 只取該來源的最佳 scalar。

## 分析輸出與 Form cfg

Form 以固定 FormEnv 求值、轉換並驗證 T_Input。Guard 接受隔離副本後交給 adapter.run；
框架不猜實驗 cfg 的形狀，也不提供 extras／lower 或 validate_run_request。
RunContext 擁有 devices、SoC handles、plots 與 cancel_signal。Run owner 在取得 hardware lease 後、
呼叫 adapter.run 前捕捉 device snapshot，供當次 acquisition evidence 使用。
分析與 writeback 只讀 record 與各自固定來源，不讀目前 Form input。

插件自行定義 typed 成功輸出的欄位，決定需要保留的選項與重現資訊。
Framework 保存來源、插件輸出與圖，不要求完整 options 或保證可重現性。
`params` 保持表單輸入，互動 Done 不以終態 options 替換它。
GUI 與 remote 讀同一份已提交輸出；取消或失敗不覆蓋前次成功紀錄。

`form.py` 以 `Form(input_type, tree, ...)` 集中表單結構、初值與來源選擇。
輸入型別的 annotations 與 FieldMeta 定義型別、驗證和欄位顯示資訊。
需要轉接時宣告具名 Input，由 adapter.run 轉成實驗 cfg；record 只保存實驗 cfg。
Generic model 生成、module materialization 與 typed cfg 轉換由
[`zcu_tools.gui.form_adapter`](../../lib/zcu_tools/gui/form_adapter/README.md) 擁有，
通用輸入狀態與驗證由 [`gui.form`](../../lib/zcu_tools/gui/form/README.md) 擁有。
Concrete Form 選擇 `support/measure/` 的 domain helpers；實驗結構與初值政策仍由 lab 擁有，
不移入 generic framework。

## Capability 宣告與實作

Capabilities 由 Adapter 的 primary 值型別與 post_analysis 有無推導，不由作者手填。
所有 Run 都需要 SoC。所有 adapter 都可按 Load，包括 mux_flux 四個實驗；
spec 判定檔案是否相容，不支援時顯示原因並保留舊成果。
2.0 cfg 不轉換，Load 後 record.cfg 為 None，資料、metadata 與 cfg_issue 保留。

Adapter 有七個型別槽，配對實驗 cfg、raw Result、primary options／result、post options／result 與 T_Input。
T_Input 預設為實驗 cfg，四個可選分析槽預設 None，由具名參數推導，不手寫泛型。
建值時驗必要輸入，不做 I/O；registry 只接受 Adapter、檢查名稱非空與不重複。
異質 registry 的型別抹除集中於註冊處，不加入 class/value 相容路徑。
Figures-only 分析回 None，具名圖與空數值摘要照常保留，不提出 writeback。
即使沒有數值結果，已發布的圖也可讓 `has_analyze_result` 成立。
RPC 的空摘要見 [Analysis presentation](../../lib/zcu_tools/gui/app/measure/remote/README.md#analysis-presentation)；recipe 如何接收空結果，見 [作者可呼叫的操作](../recipes/README.md#作者可呼叫的操作)。
`onetone/power_dep`、`twotone/power_dep`、`twotone/zigzag` 與 `jpa/flux_onetone` 從明確的 Run／Load 來源提供 figures-only Analyze。Load 不自動畫圖。按 Analyze 發布具名圖與有來源 cfg 時的 Reps × Rounds，不回傳數值 Analysis 或 writeback。

## 修改原則

1. 單一實驗的初值政策留在其 `form.py`；其他設定、文字與流程 policy 留在 authoritative adapter file。
2. helper 確實出現第二個 caller，且有清楚 mechanics seam 或符合上述共用初值政策邊界時，才移入 `support/measure/`。
3. 不以 forwarding wrapper 隱藏單行邏輯；不讓 `support` 解讀 registry key 或實驗順序。
4. 新增 adapter 時同步加入 `../definitions.py` 與 operator guide；測試邊界與驗收方式遵循 [ADR-0072](../../docs/adr/0072-module-boundaries.md#分層)。改到 Analyze 或 PostAnalyze 接線時，另做 [Analyze GUI 接線的核對](../../tests/README.md#analyze-gui-接線的核對)。

單一實驗的 range centre/span/fallback 直接寫在其 `form.py`。已定案且多個 Form 共用的初值來源、有效性與首次值，可由上述具名 domain helper 擁有。
writeback target/description/role 仍直接寫在 authoritative adapter；共用 writeback helper 只提供不含這些具體值的 parameterized mechanics。
