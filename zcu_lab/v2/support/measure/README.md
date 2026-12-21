**讀者：** lab-author。為 Measure adapter 選擇共用的表單初值、固定來源查詢或寫回工具。

# Measure domain support

`zcu_lab.v2.support.measure` 放至少兩個 concrete adapter 共用的表單政策、分析型別和寫回工具，不 import leaf adapter 或 `zcu_lab.definitions`。只屬於一個實驗的政策留在該實驗，也不從本 package 的 facade re-export；同一家族專用的 helper 留在家族內。共用表單初值不決定寫回或量測順序。Core 不依賴本 package。套件分工見 [ADR-0072〈實驗計算與 GUI 接線〉](../../../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)，重載時的固定依賴見 [Measure authoring](../../measure-authoring.md#實驗重載)。

## Mux 綁定驗證

接線分成 group 拓撲和實際送出的 cfg。兩者都用固定 `DocumentSetCapture`，不刷新、不讀目前 alias、live 檔案或儀器。結構上的等長與重複名稱規則由 [MuxGroup model](../../../components/mux.py) 持有，不在表單另建 schema。

| 需要的檢查 | 入口 |
| --- | --- |
| Resonator bring-up 可以還沒有 qubit 配對 | [`validate_mux_bindings`](mux_bindings.py) 驗證既有 `qubits[i].resonator` 與 `resonators[i]` 是否對應，不把缺配對視為錯誤。Docstring 列出可略過的來源與必須傳出的來源錯誤。 |
| 需要一個 group 或完整有序的 qubit 綁定 | [`require_mux_group`／`require_mux_qubits`](mux_bindings.py) 要求 scalar `mux` 指向 `group/mux`；後者再驗完整配對，可指定完整 numeric tone 數。 |
| 需要兩個 qubit 位置 | [`captured_qubits`](paired_qubits.py) 找出兩個不同元件在完整 `$mux.qubits` 的位置，核對已綁 readout 的類別與 tone 數。只有 caller 要求時才解析 coupler，不限制 qubit 或 coupler 子種類。 |

需要檢查配對的 adapter 在 `make_form(ctx)` 建 Form 前呼叫驗證入口。這些查詢不選擇 active tones。Group 是 lab 定義，見 [ADR-0072〈Mux group 是實驗室的 component 定義〉](../../../../docs/adr/0072-module-boundaries.md#mux-group-是實驗室的-component-定義)；完整清單與參與索引的規則見 [ADR-0079](../../../../docs/adr/0079-form-field-transitions.md#固定具名元素與參與清單)。

## Mux 表單初值

各實驗如何設定等待與掃描座標，見 [Mux readout 與表單初值](../../mux/README.md#mux-readout-與表單初值)。

[`mux_readout_initial`](mux_forms.py) 是 `$mux.module.readout` 的共用選源。一般表單有 slot 就引用完整 module，不讀未採用的 fallback；無 slot 才以 `readout/mux:blank` 和 group wiring、resonator 校準建立可編輯的初值，timing 留必填空白。Readout spectroscopy 選 `wait_for_ringup=True`，有 slot 時複製而不修改來源，兩條分支都依 group 建 tones。飛行時間、κ、ADC window 和 post-delay 的算法及缺值條件見該函式 docstring；初值不是裝置驗證，capability 仍在 Run 檢查。

`READOUT_ELEMENTS` 固定 readout 的槽數而非欄位值。由 group 產生 tone 初值時，ADC 取 `$mux.wiring.ro_ch[i]`；直接引用 slot 時保留已存的 ADC。位置不是 ADC 編號，顯示 label 也不是元件身分。`captured_mux_participants` 將 capture 的 `$participants` 依完整 qubit 或 resonator 清單轉為原位索引。缺 alias 或 [AliasTable 判為未綁的值](../../../../lib/zcu_tools/resources/entry/README.md#global-與-point-alias-表)（包含 `[]`）在建立初值時選全部；非空清單內的未綁元素報錯，不用這個 fallback。外群名稱留作 invalid draft，讓操作者可以改正。`mux_tone_initials` 只在建立初值時清空非參與 tone 的指定 drive、pulse 或 sweep 欄位，平常編輯選取不清除草稿。完整 readout 身分與局部 `flux_dev` 不因未參與而省略。參與欄位與 recovery 的預設詳見 [`mux_forms.py`](mux_forms.py)。Recipe 省略值和明填 null 的差別見 [Mux recipe 輸入](../../../recipes/mux-guide.md#choose-inputs)，不要把 recipe 的 KEEP 當成表單預設。

[`mux_readout_seed_metadata`](mux_forms.py) 依選到的 Slot 或 Template 記初值來源。Readout 與 flux 表單共用 [`seed_metadata`](seed_metadata.py)；只把固定常數 fallback 標為未校準，不把 capture 的推導值標為 measured，也不替 ref-only slot 補資料。捕捉時點及保留使用者輸入的規則見 [ADR-0073](../../../../docs/adr/0073-measure-form-derivation.md#捕捉來源與使用時驗證)。

## 其他表單初值

| 初值 | 共用入口及其責任 |
| --- | --- |
| 選 library 或 template | [`ctx_helpers.source`](ctx_helpers.py) 從固定 capture 選 ref-only `Slot` 或原本的 `Template`，不改 Template 的 seed。 |
| T1 時間尺度 | [`t1_initial_time`](ctx_helpers.py) 分開普通 T1 與 tone T1 的選源，區分缺值與已存無效值。自然等待不選 tone T1，倍率由 caller 決定。 |
| Rabi pulse 與掃描上限 | [`rabi_initial_values`](rabi_initial_values.py) 的 `len_rabi_length_stop` 和 `amp_rabi_initial_pulse` 分別推導上限或選 pulse，保留 arb 資產，不 materialize 或寫回校準。各 Form 自己宣告掃描端點；[`qub_probe_gain_seed_metadata`](seed_metadata.py) 標記 Template 的 gain 初值，路徑由 caller 指定。 |
| 讀出掃描範圍 | [`readout_ranges`](readout_ranges.py) 從 Open／Reset 捕捉的讀出模組決定初值。每個掃描軸預設 31 點。gain 掃 0.5–1.41 倍、保留正負號並截在 [−1, 1]，gain 為 0 或缺 slot 時採 caller 的範圍。ADC 窗掃 ¼–4 倍，缺 slot 時採 0.5–5.0 µs。頻率以讀出模組的頻率為中心，缺 slot 時用 `$resonator.freq`，半寬為 κ；缺 κ 時起訖留空。單軸讀出鏈調參的固定設定取自所選模組；[`chain/ro_optimize/freq_gain`](../../chain/ro_optimize/freq_gain/guide.md) 共用頻率與 gain 初值，固定模組長度，gain 缺初值時用 0.01–1.0 a.u.。表單以 `readout_fallback_seed_metadata` 標記實際採用的常數端點為未校準。共用倍數讓不同調參實驗使用一致的初值；依據為使用者 2026-12-07 裁定。`auto_freq_range`、`auto_gain_range`、`auto_length_range` 共用端點規則但不給點數：頻率半寬為 κ；gain 為 0 或缺 slot 時，gain 改用 0.01–1.0、長度改用 0.5–5.0 µs。 |
| 讀出搜尋起點 | [`auto_initial_values`](readout_ranges.py) 從捕捉的讀出模組填入頻率、gain、ADC 窗三格。gain 為 0 或缺 slot 時三格留空，由粗看選起點。操作者可單獨改起點，不必編輯讀出模組。 |
| CZ library gate 與掃描範圍 | [CZ gate](#cz-gate) 依兩個位置檢查 capture，並提供明選的 cosine fallback，以及共同頻率、脈衝長度和振幅倍率的掃描範圍。 |

## Flux form defaults

[`qubit_flux_initial_values`](flux_defaults.py) 讀固定 FormEnv，使用選定裝置及 detached device info 回推 half／integer，不讀 driver。缺 selected device 或校準時留空。預設取 `$qubit`，掃 coupler 的表單以 `component` 指定 `$coupler`。兩端預設各延伸 half／integer 間距的 10%。Global Mux 用 `$mux.flux_dev`，由 [`global_flux_interval`](mux_flux_forms.py) 合併個別 qubit 的範圍。Local Mux 各 qubit 用自己的 DC 線，須用同一原生單位，不換算。

Analyze 的 picker 改用同次 Run 的來源。[`flux_pick_initial_points`](ctx_helpers.py) 用實際 `cfg.flux_dev`、捕捉的 frame 和 Run snapshot 求初線，不用目前控制值。預設取 `$qubit`，掃 coupler 的實驗以 `component` 指定 `$coupler`。Mux 以原始 `tone` index 選 participant。以 [`MuxFluxPickParams`](../../mux/onetone_flux_local/gui.py) 查 `flux_half`／`flux_int` 的單位和各自的 fallback；在同次 Analyze 用 typed updates，只覆寫指名的初線，不改 capture 或其他 tone。Picker 完成只產生該 qubit 的提案，不執行 Apply。操作見 [Flux picker](../../operator-workflow.md#place-flux-lines)，MCP 交接見 [Mux recipe 的 picker handoff](../../../recipes/mux-guide.md#picker-handoff-and-selected-writeback)。

## Fluxdep writeback

[`fluxdep_writeback_items`](writeback_helpers.py) 接收 Analyze 已選的 qubit、實際被掃的裝置和 Run record，按 [ADR-0082 的量測寫回規則](../../../../docs/adr/0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)準備 point 校準與 ordinary record，不執行 Apply。它把擬合 half、period 大小與未掃儀器的 Run-start 值交給 [`analysis.flux.calibrate_device`](../../../../lib/zcu_tools/analysis/README.md#多-device-flux-座標) 定方向與 offset 分支。Period note 在提供方向選擇時列出正負兩個 offset。Offset 預設勾選，note 只列 Run-start 值與貢獻。兩筆提案分開；只在 period note 列出兩個 offset 時，才可在提案中同時更改方向和 offset。操作見 [Mux recipe 的 picker handoff](../../../recipes/mux-guide.md#picker-handoff-and-selected-writeback)。依據為使用者 2026-12-17 裁定。[條件頻譜 vs. coupler bias](../../two_qubit/conditional_spectroscopy_flux_dep/guide.md)以 `with_record=False` 只取 period 與 offset 兩筆，不另存兩個對稱點。

[`captured_qubit_flux`](record_frame.py) 供 record writer 或 workflow Plan 複製固定 capture 的 `{offset, period}`，未校準不等於缺 capture。Ordinary record 保存原始的 fitted half／integer／正 period、被掃裝置及完整 connected-device snapshot，不把新 point 校準寫入 `flux_frame`。[`RecordWriteback`](../../../../lib/zcu_tools/gui/app/measure/writeback/items.py) 說明 run_id 等 provenance 由 append owner 補入，不由 Lab 重建。校準與原始 record 的分工見 [ADR-0082〈Record 與分析〉](../../../../docs/adr/0082-component-flux-frame.md#record-與分析)。

## CZ gate

[`captured_cz_gate`](cz_gate.py) 核對 gate 內的元件名與 `captured_qubits` 的位置，來源為 `$coupler.module.cz`。缺 slot 時預設為必填空白；只有 `cosine_fallback=True` 才用固定 qubit 名稱與接線建立 inline gate。掃描共同載波，或表單另有共同頻率欄時，用 `hide_swept_frequency=True` 隱藏 inline 頻率欄，不改 library 引用值。`gain_from_x180=True` 讓 inline gate 的兩個 gain 各從自己的 Xπ gain ÷ √2 起步，供以 CZ 強度驅動的實驗使用；頻譜類實驗要較弱的 probe，不開。

三個函式從 `$coupler.module.cz` 的 gate 推出掃描範圍，缺 gate 時端點留空。前兩個遇到 Arb waveform 也留空：

- [`cz_duration_range`](cz_gate.py) 給共同脈衝長度：0.03 µs 到 gate 長度的 3 倍，flat-top 的起點至少比上下緣總長多 10 ns。
- [`cz_frequency_range`](cz_gate.py) 給共同頻率：以 gate 頻率為中心，左右各 `cycles` ÷ gate 長度。
- [`cz_scale_range`](cz_gate.py) 給兩個 gain 的共同倍率：0 到 1.5。較大的 |gain| 會超過滿刻度時提早停，例如 0.8 停在 1.25。

其餘初值也取自這個 gate：[`cz_drive_frequency`](cz_gate.py) 給共同頻率欄。頻譜類實驗用 [`cz_probe_frequency_range`](cz_gate.py) 給 gate 頻率左右固定寬度的掃描，用 [`cz_probe_gain_scale`](cz_gate.py) 給 gain 倍率的初值，再由 `scale_cz_gains` 把倍率乘進 cfg 的 gate。倍率只在表單，存檔保存乘過的 gain。

[`cz_gate_writeback_items`](cz_gate.py) 以來源 Run 的 gate 提出 `$coupler.gates.cz` 和 `$coupler.module.cz`。查該函式的 docstring 決定要替換的欄位、資產提案、初選和 note。實際提交另依 [ADR-0008〈Writeback proposal 與提交〉](../../../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。

## 結果、存檔和讀出寫回

- [`mux_results.py`](mux_results.py) 供 recipe 消費 native analysis 的 JSON 形狀，保留 `index`、`outcomes` 與失敗原因。有來源 cfg 才提供 `names`；以 `names[index]` 查身分，不拿 outcome 的列號當原始序號。寫回的 `ElementIdentity` 仍取原始位置，目的地由固定 capture 驗證，沒有 capture 就不提案。JSON 轉換歸[框架的分析摘要契約](../../../../lib/zcu_tools/experiment/README.md)，adapter 不另建位置投影。
- [`mux_save_stem` 與 `mux_readout_save_stem`](mux_save_names.py) 為 GUI 自己的 `AXES_SPEC` 選命名，不改 core 宣告。前者用 cfg 中參與的 qubit 名，後者用 readout label；完整 run ID 不截短。缺可用 cfg 或名字則用預設 roles 命名，不查目前 group。
- [`read_chi_kappa`](singleshot_shared.py) 從固定 Run capture 取 Analyze 的 χ／κ。分類與混淆矩陣讀 saved readout cfg。[`rabi_calibration_writeback`](singleshot_rabi.py) 將有效的聯合 fit 交給 builder，提出完整 classifier replacement，不以 live point 補 cfg 或 capture。讀出模組的校準規則見 [ADR-0074](../../../../docs/adr/0074-flat-readout-module.md)。
- [`tuning_writeback`](readout_tuning.py) 取 Run 的讀出模組，只替換呼叫端提供的欄位，目的地以 capture 解析 `$resonator.module.readout`。缺 pulse readout 目標時不提候選。DPM 的合併及 proposal 接法見 [Measure authoring〈Readout 分析與 writeback〉](../../measure-authoring.md#readout-分析與-writeback)。
