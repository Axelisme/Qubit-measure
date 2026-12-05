# Measure domain support

**讀者：** lab-author。查閱多個量測 adapter 共用的表單初值、分析載體與 writeback 工具。

**Last updated:** 2026-11-22，Run 頁 Defaults 與 mux 初值

這個公開支援 package 擁有至少兩個 measure experiment adapters 共用的 implementation
mechanics：analysis carriers、writeback helpers 與跨實驗的 context utilities。
已定案且供多個 Form 共用的初值政策集中在具名 domain helper，涵蓋 T1 時間尺度選源、Rabi 來源與首次初值、讀出掃描的長度差，以及 mux readout 的 ringup 等待。
各 Form 仍明確選擇倍率或場景，並組合表單結構。校準政策不進入 generic framework，也不擴及 writeback 或實驗順序。

`mux_forms.py` 集中八個 mux Forms 的 readout 初值，以及七個 qubit Forms 的固定名稱與 recovery 初值。
Qubit Forms 先要求完整 qubit/resonator 綁定。缺 readout slot 時從 group resonators 產生清單，每個 resonator 一個槽位。
Group tones 的 freq 取捕捉的 resonator.freq，label 初值為 resonator 名稱。缺 slot 時，gen_ch 取 `$mux.wiring.gen_ch`，第 i 個 tone 的 ro_ch 取 `$mux.wiring.ro_ch[i]`，gain 填 0.1。gen_ch、mixer_freq、freq 與 ro_ch 使用 Expr 初值，ro_ch 保留 wiring list 下標來源。操作員仍須確認通道與振幅。
`mux_readout_initial` 未選 ringup 時，以 `source` 選擇 captured readout 的 Slot 或 `readout/mux:blank` Template。
有 captured readout 時使用 library 完整 tones 與 scalar 設定，不讀取未使用 Template 的來源。
缺 slot 時才採用 Template 的 scalar 初值、group tones 與 group wiring，並合併 Template 自有的 seed metadata。
Blank 的 mixer_freq 從 `$mux.mixer_freq` 取初值，缺失或 null 時留空必填，不依賴 tone 頻率或 kappa。
length、ro_length 與 trig_offset 保持必填且未填，不猜時長或以 0 代替 trigger timing。
未選 wait_for_ringup 時，即使 group 有 time_of_fly 也不推導 timing。
`mux/onetone`、`mux/onetone_flux_local` 與 `mux/onetone_flux_global` 以 `wait_for_ringup=True` 選擇副本加 group tones，並啟用 timing 初值。
有 captured readout 時，helper 從固定 capture 取完整 group 已設成員的最小 kappa，在來源 trig_offset 上加五倍 ringup 等待。
`post_delay` 取原值與同一個等待時間的較大值。此路徑忽略缺 leaf 或 null 的 kappa。全未設時不加等待，trig_offset 與 `post_delay` 保留來源值。
Pulse 至少涵蓋 ADC 窗口，原 ro_length 與較長的 pulse 保留。
Trigger 與 length 使用 min／max Expr。單一已設 kappa 直接引用該來源，全未設時加 0。
Slot-copy 與 blank 初值都從 `$mux.wiring.ro_ch[i]` 取得第 i 個 tone 的 ADC，不把 tone 位置當作 ADC channel。
Mux onetone 缺 slot 時，ro_length 固定填入 1.0 µs，不依賴 kappa 或 time_of_fly。
完整 group 的 kappa 都有效且 group 有頂層 time_of_fly，才推導 trigger 與 length。
trig_offset 取 `$mux.time_of_fly` 加 ringup，length 取 trig_offset + ro_length，不讀 resonator 的 pulse 路徑 TOF。
任一 kappa 或 group time_of_fly 缺值時，trig_offset／length 留空必填，mixer_freq 不受影響。
`post_delay` 用最小 κ 估五個光子衰減時間 `5 / (2π · κ)`。只要求所有 κ 齊全，不要求 group time_of_fly。缺 κ 時保留範本的 0 µs。
上述缺值情境仍填入 ro_length=1.0 µs。
已設的 frequency 須為有限數，time_of_fly 須為有限非負數，否則 Open 或 Run 頁的 Defaults 報錯。
候選未經裝置確認，capability 檢查仍在 Run 邊界。Fine 的 Readout FieldMeta.description 逐項列來源。`mux_readout_seed_metadata(initial)` 依實際 Slot／Template overrides 產生 canonical 逐位置 metadata。缺來源時採用的初值 metadata 由 Template 持有；ringup caller 以 `Form(...).with_seed_metadata(...)` 加入 detached copy 的來源公式。`seed_metadata` 供 readout 與 flux 表單共用，只把固定常數 fallback（如 gain 0.1、ADC window 1.0 µs、掃描點數）標為 uncalibrated，description 寫明「未校準的起始值，來源：固定常數」。Mixer、推導 timing 與 frequency／flux endpoints 寫明 capture 來源，不宣稱 measured，也不標 uncalibrated。Ref-only slot 不標記，未改寫的 captured 欄位保持未知。
每個已設成員的 kappa 都須為有限正數，否則 Open 或 Run 頁的 Defaults 報錯。其他 mux Forms 沿用來源 timing。
Onetone 的 Open／Defaults 產生 detached、可編輯的初值，cfg 輸出保留操作員之後的編輯。
READOUT_ELEMENTS 使用公開 FixedElements 的無 participants 固定槽位模式，只拒絕增刪，所有 tone 欄位仍可編輯。
Label 不是 identity。這些初值不保證硬體安全，操作員仍須核對接線。缺少必要欄位仍擋 Run。
每個 Form 使用公開 `FixedElements`、native readonly／element_label metadata 與逐位置初值。
`captured_mux_participants(ctx, names)` 在 Open／Defaults 從同一固定 capture 的 alias owner 解析 `$participants`，包含清單內的 `$` 軟連結。Drive 與 flux Forms 以完整 `$mux.qubits` 排序，onetone 以完整 `$mux.resonators` 排序，把名稱轉成原始索引。缺列、未綁或空清單選全部原始索引。非空清單的未綁元素照常報錯，不 fallback。外群名稱保留為 participants 的普通 invalid draft，讓操作員看到原名稱並改成合法索引；一般整數驗證阻擋 cfg。Alias 改動不影響現有輸入。要重新帶入初值，在 Run 頁按 Defaults 或開新 tab。MuxGroup 不保存 participants，recipe 只收索引。省略 participants 以 KEEP 保留捕捉的選取；明填 null 原樣交 owner，不代表保留。
所有元素共用宣告，不把逐位置 lock 套成共同限制。Participants 是完整 tones 的原始索引清單。Open／Defaults 先選定 participants，再由 `mux_tone_initials` 保留參與 tone 的 drive、Echo pi_pulse 與逐 tone sweep 初值，其餘填 None。欄位仍可編輯。一般 participants 編輯不呼叫初始化，移出的 tone 保值，新加入且仍為 None 的值由 native cfg 顯示「填入 …」錯誤。Readout 身分與 local flux_dev 全 tone 必填。GE 的可選 init_pulse 保持既有驗證，不列入 active 必填集合。
Recovery 採完整名稱清單中最大的五倍 T1；沿用既有 missing／invalid 政策，不重讀來源。
Rabi pulse 初值與 T1 尺度 helper 可用明確 qubit 名稱，單 qubit caller 仍預設 `$qubit`。

`mux_save_names.py` 提供 mux adapter 的存檔 callback。GUI 以 `replace(core.AXES_SPEC, save_stem=...)` 建自己的 spec，不改 core 原宣告。
`mux_save_stem` 從 cfg.participants 依原索引順序取 cfg.tones[].name，以 `+` 連接 qubits，接在 dotted adapter path 與完整 run_id 之間。
Readout-only onetone 的 `mux_readout_save_stem` 改取 cfg.readout.tones[].label，列 resonators，不捏造 qubit 名。
缺 cfg 或名字時，兩者都回預設 roles 命名。不讀目前 group、Form 或 live context。

`mux_results.py` 集中七個 mux qubit adapters 的固定來源身分核對與共用 JSON consumer 型別。目的地只來自同次 Run／Load capture；缺 capture 不產生 proposal。來源 cfg 有完整名稱時，必須與捕捉的完整 qubits 相同。分析結果的 `names` 只取來源 cfg，缺 cfg 時保留 None，不讀目前 Form 或 library。
分析結果保留原生 `outcomes`、`index` 與失敗的 `reason`，不建立 position/name/element 投影。
Recipe 從 `names[index]` 取得捕捉名稱，再建立自己的報告身分。Writeback 候選仍使用 `ElementIdentity`，原始位置不由 row offset 推測。
框架統一將分析回傳物件轉成 JSON。實驗端不另寫 summary 方法，也不改數值、fit 或 proposal eligibility。
Recipe 的 `analyze(result=...)` 引用 JSON-shaped BaseModel，陣列欄位用 list，非有限估計用 nullable 欄位。
`mux_results.py` 提供原始 index、失敗、共用 coherence 與 flux picker consumer；其他實驗的 `gui.py` 提供其 JSON consumer。
品質欄位直接使用 fitting owner 的 `FitQuality`，coherence sampling 使用 owner 的 `FringeSamplingQuality`，診斷路徑保留原生值。

Concrete adapters 依賴本 package 與 framework contracts，`zcu_lab.definitions` 組合 adapters。
本 package 不 import concrete adapter 或 `zcu_lab.definitions`，也不宣告 experiment order。只屬於
單一實驗的初值政策留在其 `form.py`，其他 domain policy 留在 authoritative file；同一小群組共用但不具全域意義的
helper 留在群組內 `_shared.py`。

表單形狀與初值由各實驗的 `form.py` 定義，共用生成器位於 `zcu_tools.gui.form_adapter`。
組合根將預設的 `zcu_lab.templates.TEMPLATES` 注入 Registry，Library 新建選單與 Form 展開都讀 `registry.templates`。
`register_all` 將這份 catalog 綁給 chain_length 與 rpi_length 的 factory。框架仍呼叫 `make_form(ctx)`。

`record_frame.captured_qubit_flux` 從固定 Run／Start parameter capture 複製具名 qubit 的 flux 區塊。
GUI record writers 與 workflow Plan 接線共用這個查詢。缺 capture 或非 qubit 會報錯，不以未校準形狀代替。尚未校準的 qubit 回傳 `{offset: null, period: {}}`。
`support.flux.qubit_flux_frame` 只複製校準。Record writers 用 `record_flux_frame(flux, snapshot)` 將固定 frame 與同次 Run snapshot 配對。
Frame 中有 period 但 snapshot 缺值的儀器不貢獻，period 保留。明寫無效或 bool 值時，在 proposal 產生處以 `ValueError` 指名 device。
未校準 frame 合法，整個 snapshot 缺席時保留各 writer 原有政策。這些 helper 不讀目前 point、parameter documents 或裝置。
`support.flux.snapshot_numeric_values(snapshot, names)` 集中 numeric 非 bool 的機械提取，picker 與 writeback caller 仍決定目標及 contributors。

`mux_bindings` 擁有固定 DocumentSetCapture 的 qubit／resonator 對應驗證。
Onetone 的缺 qubits bring-up 政策與 qubit 實驗的完整綁定要求分開，兩者不讀 live 來源。
Group model 仍擁有長度與重複 qubit 的結構規則。

`ctx_helpers.t1_initial_time` 集中 T1 衍生初值的選源。它從固定 capture 讀普通 T1，tone 掃描先讀歷史 tone T1，只有缺值才下探普通 T1。無 capture 或所有候選 leaf 缺失／null 時使用 30 µs 時間尺度；已存無效值回 None，讓衍生必填欄位留空。來源與 alias／path 錯誤仍傳遞，不寫回校準。各 Form 明確指定等待或掃描所需倍率，自然等待不使用 tone T1。

`ctx_helpers.source(ctx, path, template)` 依固定 capture 的 `ctx.has(path)` 回傳 ref-only `Slot(path)` 或原樣的 Template。
Template 持有自己的 set 與 seed metadata。
路徑語法與來源故障由 `ctx.has` 傳出，family 不相容由 Form 報錯。

`readout_initial_values.pulse_readout_length_margin(ctx, readout, templates=...)` 從選定的 readout 取 `waveform.length − ro_length`，單位為 µs。
Slot 讀固定 capture。Template 從傳入的 catalog 讀取初值，優先使用 `Template.set` 的覆寫，不另讀預設 catalog。未知的範本 ID 報錯。任一長度無法解析時，必填欄位留空。
Form 在覆寫模組內的掃描欄位前取得差值及診斷 metadata，不寫回模組。
只有實際填入的固定範本差值標為 uncalibrated；捕捉的差值與空白欄位不標記校準狀態。

`rabi_initial_values.len_rabi_length_stop` 只推導四個 Length Rabi Forms 的掃描上限。
無 capture、缺失或 null x180、arb waveform 時上限為 1 µs。
Scalar waveform 的有效 pi_len 給出四倍上限的 Expr，已存但無效的 pi_len 則留空。
它只讀固定 capture 中的 validated Spec，跟隨 waveform key，但不 materialize、不讀 asset、不寫回校準。
原始來源在 owner 驗證前被拒絕或轉型的值，不屬於此 typed capture 的可觀察輸入。
各 Form 用 `source` 選擇 x180 或 gain=1 的 qub_probe Template。
`qub_probe_gain_seed_metadata(path)` 為 Template gain 提供 uncalibrated 提示，path 包含各 Form 的 module wrapper 與 mux 原始 tone index。
Singleshot 與 mux 對選出的節點共用一次 `replace(node, set=...)`，隱藏由 Run 取代的 waveform.length。

`rabi_initial_values.amp_rabi_initial_pulse` 為兩種 Amplitude Rabi 選擇相同的 pulse 來源與長度。
x180 為 arb waveform 時保留原來源 Slot、形狀與 data，不複製、不覆寫 length，也不讀 asset；要調長度須先換 waveform。
有持久 scalar length 的 x180 才透過 Slot(copy=True).set 複製捕捉來源，以 Expr 覆寫 waveform.length=1.5*pi_len*pi_gain（µs）。
Amp Rabi gain 的起點維持 −0.3。
Singleshot population joint fit 的終點是 min(1.0, 4.0*pi_gain)。
Twotone 與 mux IQ fit 的終點是 min(1.0, 1.2*pi_gain)。
各 Form 保留 endpoint Expr 與 pi_gain 來源，缺來源時留空。
pi_len 須為有限正數，pi_gain 須為有限數且在 (0, 1]。無效來源讓必填長度留空。
來源 gain 若為 NaN 或 ±Inf，額外設 gain=None，避免非有限數留在 JSON input。兩個必填欄位都補齊才可提交。
有限的無效 gain 保留原值。沒有 x180 時使用 qub_probe Template，明確設定 gain=1 與 length=1 µs。
Nested waveform key 的複製由 Form adapter 負責。來源與其他欄位不變，不寫回校準。

## Mux 綁定驗證

`mux_bindings.require_mux_group(parameters)` 要求固定 capture 中有 scalar alias `mux`，且指向 `group/mux` 元件。
Mux readout 初值與 `require_mux_qubits` 共用此查詢。缺 capture、alias 未綁或 target 非 group 時，錯誤指出需要 `group/mux` 與 alias `mux`。
此要求不改變下列可選 qubit 配對驗證的 bring-up 政策。

`mux_bindings.validate_mux_bindings(parameters: DocumentSetCapture | None) -> None`
集中 onetone 與 mux qubit Forms 的跨 component 驗證。
它只讀借用的固定 capture，不刷新來源、不讀 live 檔案或裝置，也不 materialize library assets。
有 qubits 時，它驗證完整有序清單的 component 存在、kind 與逐項 qubit.resonator 對應。
錯誤保留欄位、原始 index 及實際值。`require_mux_group` 與 `validate_mux_bindings` 經 `DocumentSetCapture.component()` 完整投影指定 group，執行 MuxGroup 的名稱、等長與重複 qubit 檢查。Kind 與 resonator 關係讀取只要求對應 leaf，不預驗其他元件。

None、未綁 mux、不存在或非 MuxGroup 的 target、沒有 qubits 都不增加 bring-up 門檻。
其他 alias 錯誤與來源故障照常傳遞。Mux qubit caller 自行要求完整 tone 數對齊與 active drive。
共用函式不選 tone、不猜角色、不寫回。Two-qubit 與 heralded 表單的 [`captured_qubits`](paired_qubits.py) 呼叫 `require_mux_qubits` 驗證完整有序綁定，再定位兩個 alias 並核對已綁 readout 的類別與 tone 數。不限制 qubit 的物理子種類或 coupler 的種類。

在 concrete `form.py` 使用下列 import，並在自己的 `make_form(ctx)` 建立 Form 前呼叫。
`MuxCfg` 是該 caller 的既有 core cfg；範例省略 caller 自己的綁定要求與 tree 內容。

```python
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.mux_bindings import validate_mux_bindings

from .core import MuxCfg


def make_form(ctx: FormContext) -> Form[MuxCfg]:
    validate_mux_bindings(ctx.parameters)
    # Enforce this caller's required bindings here.
    return Form(MuxCfg, tree={})
```

## Flux form defaults

`flux_defaults.qubit_flux_initial_values` 供 onetone、twotone 與 MIST flux_dep 使用。
它經 Form 的 `initial_values` 接縫讀固定 FormEnv，預設 device 保持 qubit.flux_dev。
`captured_flux_seed` 從這次 Form 的 device 選項取得 selected device。
名稱規則委派共用 owner，實際 half／integer 由 `support.flux` 經 `device_value_at_flux` 投影。
其他 contributor 的值與 selected device 單位只取 detached DC device info，不查 parameter documents 或 live driver。
缺席儀器不貢獻，period 保留；明寫無效值仍報錯。
缺 flux_dev、offset 或 selected period 時，對應必填欄位留空，不猜數字。
Onetone／twotone 將實際 integer→half 範圍向兩側各擴 10%，MIST 不擴。
各 mux flux Form 自行宣告欄位與初值。Local 線逐 Q 使用同一路徑，global 線以 `mux_flux_forms.global_flux_interval` 合併各 Q 在 $mux.flux_dev 的實際區間。
Local devices 必須使用同一 native unit，不做單位換算。
Mux picker 初線也讀各 Q 的新 flux 區塊，以 Run snapshot 的 contributors 算實際 half／integer。
Recipes 的 flux_* inputs、reports 與 picker updates 是獨立 API，不是 component 舊欄位。

## Fluxdep writeback

`writeback_helpers.fluxdep_writeback_items` 組裝 onetone、twotone 與 mux local／global 的校準 proposals。
它分開提出 `<qubit>.flux.period.<device>` 與預設勾選的 `<qubit>.flux.offset`，保留其他儀器的 period。
Frame 來自 Analyze 時的 Run ctx.parameters。Bias 由 `RunMetadataContent(req.run_result.metadata).device_snapshot` 讀取，只驗這個欄位。
新的 period 大小配 stored 方向，首次校準使用正方向。
Offset 以本次擬合 half 對應 flux 0.5，扣除其他有 period 且 snapshot 有值的儀器貢獻。
被掃儀器的擬合 half 取代其 Run-start 值，只計入一次。
Note 列出每台其他儀器的名稱、Run-start 值、原生單位與 value／period 貢獻，包含值為 0 者。
沒有其他儀器時 note 為 None。缺值不貢獻，也不列入 note；明寫無效值仍報錯。
同 Run 同步掃描其他線不阻擋 proposal。
缺 Run snapshot 不能換算，不以 live device 補值。Snapshot 只代表全部已連線裝置，不代表完整 parameter documents。

同次 ordinary RecordWriteback 的 `device` 是實際被掃名稱，`half`、`integer` 與正的 `period` 是原始擬合值，使用該 device 的 native unit。
`devices` 保存完整 Run snapshot，包含非 contributing RF 與 DC 裝置。
`flux_frame` 是 Run capture 的原 `{offset, period}` 校準，未校準形狀也原樣保存，不混入本次結果。
`run` 保存來源 run_id 與 experiment。Append owner 補 provenance 與 component 信封。
Point proposal 保存新的 period 與 offset，record 不重複保存它們。接受時不讀目前 point、alias 或儀器。

## CZ gate

[`cz_gate.captured_cz_gate`](cz_gate.py) 用固定 capture 核對 gate 的元件名與
`captured_qubits` 回傳的位置，再以 `$coupler.module.cz` 初始化 Gate。缺 slot 時，
預設留空必填的 Gate；選 `cosine_fallback=True` 的表單以固定 qubit 名稱和接線初始化
inline cosine gate，gain、NQZ 和時長留空。這條路徑也允許 spectroscopy 不綁 coupler。
Run 掃共同載波的表單設定 `hide_swept_frequency=True`，隱藏兩支 inline pulse 的載波欄位，
不改 library 引用值。

[`cz_gate.cz_gate_writeback_items`](cz_gate.py) 從來源 Run 的 native gate 產生
`$coupler.gates.cz` 與 `$coupler.module.cz` 兩行提案。只替換 caller 指定的欄位，
以 inline 保存本次 Run 的兩支 pulse。`arb_waveform` 可把兩支 pulse 的波形一併換成同一筆
arb 資產引用；caller 另提案發布資產。兩行沿用 caller 傳入的 `selected` 和 `note`。
Helper 不重新讀取 slot 或來源 pulse，也不執行 Apply。

## 其他 measure helpers

`singleshot_shared.py` 從固定 Run DocumentSetCapture 讀取 chi/kappa 與可選 scalar 分析校準。
缺 capture 明示失敗；可選 leaf 缺少或 null 時交給 core 的既有預設。
分類與 confusion matrix 只讀 saved readout cfg，不讀 point 校準。
`singleshot_rabi.rabi_calibration_writeback` 將兩種 Rabi 的有效聯合 fit 交給中立 builder，
對捕捉的 resonator readout slot 提出完整 classifier replacement。它保留 library child keys，
不 Apply，也不從 live point 補缺 cfg／capture。

`ctx_helpers.flux_pick_initial_points` 供 scalar onetone／twotone picker 使用。它以實際 cfg.flux_dev、Run capture 的新 flux 區塊與 Run snapshot 算初線，不讀舊 component scalar，也不取目前 live 值。缺 selected 校準才留 picker 預設，無效 contributor 直接報名失敗。

Measure flux picker 的 plugin、frontend 與結果 carrier 位於 `zcu_tools.gui.app.measure`。Adapter 從固定 Run capture 讀初始參數，交 FluxPickInputs 與普通數值。Lib 不讀具體 Result 或 ctx_helpers。兩個 adapter 保留各自的 magnitude-only 政策，共用原有 kernel／plugin。

各 mux flux 實驗的 `gui.py` 擁有自己的 `MuxFluxPickParams`、plugin 與 writeback 接線，以原始 `tone` index 選 participant，不把 acquisition row 重編號。
`flux_half`／`flux_int` 是可選的有限 native DC 初線值，每個 None 各自沿用該 tone 的 Run capture，缺校準才用 shared picker 初值。
Recipe 經同一個 Analyze operation 的 typed updates 傳入，不更改 capture 或其他 tone。
Picker done 保留原始 tone／Q 身分並產生該 Q 的 writeback proposal，不直接接受寫回。
`mux_results.MuxFluxPickSummary` 擁有該原始 tone／Q 與 native DC half／integer／period 結果。
四個 flux recipes 直接引用此 JSON consumer。框架從 `MuxFluxPickResult` 的原生欄位轉換，helper 不再建立 summary 投影。

package facade 只 re-export concrete adapters 實際共用的 authoring vocabulary。單一 adapter 的
range recipe 與 writeback policy 不經 facade 轉送。共用 readout writeback helper 依 caller 傳入的
target、description、field updates 與 role 建立 proposal，保留既有 DPM 校準政策。

Reset Form 從 Open／Defaults 的固定 capture 讀 qubit ext 初值。Expr 與 Range 的求值及驗證由 Form owner 處理。
SingleToneFreq、DualTonePower 與 BathPhase 各自擁有 finisher。它們直接 materialize 該 Run
的完整 tested_reset，只換本次分析欄位，不重讀 ext 或方案 slot。三個 length adapter
不擬合參數，返回空 proposal collection。框架與本 support package 不檢查 reset 校準是否齊全。

`require_mux_qubits(parameters, tone_count)` 是 qubit caller 的嚴格 admission：要求 capture、MuxGroup 及完整 qubits，呼叫公開 validate 契約，再比對完整 numeric tone 數。回傳完整有序 qubit 名稱，不投影 active subset。
