**讀者：** lab-author、framework-dev、agent。查閱 v2 實驗的 cfg、資料形狀、來源選擇、執行與保存契約。

寫或改實驗時，先從 [experiment-style.md](experiment-style.md) 選使用者範本。

# v2 experiment authoring

本頁是契約參考。操作教學見 [tutorial](../tutorial/README.md)，GUI adapter 見 [measure authoring](measure-authoring.md)。
`zcu_lab/v2/` 擁有使用 program/v2 的具體實驗，各 leaf 的 `core.py` 擁有 cfg、Result、run 與分析政策。
共同介面、RunRecord、保存映射與 cfg 組裝由 [experiment README](../../lib/zcu_tools/experiment/README.md) 定義。
GUI adapter 提出持久 ModuleSpec，由共用 Form 編輯，再交 Library owner 保存。
Core 接收執行用 typed cfg，與 GUI 表單、draft 分離。跨宿主契約見 ADR-0065、ADR-0008。

## 讓使用者只看一個檔案就能理解實驗

### 1. 在 core 直接寫出 pulse 序列與分析政策

序列與局部寫法依 [風格指南](experiment-style.md#2-照範本的形狀寫-corepy)。
Experiment core 擁有 run、analyze、逐 tone 計算、失敗隔離與分析結果型別。
GUI 擁有來源、route prior、writeback 與 operator guide，為 writeback 做的有限值檢查與摘要整理也留在 GUI。
共用 helper 限於驗證、整形、平均或明確參數化的數值工具。各實驗在本地決定序列與分析政策。
擬合 helper 接明確的 skip、數值 phase 或代表自由擬合的 None，政策選擇留在 caller。
各實驗的 analyze 以自己的 Result 呼叫共用數值工具，分析圖也在本地完成。

Mux 平行 drives 同時起跑，readout 等最長 branch 結束，短 pulse 保留自己的結束時間。
Echo core 明示跳過第 1 點，Ramsey core 依資料選固定 0°／180° phase。
壽命模型的跨次比較屬於 workflow，mux T1／T2echo core 只計算本次選定的模型。
Mux onetone 以 `Options.edelay_seeds` 接每 tone 種子。
Adapter 決定手動值、capture prior 與全域搜尋的優先序，記錄來源並決定 writeback。

### 2. 在 recipe 函式本體寫出操作流程

Recipe 主體依序開 tab、選 module、逐欄 set、套 overrides、check_ready、Run、Analyze，再詢問 writeback。
來源選擇與掃描端點留在主體，helper 只共用數字呈現、逐 Q 分析 updates 等機械對應。
接受答案後才呼叫 `tab.accept_writeback(decision.selections)`。
Analyze 的 fitting 等例外交作者決定是否捕捉，未捕捉就使 recipe failed。
每次 Analyze 後先檢查 `analysis.result`，子層取消可能回 `result=None, status="failed"`。
此時回報 `analysis.reason` 並結束相依流程，跳過 Ask、接受 writeback 與相依 Post。此分支只處理取消。

`await tab.run()` 返回後，用 `with tab.save_on_exit():` 包住分析、寫回與報告。離開區塊時同步保存這次 Run。
根取消使下一個 await raise 普通 `ScriptCancelled`，進行中的 Run 先 drain 並保留 facts。
若根取消發生在 Run await，已取得的資料留在 tab，交由 agent 決定是否另存。
Inputs 繼承 RecipeInputs，框架只作 pydantic 驗證，recipe inputs 沒有 Form。
可省略欄位用 KEEP，null 原樣交 owner。讀寫都用 dotted string。
明填 scalar 前直接 command `to_inline`，保留 waveform family；已 inline 時保留原值。
宣告、Analyze 例外與取消契約見 [recipe 教學](../tutorial/04-recipe.md)。

### 3. Docstring 說明量測、序列與結果

Docstring 的篇幅與範本見 [風格指南](experiment-style.md#3-寫法判斷)。
Module 與公開函式交代量測、序列、輸入、結果的單位與 shape，以及必要的失敗條件。
Run 回傳量測資料，擬合值歸 analyze。
Leaf 的 `guide.md` 依 [Gd1–Gd3](figure-style.md#operator-guide) 寫量什麼、序列、物理意義、關鍵參數、怎麼讀圖與下一步。先核對必留項及其他介面是否已提供等價資訊。通用 GUI 操作連到 [操作員共用流程](operator-workflow.md)，實驗專屬的校準與 Run 前檢查留在 guide。
必要的 lifecycle、rollback 與 caller 責任用一句說明並連到框架契約。

### 4. 用註解與空行分開階段

準備、序列、取數與平均的分段依 [風格指南](experiment-style.md#3-寫法判斷)。
Recipe 同樣按設定、量測、分析與 writeback 問答分段。
註解說明動作與原因，語言依 [CLAUDE.md](../../CLAUDE.md#先判定角色)。

## 寫法慣例

本節定義演算法、cfg、存檔軸、分析摘要與來源契約。選範本與 core 結構見 [風格指南](experiment-style.md)。

所有實驗都採用已知的演算法；需要小幅調整時，說明改了什麼與為什麼。除非使用者另有要求，不自行設計缺乏理論依據的做法。使用者 2026-12-07 裁定，適用所有實驗，長期有效。

### Cfg 名稱、順序與取數欄位

連續物理量的線性掃描用 `SweepCfg`；只需指定端點、不含點數的範圍用 [`RangeCfg`](../../lib/zcu_tools/program/v2/sweep.py)；離散整數序列用 `list[int]`。
連續物理量的等比掃描用同檔的 `LogSweepCfg`，以 `cfg.<欄位>.values()` 取點，`FieldMeta.label` 以「(log)」結尾，例如 `Readout length (log)`。
`SweepCfg` 帶固定的 `step`，描述不了等比的點，也會讓表單出現 Step 與 Center / Span。使用者 2026-12-24 裁定，適用所有實驗，長期有效。
整數是否可為零、是否須唯一，由各實驗的需求決定。
Cfg 掃描欄位用被掃量的單數名，如 `delay`、`gain`、`freq`、`depth`，硬體與 host 掃描都適用。
Result 用複數名，如 `delays`、`gains`、`freqs`、`depths`；沒有自然複數時用 `_values`。
`declare_sweep`／`add_sweep` 名稱與 cfg 掃描欄位相同。
只有單一計數 N、由它推導 0 到 N 的軸時，cfg 用 `n_<軸名>`，軸與 loop 用該量的名字。
此軸包含 0 與 N，共 N+1 點，`add_loop` 與 Result 使用相同軸名。

單數命名的例子見 [Two-qubit cfg 掃描欄位](two_qubit/README.md#cfg-掃描欄位)。

新實驗的軸 label 沿用同一個字，如 `Delay`。既有存檔 label／unit 保持不變以便載入舊檔。
Module 名稱等於提供設定的 cfg 欄位名，例如 `Pulse("qub_pulse", cfg.qub_pulse)`。
欄位名寫角色，如 `stark_tone`、`probe`，角色對稱時才用 `gain1`／`gain2`。
持久 cfg 改名或移除欄位時，依 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本) 提升 `cfg_schema_version` 的 major，並記錄舊檔的讀取方式。

Cfg 依序放播放順序的 modules、外到內的掃描量、取樣方式、取數欄位。
Form 預設按 cfg 宣告順序顯示，adapter 有獨立輸入型別時按該型別排序。
只有需調整頂層欄位時才設 `field_order`，並在原地註明原因。
指定欄位按 tuple 順序前移，其餘保留相對順序，nested model 維持原樣。
`tree` 的寫入順序與畫面排序無關。未知或重複欄位在 Form 建構時 raise ValueError。
持久 Spec 的 Form 只接受空 `field_order`。
GUI 作者依 [表單設計與預演](measure-authoring.md#表單設計與預演) 核對實際順序。
選擇 `Slot` 初值時，依 [ADR-0073〈表單預設引用 library，只在改了 Run 不覆寫的欄位時複製〉](../../docs/adr/0073-measure-form-derivation.md#表單預設引用-library只在改了-run-不覆寫的欄位時複製) 判斷是否保留 library 引用。

時間掃描需選取樣方式時用 `sampling: Literal["linear", "decay"]`。
Linear 是線性格點，decay 將同一時間窗的點集中在衰減段，這類時間掃描只接受這兩種模式。
各實驗保留原取樣預設，既有 `uniform` 欄位遷移時改名。
取數欄位在每個 cfg 最後完整宣告，保持欄位可見。
平均類建議提供 `reps`、`rounds`、`relax_delay`，有 SNR 定義才加 `earlystop_snr`。
這是建議，缺少其中一項本身不阻擋 review。預設值與欄位 description 依 [風格指南](experiment-style.md#3-寫法判斷)。
`acquire_retry` 只開放超長掃描 `twotone/flux_dep` 與 `singleshot/t1_tone_sweep`。
Workflow 從自己的 settings 傳 retry 給取數 helper，core cfg 不承接 workflow retry。

Readout 用實驗接受的最窄型別：pulse 用 `PulseReadout.Cfg`，mux 用 `MuxReadout.Cfg`，兩者都支援才用 `Readout.Cfg`。
其他 module 同樣用自己的 `.Cfg`。宣告順序參考 [`AmpRabiCfg`](twotone/rabi/amp_rabi/core.py)。
Module 建構子的 keyword 覆寫產生有效 cfg，caller cfg 保持不變，None 表示沿用原值。
Pulse 支援 freq、gain、phase、length；PulseReadout 支援 freq、gain、length、ro_length。
Reset 參數見 [module 建構參數表](../../lib/zcu_tools/program/v2/modules/README.md#constructor-overrides)。
Waveform 的 length sweep 限制仍適用，MuxReadout 不接受覆寫。
`ro_length=TableParam(...)` 在 PulseReadout 建構時 raise NotImplementedError。
線性 ADC window sweep 保留 QICK 編譯限制。`set_param` 會修改接收呼叫的 cfg，只對自己持有的副本使用。

### v2 cfg 組合慣例

Cfg 從 `zcu_tools.cfg_model` import `ConfigBase`，modules 與掃描欄位平鋪在頂層。
Module 保留 selector 與子表單，線性掃描、等比掃描與範圍各保留 `SweepCfg`、`LogSweepCfg` 與 `RangeCfg` 子表單，FieldMeta 提供 label、unit 等提示。
Pulse Advanced group 保留 NQZ、Phase、Pre-delay、Post-delay、Mixer freq 的既有摺疊。
Tone lists 保留逐元素結構。只宣告實驗會使用的取數欄位。
實驗 cfg 不宣告 `initial_delay`，共用 cfg 與 workflow 的輸入也不代傳。Notebook 建構 cfg 時省略這個 key，新版 cfg 會拒絕它。首發等待見[下方 builder 用法](#builder-與-module-的生命週期)。
平鋪 cfg 使用 `cfg_schema_version="3.0"`，後續契約變更依各實驗提升版本。
Native 4 的資料有效但 cfg major 不相容時，Load 保留 Result 與 metadata，回 `record.cfg=None` 與 `cfg_issue`，不轉換舊巢狀 cfg。
Core 按需 import 實際使用的 module、掃描或範圍型別與硬體指令。
父層型別與執行前組裝見 [父層 README](../../lib/zcu_tools/experiment/README.md#cfg-與父層支援)。

### 存檔軸用關鍵字，固定座標不塞進 Result

在 Exp 的 `RUN_SPEC` 指定 tag、cfg 和 Result 型別。在 Result 用 [`DataMeta` 宣告具名陣列](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)。`dims` 按 NumPy 順序列出維度，時間和頻率在記憶體用 µs 和 MHz，存檔預設換成 s 和 Hz。二維掃描見 [FreqGainResult](twotone/ro_optimize/freq_gain/core.py)。
Run 才確定的值也屬於 Result。例如 [T2Echo](twotone/time_domain/t2echo/core.py) 用零維陣列保存實際 detune。固定索引用 `Dim`，從 0 起的純索引用維度名稱字串，都不另寫座標。Labber 預設補上從 0 起的索引軸；要用實際相位等其他數值時，在 `labber_builder` 產生，例如 [Bath FreqGain](twotone/reset/bath/freq_gain/core.py)。[Single-shot T1](singleshot/t1/core.py) 用 `Dim("Initial State", size=2)` 保留兩種準備。[雙 qubit 聯合計數](two_qubit/README.md#固定步數的檢查)用 `labels` 指定步數與順序。

直接建構不驗證。需要立即確認時呼叫 `result.validate()`。[基類存讀](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)會自動呼叫。只有額外規則才覆寫 `validate()`，先呼叫 `super().validate()`。不要在 `__post_init__` 檢查，也不要重寫存讀方法。

陣列名、維度名、順序與單位都是檔案契約，不是圖上的標籤。Labber 另選通道或從 Result 推導，見[匯出規則](../../lib/zcu_tools/experiment/README.md#讀寫明確路徑)。實驗只讀寫 Native major 4。舊格式的宣告和讀取都放在[離線遷移工具](../../migrations/README.md#資料狀態--工具--結果)。依 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本) 分別判斷結果和 cfg 是否相容。

[round_zcu.py](../../lib/zcu_tools/experiment/v2/utils/round_zcu.py) 的 `sweep2array` 展開量化座標。

### 分析選項自行驗證，fit 結果用屬性讀取

分析選項用 pydantic dataclass 的欄位限制驗證，GUI 沿用此驗證。
負 skip 在建構時拒絕，GUI 顯示表單錯誤，remote 回 `INVALID_PARAMS`。
實例見 [`AmpRabiAnalyzeOptions`](twotone/rabi/amp_rabi/core.py)；新增檢查的授權依 [風格指南](experiment-style.md#3-寫法判斷)。
`fit_decay`、`fit_dual_decay`、`fit_rabi`、`fit_decay_fringe` 回傳具名結果。
新程式碼讀屬性，tuple 解構僅保留既有 caller。`fit_decay` 的時間與誤差沿用輸入時間單位。
輸入 delays 與 real_signals 是同長一維 float64 陣列，delays 非負。
讀屬性的範本見 [`AmpRabiExp.analyze`](twotone/rabi/amp_rabi/core.py)。

### Analysis 回傳值只放摘要

Analysis 大小最多 O(log N)，N 是掃描點數或 shot 數。
回傳擬合結果、純量、固定小值，或每 tone／qubit 一筆的結果。
隨 N 成長的陣列留在 analyze 畫圖，只發布圖時回 None。
GUI 在 primary、post-analysis 發布前使用 [Measure 的共用摘要轉換](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)，存檔與 RPC 也沿用此轉換。
任一 ndarray、list、tuple 攤平後超過 64 元素會 raise ValueError，GUI 顯示該次分析錯誤。
訊息包含欄位路徑、元素數、上限與不能隨掃描大小成長的規則。
64 是檢查上限，較短的 O(N) 陣列仍違反摘要契約。

### 來源選擇與分類 read axis

在 `make_form(ctx)` 用 `source(ctx, path, template)` 選來源，path 可為 module slot 或 library key，支援 `$alias`。
Helper 查固定 capture 的 `ctx.has(path)`，存在時回保持 reference 的 Slot，既不 copy 也不附加 set。
缺 capture、key、未設定或懸空 slot、缺或未綁 alias 都回 False，source 原樣回 Template，保留 set 與 seed_metadata。
路徑語法、其他 alias 解析錯誤與來源故障直接傳出。
來源可解析但 family 不相容時，由 Form 報錯，不能退回 Template 掩蓋錯誤。
Metadata 寫在 Template，只有採用它時 Form 才合併 metadata。
Key 用 Form root-relative canonical path，同路徑以 `Form.with_seed_metadata` 顯式值優先。
只有 Slot、沒有 Template 時，缺來源的 required 欄位保持 Invalid；nullable 且預設 None 的欄位保持停用且有效。

兩分支共用 set 時，對選出的 node 做一次 `dataclasses.replace`，合併原 set。
Run 會覆寫 waveform.length 時，可在合併的 set 放 `"waveform.length": Hidden(0.0)`。
Slot 與 Template 都有 set，沿用 source 的三參數介面即可。
Slot.set 初值只套用到 copy，這項設定本身不把 reference 改成 copy。
來源 helper 契約見 [ctx_helpers.py](support/measure/ctx_helpers.py)。
單 tone 分類用 `Classify("readout")`，編譯後由 `product_sums(prog, [axis])` 解析 label，自動選 pulse 或單 tone mux。
多 tone mux 明寫原始 tone 序號，例如 `Classify("readout", tone=2)`，省略時錯誤列出可選 tones。

### 圖的建立、顯示與更新

建圖、預設樣式、show、owner-thread 更新與 finish／release 依 [plotting README](../../lib/zcu_tools/plotting/README.md)。
Live artists 與多面板格式依 [support README](support/README.md#即時圖工具)。
建立非均勻熱圖（`uniform=False`）時，用 [`live_heatmap`](support/live.py) 的 `cmap` 選色盤，例如 `live_heatmap(ax, uniform=False, cmap="viridis")`。
`cmap` 接受 Matplotlib 已註冊的色盤名稱，省略時用 `RdBu_r`。熱圖掛載到 axes 後就不能更換色盤。
實驗自行決定座標、labels 與圖名。show 前可填資料，show 後的修改也經 plot-thread callback。
設定座標軸、標題與標籤，或畫線、點與誤差條時，直接呼叫 Matplotlib，不包 helper。共用繪圖 helper 只收一致、常見又複雜的畫法，理由見 [ADR-0072〈實驗計算與 GUI 接線〉](../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)。
取數進度由 GUI progress bar 顯示。Live 圖不畫輪次、累積 shots、完成比例或階段序號，也不為這些計數建立 artist。
例如，拿掉副標題 `Averaging round 3 / 10`，保留 `One-tone spectrum` 和持續更新的曲線。
選 y 軸要畫的物理量時看 [R12：y 軸畫物理 observable](figure-style.md#r12y-軸畫物理-observable)，標示方式見[〈單位〉](figure-style.md#單位)。
一維建圖與 update 見 [`AmpRabiExp.run`](twotone/rabi/amp_rabi/core.py)，熱圖與最近兩條切線見 [PowerExp 的 live plot](twotone/power_dep/core.py)。

## 目錄佈局

Leaf 位置與附件見 [套件 README](README.md)。量測核心與 GUI 分離，import 邊界依 [風格指南](experiment-style.md#5-自查)。
跨實驗 singleshot 的數值 helpers 與 GE 畫圖工具放 `support/singleshot/`，reset fit 與 JPA optimizer 留在各自 leaf。
通用 runtime 與量化工具放框架。儀器角色 helper 位於 `support/device.py`，見 [device 操作](support/README.md#實驗角色與-device-操作)。

## 實驗特有的分析與保存

共同 RunRecord、explicit source 與具名圖契約見 [父層介面](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)。
Run 以 explicit RunContext 取得硬體與 devices，回純 Result，由 adapter 配 cfg／Result 成 RunRecord。
同步 analyze 接 source、typed options 與本次 Plots，數值直接回傳，圖發布到本次 Plots，跨次成功狀態由 record 表達。
有分析選項時以 `Experiment.Options` 引用既有 options 類別，GE 的 post-analysis 另有 `GE_Exp.PostOptions`。
類屬性保存型別而非共用 instance，欄位與預設由原 options 擁有。無選項時省略 Options，基底不要求它。
各 leaf core 定義輸入與結果型別，guide 說明如何用結果、writeback 改哪個值，以及適用的修正式。
Mux zip acquisition、participants、座標與 partial data 見 [mux README](mux/README.md#mux-qubit-numeric-cores)。
Readout power 的八分支 QND、native tag、指標與 gain 選擇見 [Power guide](twotone/ro_optimize/power/guide.md)。

### CKP 與 reset 診斷

[CKP 與 Rabi check](twotone/README.md#ckp-與-rabi-check)使用平均 IQ，[Singleshot Reset check](singleshot/README.md#reset-check)使用分類計數。

逐 shot 取數和擬合見 [Singleshot raw IQ 與分類](singleshot/README.md#singleshot-raw-iq-與分類)及[初態](singleshot/README.md#singleshot-initial-state)。

### 版本實驗的資料形狀

以下軸序與 `DataMeta.dims` 都按 NumPy 索引順序。
多個陣列的範例見 [Twotone 的 CPMG 與讀出搜尋](twotone/README.md#掃描軸與存檔變數)。共用 `Iteration` 維度的具名陣列見 [JPA Auto optimize](jpa/README.md#auto-optimize-存檔)。
單音偏壓掃描的軸序見 [One-tone FluxDep](onetone/README.md#fluxdep-存檔)。
舊 Labber Frequency MHz/Hz、Yoko flux 軸、ADC unit channel 由 [離線 migrations](../../migrations/README.md#legacy-resultdatabase--native-storage) 轉換。
Runtime／GUI 僅載入符合 spec 的 native 資料，legacy npz、sidecar 與 Labber 匯出不屬 native 格式。

Bath reset 的 tomography phase 位置見 [Twotone 掃描軸](twotone/README.md#掃描軸與存檔變數)。
CKP 和 GE 的準備順序都由 `Dim` 標籤指定。GE raw IQ shape 為 `(2, Nshot)`。
分類 counts 的類別是最內層軸。Singleshot t1、t1_tone、ac_stark 和 reset_check 依當次讀出的類別數存欄位，Native major 4 的 `Class counts.Readout class` 按順序列出標籤。MIST 和 t1_tone_sweep 仍固定存 g/e/other。

| 實驗 | counts shape | 其餘軸，外到內 |
| --- | --- | --- |
| MIST power／freq／pre_freq | `(Nsweep, 3)` | gain／frequency |
| MIST power_freq | `(Ngain, Nfreq, 3)` | gains、freqs |
| Singleshot ac_stark | `(Ngain, Nfreq, 類別數)` | gains、freqs |
| Singleshot reset_check | `(Ngain, 3, 類別數)` | gains、reset branch |
| Singleshot t1／t1_tone | `(Nt, 2, 類別數)` | lengths、initial_states |
| Singleshot t1_tone_sweep | `(Nx, 2, Nt, 3)` | xs、initial_states、lengths |

按類別數存欄位的實驗不讀缺少類別名稱的舊檔，也不提供轉換 adapter。
`cfg_schema_version` 只標記 cfg 契約，不當作 Result 資料版本。
`cfg_schema_version` 以各實驗的 persistence spec 為準：[AC Stark](singleshot/ac_stark/core.py)、MIST [Power](singleshot/mist/power/core.py)／[Freq](singleshot/mist/freq/core.py)／[PreFreq](singleshot/mist/pre_freq/core.py)／[FreqPower](singleshot/mist/power_freq/core.py)、[T1](singleshot/t1/core.py)、[固定 Tone T1](singleshot/t1_tone/core.py)、[Gain／Freq 共用的 `tone_sweep_run_spec`](singleshot/t1_tone_sweep/core.py)。
Homogeneous Result 保存單一 native data.h5，Labber 另匯出單一 .hdf5；離散狀態是 axis，不拆 sidecar variables。
Runtime 不載入 legacy artifact，也不重排舊 `(2, Nsweep)` population HDF5 或 multi-sidecar z 方向。
MIST 和 T1 的結果與圖見 [Singleshot](singleshot/README.md#mist-與-t1)。
格式細節見 [datafile README](../../lib/zcu_tools/datafile/README.md)。

## Timeline program 與 Schedule 取數

TimelineBuilder 記錄動作，build 產生並編譯 TimelineProgramV2；它不接 soc、不取數，也不是 context manager。
自訂 register 或 dmem 操作時寫 TimelineProgramV2 子類別，兩種 program 都可和 Schedule／step 一起交給 `run_acquire*`。
SimulationSoc 從 compiled stream 建 acquisition request，編譯與 IR timing analysis 可獨立執行。
離線取數需對應的 [simulation environment](../../lib/zcu_tools/program/v2/simulation/README.md)。
`delay_by_timeline` 按逐點 runtime 結尾推進 reference，shell 收尾 WAIT 用編譯期常數。
合法點的已知剩餘時間差大於零時 warning，超過 relax_delay 時 raise ValueError；未知差距只警告上界。
兩種 program 共用 [ADR-0083 收尾 WAIT 契約](../../docs/adr/0083-program-macros-and-timelines.md#收尾-wait-與-slack-護欄)。
Scheduled timing analysis 不驗證 CPU 等待或跨 shot 實機排程。

### Builder 與 module 的生命週期

一維序列與取數見 [`AmpRabiExp.run`](twotone/rabi/amp_rabi/core.py)，以 branch 比較 g/e 的二維掃描見 `twotone/ro_optimize/freq_gain/core.py` 的 `FreqGainExp.run`。
建 builder 時傳 `reps` 與 `relax_delay`，取數時另傳 `rounds`。
省略 `initial_delay` 時，Program 在第一發前等 1.0 µs。確定不需要首發等待的實驗，才在取數程式明填 `initial_delay=0.0`。
不要從 `relax_delay` 或其他 cfg 值推導首發等待。`relax_delay` 仍在每發後生效。外部儀器的 settle 與序列內的 delay 不變。
`add_sweep` 同時宣告 loop 並回 QickParam，獨立成行，loops 按宣告順序外到內。
`add_loop` 搭 LoadValue 用於整數 selector 或候選 pulse 選擇。
Emit、delay、timeline、repeat、branch 等方法沿用 [program API](../../lib/zcu_tools/program/v2/README.md#原生寫法與具名-timeline)，布林控制選項用 keyword。
Build 成功後 builder 凍結，再錄製或 build 都 raise ValueError。
平行序列先 fork、依作者順序 emit、再 join；join 只合併結尾，reference 保持原位。
TwoPulseReset／BathReset 的 child 與 branch case 不能推進 reference。
Timeline 範圍只切換預設名字，reference 與控制流契約見 [ADR-0083](../../docs/adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)。

手寫 program 在 `_initialize` 建 module 並 declare，在 `_body` emit，需持有 cfg 時自行 deepcopy。
同一 module 物件可跨 builder／program 重用，各 program 依物件身分保存宣告並在 compile 配置自己的資源。
錄製或編譯後保持 module 與 cfg 不變，不同掃描設定建不同物件。
同 program 多次 emit 同物件只宣告一次，每次時間與 tag 獨立，重複 readout 用不同 tag，如 herald／terminal。
重複宣告 ADC 預設沿用 QICK 的後宣告覆蓋；要拒絕後續宣告，明確呼叫 [`protect_readout_routes`](../../lib/zcu_tools/program/v2/resources.py)。Register 衝突與 generator 宣告見 [Program 的資源規則](../../lib/zcu_tools/program/v2/README.md#建構與資源)。
Pulse／Mux Readout 的 generator 與 ADC 宣告、讀取時序與 IQ 取數見 [Program 的 Readout configuration](../../lib/zcu_tools/program/v2/modules/README.md#readout-configuration)。

### Sweep 參數與 cfg 的歸屬

掃描值透過 module constructor keyword 傳入。Schedule／step 不持有 cfg，需修改時在 run 自行 deepcopy。
`sweep2array` 只讀 sweep 與 channel，建立座標與 pulse mutation 無關。
均勻掃描用 add_sweep，非均勻用 add_table_sweep，兩者建立頂層 loop，重名 raise ValueError。
查表回 TableParam，單位由 consumer 決定，如 MHz、us；空表或非有限值 raise ValueError。
同 loop 的另一張表用 `TableParam(name, values)`，表長與 loop 不符在 build raise ValueError。
TableParam 可與數字或未掃描 QickParam 作正反向 `+ - * /`，產生同 loop 新表。
與任何另一掃描參數運算都 raise TypeError，包含同 loop 的另一張表。
每圈結尾載入下一點，即使該發沒播放 pulse，最後回第一點供外層 repetition 使用。
Const／flat-top length 可查表，flat-top 只改 flat 段；其他 waveform 限制仍適用，MuxReadout 不支援查表。
時間 getter 在量化後逐點值為常數或仿射時回等值 QickParam，runtime-only／非仿射時 raise RuntimeError。
具名 timeline duration 逐點 ceil，原生 QICK 轉換保留 nearest。
查表每點硬體字等於該值的純量 program，線性浮點值回編 gain 等截斷欄位可能差 1 最小單位。
比較 linear／table parity 前，以同 profile 確認各點純量字與線性字相同。
轉換入口與值型別限制見 [program 查表掃描](../../lib/zcu_tools/program/v2/README.md#查表掃描)。

### Host loop、device setup 與時間取樣

Host loop 用 sched.scan／repeat，program loop 用 add_sweep／add_loop。
`scan` 交付 `(index, value, step)`，用 index 選寫入位置，例如 `out=buffer[i]`。
Host 掃描與逐列取數參考 [PowerExp.run](twotone/power_dep/core.py)。
需重用各點 program 時，run 維護 dict cache，miss 才建新 builder 並 build，每次仍由 step 取數。
Device setup 留在 run，先 set_*_in_dev_cfg，再用 setup_devices 初始化掃描起點。
傳 context.devices、progress=True、cancel_signal=context.scope.stop，helper 到 driver 邊界才轉 Event。
Progress=True 已提供通知，直接 acquire 路徑也須傳 cancel flag。
Raw-shot GE／Check／Len Rabi／Mux GE／Two-qubit single-shot GE cfg 以 shots 宣告取數量，builder 用 reps=cfg.shots，取數固定 rounds=1。
這些固定取數值留在 run。Lookback 固定 `reps=1`，`rounds` 仍由 cfg 編輯。

Onetone freq 的 linear 用 SweepCfg，homophasal 從 fitted resonator circle 產生非均勻頻率表。
兩者保留同一 freq UI、存檔 freqs 軸與 cfg，由 PulseReadout 覆寫 freq。
QICK 逐點轉 generator／readout words，loop 每發後載下一點，末點回第一點，DDS phase accumulator 保持連續。
非均勻點先 round 到硬體格點，相鄰 collapse 時 fast-fail。
T1 family 用 `experiment.v2.utils.t1_sampling` 沿 normalized decay curve 等弧長配置 delay，保留時間窗與點數。
各路徑依 delay 或 probe 的 grid 量化，collision／非嚴格遞增直接失敗，保留原點數與順序。
Direct delay list 沿用 conversion contract，不重採樣。
Singleshot Tone 的 decay 路徑在 host 逐點執行，zero-length 略過 probe；linear 路徑在板上執行。
Tone sweep 在 device setup 前要求所有時間嚴格大於零，linear／decay 都以 TableParam length 在板上掃描。
外層 gain／frequency 留在 host，readout 對齊各點實際 pulse 結尾，短點保留其時長。
Mux Len Rabi 同 point loop 中每個參與者有自己的 length 表。

### 用 run_acquire* 寫入與停止

SignalBuffer 的 on_update 收完整 array，Schedule 只接 scope=context.scope。
`run_acquire`、`run_acquire_reduced`、`run_acquire_decimated` 用必填的 `out=` 指定整個 buffer 或 `buffer[i]` 等範圍。
每輪重掃所有 host 點時，每點取一輪並傳 `accumulate=True`，見[在外層重掃](../../lib/zcu_tools/experiment/v2/runtime/README.md#在外層重掃)。
一維接線見 [`AmpRabiExp.run`](twotone/rabi/amp_rabi/core.py)。`AmpRabiStats.axes` 宣告讀出，reducer 的 `feature_shape` 配置 buffer。Live 與早停從同一份校正 IQ 總和推導平均，`AmpRabiResult.stats.iq.mean` 在 Run 與 Load 後也從總和讀取。
Buffer、retry、partial 與 lifecycle 見 [runtime README](../../lib/zcu_tools/experiment/v2/runtime/README.md)。
`run_acquire`、`run_acquire_reduced`、`run_acquire_decimated` 用 RunOptions(converter=...) 轉形狀或算 conditional mean。
`run_acquire_reduced` 收 reducer。例如要 IQ 二階矩時，先 build，再用 `product_sums(prog, [IQ("terminal")])`，將 `[N, ΣI, ΣQ, ΣI², ΣIQ, ΣQ²]` 寫入 float64 buffer。
`IQ("terminal")` 預設在算矩前扣除該軸的 QICK offset。只有需要該軸的未校正座標時才指定 `offset_corrected=False`。
分類軸、校正的前置條件與 `IQStats` 見 [Reduced acquisition](../../lib/zcu_tools/program/README.md#reduced-acquisition)。
多 ADC mux 須提供符合 `out` shape 的 converter；`MuxReadout.collect_raw_iq(prog)` 在 completed-round hook 讀 raw buffers。
逐 shot IQ 必須來自 raw buffer，不能以累積 averaged IQ 代替。
Decimated 不用 sweep，caller 按 rounded readout window 配 trace buffer，shape 匹配 backend repetitions／samples，可附 on_update。
Readout 設定不變可重用 module，各 program 仍各自持有宣告。

`run_acquire_shots` 要已進 context 的 Schedule，沒有 `out`，只取一輪，不轉換或更新 live。
把回傳資料寫進 buffer 的實驗，在 Schedule 結束後呼叫一次 `buffer.flush_pending_update()`，讓即時圖顯示最後一點。
它回傳 `ShotResult`。從 `.shots[adc_channel]` 讀取 `(points, reps, reads, 2)` 的 int64 IQ；讀取軸不含遮罩來源消耗的讀取。
`.mask` 是 `(points, reps)` 的 bool 陣列。取數不刪除或歸零被拒的 shot，由實驗決定如何用遮罩。
Rounds 省略或為整數 1，其他值 raise ValueError；多輪由 host 重複呼叫。
接受 RunOptions 的 retry、progress、on_stop，converter／stop_condition 非 None 時 raise ValueError。
成功取數後沒有 raw buffer 時 raise RuntimeError；外部取消回 None，且不讀 raw buffer。
Acquire-only cancel 不改父 outcome，下次 acquire 可繼續；只有父 stop token 已設才記 stopped。
Producer 失敗用同 retry 預算，raw-shot 沒有寫入位置可還原；raw-buffer 讀取失敗直接傳出。
SNR early stop 用寫入 buffer 的三個入口的 `RunOptions(stop_condition=snr_checker(...))`，第一個參數傳 `buffer.array` 或 `buffer.array[i]`。

Program.acquire* 只取數回傳。直接呼叫時作者承接以下責任：
- 傳 `cancel_flag=sched.stop` 或 step.stop。
- 接 StoppedPartialAcquireError，決定 set_stop 與未完成資料的處理。
- 自行管理取消 scope，直接呼叫沒有 acquire 子 scope，scope.cancel("acquire") 停不到它。
- 自行寫 retry；只有 run_acquire* 代管取消轉譯與 retry，寫入位置和 live update 由收 `out=` 的三個入口代管。
直接取數仍是作者可選路徑。外部取消、partial、retry 與 on_stop 見 [Stop 與 Retry](../../lib/zcu_tools/experiment/v2/runtime/README.md#stop-與-retry)。

## Signal/Raw 處理慣例

逐 shot 保存限於校準／分布分析：singleshot GE、Mux GE、Two-qubit single-shot GE、qutrit_population、Amp／Len Rabi、Check。
其他實驗在取數時分類，Result 存計數或總和；校準實驗保留 raw 分布供擬合與驗證。
QICK raw 通常為 list[ndarray]，首元素 shape 為 `(nro, ..., 2)`，尾軸是實數 I/Q。
`default_raw2signal_fn` 位於 runtime.acquisition，預設 ADC／read 限制依 [runtime owner](../../lib/zcu_tools/experiment/v2/runtime/README.md#schedule-run-acquisition)。
Integrated／decimated converter 收每輪累積與最終 raw，回符合 `out` shape 的 ndarray。
Live signal2real 可在本地定義或取 lab support，magnitude／phase／real 由實驗選，analyze 可選不同轉換。
座標工具可回 scalar 或 ndarray，後續需 indexing、min/max、軸對齊時，在邊界用 np.asarray(..., dtype=...) 正規化。
SNR／map argmax 的 ro-optimize／reset 預設 smooth_method="wavelet"，gaussian 留作舊結果對照。
Smooth 對 Gaussian 是 sigma，對 wavelet 是 threshold scale。
RO length 的 `SNR/sqrt(length + t0)` 用 t0 作 duration normalization，正 t0 啟用短 readout bias，越小的正值 bias 越強。
None／0.0 都是純平滑 SNR argmax。

## v2 工具與實驗輔助

Sweep 座標參考 [`AmpRabiExp.run`](twotone/rabi/amp_rabi/core.py) 的 `sweep2array` 呼叫，量化契約由 [round_zcu.py](../../lib/zcu_tools/experiment/v2/utils/round_zcu.py) 擁有。
`round_zcu_*` 處理單點，`round_sweep_dict` 處理規則 sweep，`sweep2array` 展開座標。
目前 time／frequency 依 QICK start/span 與 signed-step 量化，gain 將 start／derived step 各自截斷成 words。
量化後多點 step 為零或相鄰碰撞時 fast-fail，要求加大 span 或減少 expts。
`merge_result_list` 將 list[dict[name, ndarray]] 遞迴堆成 dict，原外層 list 成新最外維。
ResultTree.measurement_result(name) 只 merge 並 cache 該 measurement，其他 measurement 的更新互不影響。
`snr_checker` 用 `estimate_snr` 判斷 sweep 曲線是否達到 early stop 門檻。
JPA 與讀出最佳化的三階 SNR 都用 `run_acquire_reduced` 和 `product_sums`。要保留矩時，依 [FreqGainExp](twotone/ro_optimize/freq_gain/core.py) 的寫法把總和傳給 Result。
把 `snr_as_signal` 接到 `RunOptions(converter=...)`，即時圖與最終結果都使用已完成 rounds 的總和。
`snr_as_signal` 預設 g/e 是第一軸，只回傳剩餘的掃描軸。`skew_penalty=0` 回傳 pooled-sigma SNR，正值降低投影寬度不等或合計偏態較大的候選分數。
Comment 與 sweep helpers 見 [父層 utils](../../lib/zcu_tools/experiment/README.md#cfg-與父層支援)。


## 寫新 Experiment 時的檢查清單

1. 已依 [風格指南自查](experiment-style.md#5-自查) 核對 core 的局部性、import、description、掃描與檢查授權。
2. Cfg 名稱、順序與 module 型別符合 [cfg 契約](#cfg-名稱順序與取數欄位)，版本與表單符合 [cfg 組合](#v2-cfg-組合慣例)。
3. Experiment[Result, Cfg] 的 Result dataclass 只含資料，RunRecord 持有 cfg 與歷史 metadata。
4. `RUN_SPEC` 宣告持久 tag、cfg 型別與版號、Result 型別。
5. 依[存檔軸](#存檔軸用關鍵字固定座標不塞進-result)核對 `DataMeta` 的陣列名、維度順序和單位。
6. `save_run(record, path, spec=..., replace=False)` 保存 native，`save_labber(record, path, spec=...)` 另匯出 Labber，兩者明選格式。
7. `restore_run(stored, spec=...)` 還原 native Container，`load_run_with_metadata(path, spec=...)` 讀 native data.h5 再還原 typed record。
8. Typed cfg 不相容時保留有效 data，回 cfg=None 與 cfg_issue；缺 cfg envelope 或壞資料仍拒絕。
9. 基底只宣告 run／analyze 簽名，保存與讀取用上述函式。GUI tag、restore、保存 hooks 預設沿用同 spec，見 [GUI contracts](gui-contracts.md#共用-lifecycle-hooks)。
10. Run／analyze 接本次 context／Plots，host／program loops 與取數取消責任符合 [Timeline 與 Schedule](#timeline-program-與-schedule-取數)。
11. 實驗定義改動依 [離線驗收](../README.md#實驗定義的離線驗收) 做 probe，測試邊界依 [程式碼品質](../../docs/code-quality.md#測試驗證可觀察契約) 與 [tests 驗收](../../tests/gui-validation.md#實驗定義)。
12. 新增實驗時，交付前用[離線 FTF 環境](../simulation_envs/FTF/README.md#建立-entry-與啟動)啟動 GUI，為每個新實驗開好 tab，跑一次 Run 與 Analyze，讓提出需求的人在 GUI 看過表單、量測中的圖與分析圖，才交付。

## 取數路徑分流慣例

當 delay 機制或 module 組合不同，讓 `run` 做共同前置與分派。各私有 `_run_*` 方法各自建 buffer、`Schedule` 和 program，即使共用同一種硬體迴圈也不把兩條流程混寫。只差掃描座標時可用一條路徑；若保留已分開的路徑，在原處寫理由。各路徑回傳同一種 Result，軸順序和 shape 不依路徑改變。

例如 [`LenRabiExp.run`](twotone/rabi/len_rabi/core.py) 讓 const／flat_top 走 FPGA sweep，其他可調長度的取樣波形由 host 逐長度取數。兩條路徑都不接受原生 arb 資產。看 Result 與部分取數的處理時，從該 core 的 `LenRabiResult` 和兩條取數路徑讀，不從函式名 `_run_for_arb` 推定可用的波形。

## 序列與量化入口

- 要看普通 T1、固定 tone 或 gain sweep 的量測序列，分別查 [`T1Exp`](twotone/time_domain/t1/core.py)、[固定 tone](twotone/time_domain/t1/t1_with_tone.py)及 [tone gain sweep](twotone/time_domain/t1/scan_t1_with_tone.py)。
- AC Stark 的 [spectroscopy](twotone/ac_stark/guide.md) 和 [Ramsey](twotone/ac_stark_ramsey/guide.md) 是不同入口；[ZigZag core](twotone/zigzag/core.py) 另有 register loop 序列。
- [Actual detune](support/detune.py) 說明 Ramsey／Echo 的 MHz 計算、`time_scaler` 與量化失敗。
