**讀者：** lab-author、framework-dev、agent。選擇 Program module、覆寫設定，並查 pulse、readout、reset 與 lookup 的發射契約。

# Program V2 modules

## 原生寫法

手寫 Program 在 `_initialize` 宣告 module，在 `_body` 發射。Builder 的寫法見 [Program 原生寫法與具名 timeline](../README.md#原生寫法與具名-timeline)。每次 `emit` 建一個 `ModuleEmission`，tag 屬於這次發射；不是在 module 上設定一個給以後重用的 tag。Module 不能傳給 `append_macro`。宣告與 lowering 的 owner 見 [ADR-0083〈Program 基底與 module owner〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#program-基底與-module-owner)。

| Module | 如何排程 |
| --- | --- |
| [`Pulse`](pulse.py) | 保留實際波形的分數尾段，加上 `post_delay` 後才取整。`pulse_name(prog)` 可供原生 QICK 操作用，名字屬於指定 Program。 |
| [`Delay`／`SoftDelay`](delay.py) | 只延長所選 timeline。要消耗這段時間、推進 reference，另寫 `delay_by_timeline()`。 |
| [`DelayAuto`](delay.py) | 未選 timeline 時包裝 QICK `delay_auto`／`delay_reg_auto`，保留 gens／ros 選取。任何顯式或 scope 選出的 timeline 都拒絕，包括 Repeat 的預設 timeline；需要時在合法位置直接呼叫原生操作。`delay_reg_auto` 的剩餘結尾與 producer bounds 見 [`TimelineProgramV2.delay_reg_auto`](../timeline.py)。 |
| [`TwoPulseReset`](reset.py)／[`CZGate`](gate.py) | 兩線共用 origin，各自加 `pre_delay` 發射，再合併各自含 post 的實際結尾。CZGate 不套 virtual Z，作者自行管理 frame。 |
| [`BathReset`](reset.py) | Cavity 與 qubit 重疊執行。π/2 從 `ceil(cavity 的實際播放結尾 + cavity post_delay)` 開始，最後合併 qubit 與 π/2 各自含 post 的結尾。 |
| [`PulseReadout`／`MuxReadout`](readout.py) | [Readout configuration](#readout-configuration) 說明 generator 與 ADC 何時動作。 |

並行 reset 或 gate 的 child 不得推 reference。Physical channel 重疊、case 與 Repeat 的守衛依 [Program 控制流與守衛](../README.md#控制流與守衛)。Module 不重排 children，也不補 padding。記錄一次發射的來源時，內部 lowering 沿用該 owner；診斷標記見 [IR 快照](../ir/README.md#pre-optimization-compile-snapshot)。

## Compiled timing 驗收

用 [IR compiled timing analysis](../ir/README.md#compiled-timing-analysis) 取得實體 port、事件 cycle、body end 和含外殼的 shot end。分析不推實際播放與 ADC 積分結尾；驗收者從時脈、波形、ADC window 和 post-delay 獨立算預期。比如起點 4 cycles、39 個 384 MHz generator clocks、post 0.0005 µs，在 430.08 MHz tProc 上是 `ceil(4 + 43.68 + 0.21504) = 48`，不能先把兩段各取整得到 49。比較每點的時序，不用 address、指令數或最長候選當正確性預期。見 [ADR-0083〈IR analysis 與驗收責任〉](../../../../../docs/adr/0083-program-macros-and-timelines.md#ir-analysis-與驗收責任)。

## 設定型別

用 runtime 類別的 `Cfg` alias 標註設定，如 `Pulse.Cfg`、`Readout.Cfg` 和 `Reset.Cfg`，不另建 schema。`AbsModuleCfg`／`AbsWaveformCfg` 的具體設定提供 `build` 與 `set_param`。`Readout(name, cfg)` 和 `Reset(name, cfg)` 由 cfg 選實際 module 類別；reset cfg 是 `None` 時，不建立也不發射。Persistent Spec 的解析交給 [cfg_model](../../../cfg_model/README.md) 和明示 context，Program 接 native cfg。

[`CZGate.Cfg`](gate.py) 的兩個 pulse 需要相同的載波、有效正 envelope 長度與 pre-delay，post-delay 可不同。若檔案 Arb 資產不在本機，cfg 可供分析，播放仍需資產。用 `set_param("freq", ...)` 或 `set_param("length", ...)` 改兩線；`gain1`、`gain2` 分別改振幅。支援 scalar 設定與哪些 sweep 請看類別契約。

## Constructor overrides

Constructor 的 keyword-only 覆寫會複製 cfg 再走 `set_param`。`None` 沿用原值，`0` 是明確覆寫。表中 keys 由各 variant 的 exported `TypedDict` 定義；未知或用錯 variant 的 key 不因值是 `None` 而有效。Registry、取數軸解析和 lowering 用同一份有效 cfg。直接呼叫 `cfg.set_param` 則修改該 cfg，應由 caller 持有。

| Constructor | Override keywords |
| --- | --- |
| `Pulse`／`PulseReset` | `freq`、`gain`、`phase`、`length` |
| `PulseReadout`／Pulse cfg 的 `Readout` | `freq`、`gain`、`phase`、`length`、`ro_length` |
| `TwoPulseReset` | `gain1`、`gain2`、`freq1`、`freq2`、`length`（兩個 pulses） |
| `BathReset` | `qub_gain`、`qub_freq`、`qub_length`、`res_gain`、`res_freq`、`res_length`、`pi2_phase` |

頻率為 MHz、長度為 µs、phase 為度、gain 為 DAC full-scale fraction。實體 gain 的純量／掃描驗證見 [V2 型別與 cfg 契約](../README.md#型別與-cfg-契約)。`MuxReadout` 不收 overrides；`Readout` factory 對 mux cfg 不接受非 `None` 的有效覆寫。`Reset` 轉交選中的 variant。Herald 專用的 `terminal` 見 [Herald resets](#herald-resets)。

用 [查表掃描](../README.md#查表掃描) 把各點的物理值交給支援 sweep 的參數。Const 和 flat-top 支援長度表，後者只改平台；Arb、gauss、drag 和 cosine 不接受 length sweep。`ro_length` 不接受 `TableParam`，建構 `PulseReadout` 就拋 `NotImplementedError`；線性 ADC-window sweep 仍受 QICK 編譯限制。已有長度表時可用 `add_loop(loop, len(lengths))` 加 `TableParam(loop, lengths)`，不必另外呼叫 `add_table_sweep`。Mux 不支援查表。

## DMEM tables

用 [`LoadValue`](dmem.py) 載入 `0..2**31-1` 的整數，consumer 自行決定單位。空表只供確定不執行 lookup 的路徑；不配置 DMEM、不初始化值，仍宣告 destination，除非 `use_existed=True`。下游用作時間時才進行 timing producer 稽核。它核對 index 範圍、輸出範圍和全流 writes，包括合流、回邊及之後的 reset，不能用事後重設掩蓋無效 lookup。一般 scalar consumer 不因此成為時間或 raw word consumer。`uint32` 原字不能借用這個 scalar loader 的值域與 packing 假設；要讓某 register 表示 pulse、readout 或時間屬性，應由 consumer 明定契約，不靠命名。

`auto_compress=True` 時至少 30 個值才考慮 packing。`bits_per_value` 圓整到 2 的冪，需一 word 至少裝兩值，因此最大值超過 65535 時不壓。Packed word 可用 bit 31，DMEM 保存相同 bit pattern 的 signed int32。讀回用 mask 去掉符號擴展；高位擷取的硬體限制見 [打包的 data-memory lookup](../README.md#打包的-data-memory-lookup)。Occurrence-local index 或名稱的入口見 [`LoadValue.lower_index`](dmem.py) 與 [`TimelineProgramV2.emission_name`](../timeline.py)。

## Readout configuration

[ADR-0074〈Readout 擁有 generator 與 ADC 配置〉](../../../../../docs/adr/0074-flat-readout-module.md#readout-擁有-generator-與-adc-配置) 說明為何使用平鋪設定與單一語意頻率。所選 generator 的 `has_mixer` 為 true 時，需填 `mixer_freq`（MHz）；否則可留空。留空不會關閉外部 LO。要解 QICK words，見[頻率 word 解碼](../README.md#頻率-word-解碼)。

- `PulseReadout` 在 module 起點送 ADC config，以 `trig_offset` 觸發，在 `pre_delay` 開始 generator 播放。Timeline 結尾包含 generator waveform 和 post-delay，不等 ADC window；該窗口由實體 ADC 記帳，shot 收尾另處理。`adc_name(prog)` 與 [`nominal_duration_us`](readout.py) 分別查當支 Program 的 ADC template 和未量化播放估值。即使名稱相同，module 的 runtime pulse 和 ADC templates 各自有獨立名字，不共用可變設定。
- `MuxReadout` 宣告固定 mixmux8 tones 和 static PFBv4 outputs，發一個含所選 tones 的 const mask 並觸發 outputs，不在 runtime 切 ADC config。`collect_iq(prog, acquired)` 讀一個平均 read，按 cfg tone 順序；`collect_raw_iq(prog)` 讀最後完成輪的配對 shots，除各 ADC 積分長度、不扣 offset。兩者要求同一 module 在該 Program 的編譯產物，軸及錯誤見 [`MuxReadout`](readout.py)。要保留每一輪，在 hook 收集。物理模擬能否使用還取決於[編譯事件和環境路由](../simulation/README.md#compiled-request-builder)，不是單靠能建 module 就能用。
- `Pulse` 另可用 runtime `ro_ch` 做 QICK 頻率對齊，不把它寫進 cfg。`PulseRegistry` 的硬體定義含此配對。Envelope 另依 generator、waveform 類型及取樣定義共用；const 不存 envelope，flat-top 共用 ramp 而非平台長度。

宣告和播放不分類。用 [`circle_classifier`／`centroid3_classifier`](readout.py) 從 Pulse 或 Mux cfg 以 **ADC channel** 取 detached calibration，不是以 tone 位置取值。兩者的中心均用積分／長度、未扣 IQ offset 的座標。Circle 可只保存中心，但 `Classify` 歸約需要 radius；centroid3 的第三類是 f，不是 circle 的 other。歸約時分類見 [Reduced acquisition](../../README.md#reduced-acquisition)；校準保存、原生 projection 的 owner 見 [ADR-0074〈Classifier 隨 readout 保存〉](../../../../../docs/adr/0074-flat-readout-module.md#classifier-隨-readout-保存)與[原生 projection 分工](../../../../../docs/adr/0074-flat-readout-module.md#原生-qick-projection-的-readout-與-caller-分工)。

### Integration weights

`PulseReadoutCfg.weights` 引用 arb 資產。ADC channel 先把每個 decimated 取樣乘上對應的複數權重，再累加。使用條件：

- 板卡的 bitfile 要在該 ADC channel 接 QICK 的 `axis_weighted_buffer`，否則 QICK 在宣告時拋 `RuntimeError`。權重點數超過該 channel 的權重記憶體時，QICK 在載入時拒絕。
- 權重的 `t=0` 是 ADC 窗的起點，`trig_offset` 和 `pre_delay` 不移動它。改 `trig_offset` 後，同一份權重會對到訊號的另一段。
- 權重時長與 `ro_length` 最多相差一個 decimated 取樣，否則拋 `ValueError`。掃 ADC 窗長時把 `weights` 留空。資產以完整的 reference 時間軸內插到窗的取樣數。
- 一支 Program 對每個 ADC 只有一份權重，由最後一次宣告決定，所有讀取共用。要在同一 ADC 讀多次，就共用同一個 readout。

Accumulated、decimated 和 tProc 讀回的值都已加權，除以積分長度的正規化不變。權重全為 1 等同留空。改權重後要重做 classifier 校準。Run 只保存資產的 key 與 path，不保存樣本，所以新的權重要用新的 key。

QICK 對 `weights` 留空的加權 channel 載入固定實數 32766。依[韌體的複數乘法](https://github.com/openquantumhardware/qick/blob/5fd628dc8e0ceb6bb03ade43b7024a10e3e6191d/firmware/ip/axis_weighted_buffer/src/matched_filter.vhd)推算，這時的 IQ 相對一般 channel 旋轉 −90°、幅度約為一半，尚未上板驗證。自訂權重 `W` 的結果是同一 channel 留空時的 trace 乘上 `W`，只差韌體截位。因此從該 channel 的 g、e trace 取 `W ∝ conj(s_e − s_g)`，兩態的分離落在 I 軸。

為何放在 readout，見 [ADR-0074〈積分權重隨 readout 保存〉](../../../../../docs/adr/0074-flat-readout-module.md#積分權重隨-readout-保存)。

## Herald resets

用 `ResetWithHeraldCfg` 接受 `reset/herald`、`reset/mux_herald` 及普通 reset。`Reset.Cfg` 只接普通 reset。`Reset("reset", reset_cfg, terminal=readout)` 建置時，herald 與終端必須重用同一 readout 物件；若讓 cfg 自己 `build("reset")`，在終端發射結果的 `readout`。普通 reset 不使用 `terminal`。

[`HeraldReset`](herald.py) 先執行可選的 prepare，再用該 readout 的 delays 取數。Pulse 留一類；Mux 比對被選 tone 的條件，key 如 `'0'` 是全 cfg 的 tone 位置，不是 ADC。Build 拒絕不同 terminal、swept readout，或**被選 tone** 缺少相容的 classifier。每次發射註冊一個來源，消耗所有被觸發 ADC 的 herald read，包括未選 tone。只想發射部分 tone 時用 `MuxHeraldResetCfg.select_tones([2, 0])`：readout 只留列出的 tone 並照這個順序，`keep` 換成新位置；有條件的 tone 被省略就報錯。終端也要用回傳 cfg 的 `readout`。如何由來源形成全 ADC 的 mask 見 [Registered shot masks](../../README.md#registered-shot-masks)；單類篩選與保留多類的分界見 [ADR-0093](../../../../../docs/adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)。

## Readout table sweeps

把 `add_table_sweep("freq", freqs)` 的參數傳給 `PulseReadout(..., freq=freq)`；不用另外給 ADC 一張頻率表。QICK 依各自規則生成成對的 generator 和 ADC words。頻率與 words 的分界見 [ADR-0074〈高階頻率與低階 words 分開〉](../../../../../docs/adr/0074-flat-readout-module.md#高階頻率與低階-words-分開)，範例及 loop 更新見 [查表掃描](../README.md#查表掃描)。

## Arb waveforms

[`ArbWaveformCfg`](waveform.py) 的 `data` 是資產 key，`path` 是 native 播放所需的本機絕對 NPZ 路徑。每次讀取用當下檔案內容。Length 取 `time[-1]`；`make_iqdata` 依硬體算樣本數，在完整 reference 時間軸上均勻插值，不裁切或伸縮 reference。檔案 envelope 依 path 識別，不依資產 label。[`ModuleCfgFactory.from_core`](./__init__.py) 以明示的 `context.assets.path_for` 解析巢狀資產；`to_spec` 保留 key，不帶本機播放 path。檔案的 samples 格式見 [waveform format](../../../core/waveform_format/README.md)。

### In-memory arbitrary waveforms

不用落盤時，從 `zcu_tools.program.v2` 匯入 `InMemoryArbWaveformCfg`，把 `InMemoryArbWaveformCfg(samples=...)` 傳給 pulse。它複製 `WaveformSamples`，播放完整 reference duration。同一 Program 中，同 generator 且樣本 hash 相同可共用 envelope。`arb_memory` 不能序列化。要持久化或當 flat-top ramp，先存 Arb 資產，再引用其 key。

## Pulse length tables and selected playback

連續改 const 或 flat-top 長度，用[查表掃描](../README.md#查表掃描)的 `TableParam`；從多個離散候選中選一個波形，用 [`ComputedPulse`](computed_pulse.py)。它按實際起始 WMEM address 選候選，並依同一次選擇加入候選的 post-delay 後才取整，不能補到最長。Flat-top 從 ramp-up 起始播放三段；不接受 int4 的額外 FIR-flush entry。負 post 可讓作者結尾早於這次 emission 的 origin。內部 offset 用 signed32 cycles，register 時間輸入仍須非負。實體 channel 的 overlap 守衛仍有效；已知的正 timeline 增量可補足 playback end 與作者結尾之間的 coverage debt，不改已排的事件或 reference。

手寫 `pulse_by_reg` 並帶 timeline 時，由 [`LoadValue.lower_selected`](dmem.py) 提供 `SelectedPlayback` 關係。它捕捉 lookup 當時的 index，之後改作者 selector 不應改已選定的 waveform 或 post。Playback 的每一條入徑都須有配對的 table 關係。空 case 或沒執行的 Repeat 不會建立新關係；body lookup 可在本輪消費前替換關係。Playback／capture 的全流 writes 均須屬於有消費點的 mapping；寫入範圍內常數也不合法。診斷規則見 [`ProducerBounds`](../_timeline_bounds.py)。先配置 playback 與專用 capture，再用 `lower_selected` 發射 lookup 並拿到 `SelectedPlayback`。把同一關係交給 `pulse_by_reg` 和 selected-post finisher。兩者完成後才可覆寫 capture。不同所有權與借用條件見 `lower_selected`；join 和回邊用已保存的結尾和證明，不重讀已重用的 register。
