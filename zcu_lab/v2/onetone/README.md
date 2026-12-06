# One-tone 掃頻初值

**讀者：** lab-author。查閱 one-tone 表單的 readout timing 初值與 `freq` 的 Python 分析入口。

**Last updated:** 2026-12-04，`freq` 的 Python 分析選項

`freq`、`power_dep`、`flux_dep`、`range_find` 的 `make_form` 共用
[`_form_shared.py`](_form_shared.py) 的 `initial_readout_timing`。
`freq` 與 `range_find` 另共用 `initial_spectrum_tree`，集中 readout、linear sweep 與平均次數的初值。
[`_shared.py`](_shared.py) 保存不依賴 GUI 的結果型別與頻率格點。
`freq/form.py` 的 `FreqInput` 直接宣告表單欄位；兩個 core 各自擁有 cfg。
兩個 core 的 `run` 各自列出 reset → PulseReadout → declare_sweep → acquire 序列。
[`range_find`](range_find/guide.md) 掃大範圍絕對 MHz。同步 Analyze 接收逗號分隔名單與三個門檻。
Core 依 SNR ÷ FWHM 選候選，再依頻率升冪配名。沒有候選時仍回傳圖與摘要。
Run／Load 的分析名單預設為 `R1`（使用者 2026-11-16：「那預設改R1」），空白表示不命名。
Adapter 從當次 capture 核對已配名稱的頻率順序，不讀取目前表單。

Analyze 對每個已命名谷提議 `<name>.freq` MHz，不要求 capture 或既有元件；未命名與落選谷不提案。
Apply 寫入當下作用中的文件。存在的元件只更新頻率；不存在則建立該名 resonator，其餘欄位沿用 model defaults。
名稱拼錯也會建立新元件，Apply 前可取消該列。此 upsert 契約由 ADR-0008 管轄；`freq` 與 mux adapters 不採用。

### range_find 的分析決策

- **不互動。** Analyze 按下即出圖、摘要與寫回列；結果不對就改參數重新 Analyze，不重新量測。使用者 2026-11-30：「A」。
- **名稱數決定命名幾個谷。** 候選依 SNR ÷ FWHM 取前 N 個（N 為名稱數），再依頻率升冪配名；候選不足時多的名稱不用，並提示名稱可能錯位。例：名單 `R1, R2, R3` 只找到兩個谷時配成 R1、R2，R3 列入 `unused_names`。使用者 2026-11-30：「2b，按順序賦值吧，多的就不命名。」、「2X好了，比較智能？」、「好像不錯，採用建議。」
- **固定門檻，不自動調整。** Min SNR 8、Max FWHM 25 MHz、Min separation 1 MHz，不平滑。自動門檻會為湊滿名稱數把雜訊命名，Apply 後的 upsert 會建立或覆寫該元件。摘要列出落選谷與擋下它的門檻，供調參判斷。
- **排序偏向窄谷。** 使用者 2026-11-30：「1b，其實這規則我不知道是誰決定的，但可以試試看效果。」six_fluxonium 模擬掃描中，只看 SNR 會以 24.5 MHz 寬的起伏取代 2.4 MHz 的窄谷。
- **分析圖只畫三個系列。** Measured、Named dips、Other dips（未命名候選與回報中的落選谷合併為小黑叉），不畫邊界提示與門檻值；這些留在摘要。使用者 2026-12-01：「我觉得就不要分，unnamed candidate 跟 reject，统一就是 candidate。」

適用邊界：只約束 `range_find`；`freq` 與 mux adapters 的分析與寫回不受影響。選項比較見 [range find 靜態分析討論](../../../docs/discussions/2026-12-01-range-find-static-analysis.md)。

Open／Reset 從固定 capture 讀取 resonator 校準，並以 `readout` Template 建立初值。

- `kappa` 使用 MHz，時間使用 µs。TOF 讀 resonator 頂層 `$resonator.time_of_fly`，不從 ext 讀取。缺失或 null 時，trigger 與 pulse length 留空必填。
- 未設 `kappa`（缺 leaf 或 null）時，`trig_offset = time_of_fly`。
  已設時，`trig_offset = time_of_fly + 5 / (2 * pi * kappa)`。
  `kappa = 1 MHz` 時，等待增量約為 `0.795775 µs`。
- `ro_length` 初值為 Template 原 pulse 長度減 `0.03 µs`，目前為 `0.97 µs`。
- `pulse length = max(Template 原長度, trig_offset + ro_length)`。
  Pulse 至少涵蓋 ADC 窗口，原長度較大時保留原長度。
- Open／Reset 產生 detached、可編輯的 timing。操作員之後的編輯保留於 cfg 輸出。
  Reset 重新捕捉來源並產生初值。
- 缺少 capture，或已設 kappa 不是數值、非有限／非正時，Open／Reset 明確報錯。
  Alias 與來源故障由來源 owner 回報。

## `freq` 的 hanger 初值與 delay

`freq` 的 One pole Analyze 明選 hanger、自由 delay、開振幅斜率及關二次相位時，才選用
[投影擬合](../../../lib/zcu_tools/analysis/fitting/README.md#hanger-投影擬合)。
例如，以預設 Analyze 擬合等距掃描時，共振可供使用，但不提議該次 delay 作校準。
其他設定與 mux、power sweep 不改算法。實驗 adapter 用數值 owner 回傳的診斷決定
是否提議 delay，不重新判斷 alias。

2026-11-30，使用者：「好，那就照這樣實作，也請你還原我原本的onetone/freq分析圖格式」。
使用者確認範圍及接縫時答「可以」。選項比較見 [Hanger 投影擬合討論](../../../docs/discussions/2026-11-30-onetone-hanger-projection.md)。

`freq` 在 Run／Load 建立 Analyze options 時，用 sweep 的 generator／ADC 與固定參數來源核對 `$resonator.ext.edelay`。兩個通道都符合才預填有限的 delay seed。One pole 和 [Two poles](freq/guide.md#fit-a-two-pole-mixture) 都只用表單值。清空走受限搜尋，Analyze 不再查校準。
Two poles 分析同一條 IQ，不改 Run 或 cfg，也不產生寫回提案。

## `freq` 的 Python 分析選項

依 [ADR-0069](../../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)，
[`FreqExp.analyze`](freq/core.py) 只接受 `FreqExp.Options()` 建立的實驗選項。
`fit_mode` 是實驗的 pole 數選擇，不是共用擬合器的設定。

舊程式若直接傳 `ResonanceOptions(model_type="hm", fit_bg_amp_slope=True)`，現在會在擬合前收到 `TypeError`。
改傳 `FreqExp.Options(model_type="hm", fit_bg_amp_slope=True)`。模型、背景與 delay 參數的名稱和預設值不變。
已用 `FreqExp.Options()` 的程式不需改；其他實驗與共用擬合器不受影響。

使用者 2026-12-04：「这属于是巧合的偶合， 也就是原本只是刚好有一样的需求， 所以共用。这种东西的处理方式就是一旦有不同的需求， 那就要结偶合。所以我会认为只有第二种」。兩個選項見[分析選項的討論](../../../docs/discussions/2026-12-04-onetone-freq-analysis-options.md)。

## Mux 初值

[`mux/onetone`](../mux/onetone/form.py) 與 local／global flux 掃描使用 `mux_readout_initial` 的 ringup 初值政策。
有 captured readout Slot 時，副本保留來源的 mixer 與 `ro_length`，從原 `trig_offset` 和 `post_delay` 推導等待。
缺 slot 時，mixer 取 group 的 `mixer_freq`，ADC window 固定填入未校準的 1.0 µs，不依賴飛行時間或線寬。
Trigger、pulse 長度和 `post_delay` 使用各自的校準來源；公式與缺值規則見 [mux onetone guide](../mux/onetone/guide.md#readout-defaults-without-a-slot)。

Tone 槽位沿 group 順序產生。Timing 在 Open／Reset 後保持可編輯，cfg 輸出保留操作員的編輯。
候選未經裝置確認，Run 前須核對 mixer、接線、功率與 timing。
