# One-tone 掃頻初值

**讀者：** lab-author。查閱 one-tone 表單的 readout timing 初值與共用來源。

**Last updated:** 2026-11-30，`freq` 預設 hanger 選用投影擬合

`freq`、`power_dep`、`flux_dep`、`range_find` 的 `make_form` 共用
[`_form_shared.py`](_form_shared.py) 的 `initial_readout_timing`。
`freq` 與 `range_find` 另共用 `initial_spectrum_tree`，集中 readout、linear sweep 與平均次數的初值。
[`_shared.py`](_shared.py) 保存不依賴 GUI 的結果型別與頻率格點。
`freq/form.py` 的 `FreqInput` 直接宣告表單欄位；兩個 core 各自擁有 cfg。
兩個 core 的 `run` 各自列出 reset → PulseReadout → declare_sweep → acquire 序列。
[`range_find`](range_find/guide.md) 掃大範圍絕對 MHz，單一 Analyze 入口開啟互動選谷。
靜態找谷提供初始猜測，operator 可調參、增刪與重新對應元件，Done 後才提議各 resonator 的 `freq`。
Recipe 等待 agent 經 `tab_interact` 確認並送出 done，才進入 writeback 問答。

`range_find` 的分析名單預設由本模組維護，沒有專屬 ADR。
2026-11-16 使用者裁決「那預設改R1」，Run／Load 的 Analysis 名單因此預設為 `["R1"]`。
Done 對每個具名 dip 提議 `<name>.freq` MHz，不要求 capture 或既有元件。
Apply 寫入當下作用中的文件，元件存在就覆寫 freq，不存在就建立該名 resonator，只填 freq，其餘使用 model defaults。
名稱拼錯也會建立新元件，Apply 前可取消該列。此 upsert 契約由 ADR-0008 管轄；`freq` 與 mux adapters 不採用。
Unassigned 不提案。Recipe 的 `resonators` 仍為必填，不沿用 GUI 預設。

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

只有 `freq` 的 Analyze 明選 hanger、自由 delay、開振幅斜率及關二次相位時，才選用
[投影擬合](../../../lib/zcu_tools/analysis/fitting/README.md#hanger-投影擬合)。
例如，以預設 Analyze 擬合等距掃描時，共振可供使用，但不提議該次 delay 作校準。
其他設定與 mux、power sweep 不改算法。實驗 adapter 用數值 owner 回傳的診斷決定
是否提議 delay，不重新判斷 alias。

2026-11-30，使用者：「好，那就照這樣實作，也請你還原我原本的onetone/freq分析圖格式」。
使用者確認範圍及接縫時答「可以」。選項比較見 [Hanger 投影擬合討論](../../../docs/discussions/2026-11-30-onetone-hanger-projection.md)。

## Mux 初值

[`mux/onetone`](../mux/onetone/form.py) 與 local／global flux 掃描使用 `mux_readout_initial` 的 ringup 初值政策。
有 captured readout Slot 時，副本保留來源的 mixer 與 `ro_length`，從原 `trig_offset` 和 `post_delay` 推導等待。
缺 slot 時，mixer 取 group 的 `mixer_freq`，ADC window 固定填入未校準的 1.0 µs，不依賴飛行時間或線寬。
Trigger、pulse 長度和 `post_delay` 使用各自的校準來源；公式與缺值規則見 [mux onetone guide](../mux/onetone/guide.md#無-readout-slot-的候選來源)。

Tone 槽位沿 group 順序產生。Timing 在 Open／Reset 後保持可編輯，cfg 輸出保留操作員的編輯。
候選未經裝置確認，Run 前須核對 mixer、接線、功率與 timing。
