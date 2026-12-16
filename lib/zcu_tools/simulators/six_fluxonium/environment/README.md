**讀者：** framework-dev、lab-author、agent。組裝六個獨立的腔，判斷編譯後的 tone 與 ADC 會進哪一個腔。

# Six-fluxonium 環境

[`zcu_tools.simulators.six_fluxonium.environment.six_fluxonium`](runtime.py) 接受 [Six YAML 或已驗證的 `SixFluxoniumSettings`](../config/README.md)及 caller 提供的 [board `soccfg`](../../README.md#物理模擬環境)。回傳一個 `SimulationEnvironment`；組裝不預先演化、不開硬體。七個有位址的 DC `FakeDevice` 為六條 local bias 和一條 coil bias，彼此沒有 local 串擾。每個電路獨立演化，沒有聯合 Hilbert space 或 fast flux。操作員從 [Lab 啟動與取數指引](../../../../../zcu_lab/simulation_envs/six_fluxonium/README.md)選路；清理與重新連線依[共用環境契約](../../README.md#environment-ownership)及 [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#獨立模擬的組裝與清理)。

每輪 [`SixFluxoniumSource.snapshot()`](runtime.py) 記七個原生電流與完整六系統設定身分。[`reduced_flux`](runtime.py) 用 `(I_coil - coil_offset)/coil_period + (I_local - offset)/period` 算各顆的約化磁通；前項共用同一 coil 電流，各顆用自己的 offset 和 period。Six 把結果交成每個 single source 的 `offset_phi0`，並將 `flux_per_unit` 設為零，避免再加一次 local 電流的貢獻。Coil 改動也會更新數值準備。移除或更名 registry 項目不換掉已綁定的 driver，也不恢復 startup 值。Program 的取數接縫與逐輪輸入見 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#真實-acquire-與模擬邊界)和 [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)。

`workers` 是單個腔內 Engine 的 timeline 寬度，不是並行腔數。六腔依序準備，直接呼叫預設 1；小於 1 會得到 `ValueError`。GUI 的 worker 選擇見 [ADR-0097](../../../../../docs/adr/0097-simulation-environment.md#gui-simulation-workers)，編譯見[共用背景編譯契約](../../README.md#background-compilation)。`history` 若有給，由六個來源及後續重建借用；省略則每腔各自持有。`families` 套用到各腔，只允許指定的 evolution 族。借用 history 的壽命及 allowlist 的失敗條件，同 [Single 的 Python 接縫](../../single_fluxonium/environment/README.md#reuse-and-lifetime)。

## Routing and acquisition

1. 一次 request 選 pulse 或 mux 路。Mux generator 綁六個 mux ADC；pulse generator 綁自己的 pulse ADC。微波 generator 的 transport admission 不表示它會產生讀出，每個微波 generator 只控制自己的電路。未配置的通道不綁。
2. [Six routing](routing.py) 按每點每個 tone 和 ADC trigger 的頻率找最近的**裸腔**，不是用 ADC 編號、tone 宣告順序或 dressed shift。到兩個腔的距離相差在 `1e-9 MHz` 內就拒絕，這只吸收浮點相減的誤差，不是硬體頻帶寬度。單個 ADC 在同一點的所有讀出須觀察同一腔；pulse 掃描可跨越全部六個腔。
3. 只切 request 實際出現的路由組合。每個腔收到分派給它的控制、tones 及完整 ADC 觀察集合。缺 terminal、未觸發的早期腔驅動或未綁控制在演化前拒絕。Six 先完成所有來源的 [Single preflight](../../single_fluxonium/environment/README.md#同一腔的-adc-組裝)，再各自準備。各腔可有不同的 readout layout；同腔多 ADC 依 [共用 planner 的配窗與事件軸](../../README.md#shared-readout-planning)準備同一物理事件鏈，不共用 receiver noise。
4. 各腔的結果回填原點與 ADC 次序。Pulse ADC 固定使用 Q1 的 receiver 校準；腔體與 incident-field 校準隨 tone 路由。`prepare_readouts` 的殘場警告使用 acquire 原點號，不用分組中的 row 編號。各腔的投影近似與診斷沿用 [Single 的 pruning 規則](../../single_fluxonium/environment/README.md#投影近似)。

組裝使用 Q1 的 seed 作環境 root。Round pacing 取六個 `numerics.time_scale` 的最大值；各顆預設為 1，要略過等待則全設為 0。Program 維護 [round 時長與 pacing 的 Stop 檢查](../../../program/v2/simulation/README.md#round-pacing)。整數 tick 契約見 [ADR-0084](../../../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)，raw 與 integrated 的交付邊界見 [ADR-0094](../../../../../docs/adr/0094-simulation-readout.md#integrated-raw)。

### Readout photon limit

按[共用光子數公式與逐腔校準](../../README.md#dispersive-readout-photon-limit)檢查，警告用 Q1–Q6 指出超限的實體腔。Mux 時不跨腔加總，也不因有另一個 ADC 觀察同一腔而重複計數。

## Bounded statistics

Integrated 結果保留各腔的邊際類別 counts，各腔各點總數都是 reps。[`combine_integrated`](results.py) 用合併的累計 count 邊界接合各軸。每點至多 `1 + sum(axis_sizes - 1)` 個 bins；`axis_sizes` 取各腔最大類別軸寬，至少是保留能階數。沒有投影時，六個 21 階模型用 121 bins，不展開成 `21**6`。這是邊際統計的表示，不是聯合量子態，也不是聯合 raw shot 樣本。

Raw 由 [`IndependentRawShots`](results.py) 保留各腔獨立的 ADC 輸入與原點映射，之後物化成原 request layout；環境關閉後仍可讀。Raw 與 decimated 都用 ADC 的物理抽樣，不從上述邊際 histogram 重建。Six 不使用 single standalone 的 raw plan memo。

## Cache budgets

頂層 `numerics.routing_cache_bytes` 是全環境的 routing facts 預算。每個 Engine 分六分之一，向下取整；設 0 不保留。預算不含 models、完整 preparation、scratch 或程序 RSS。Routing facts 只能用於[原 source instance](../../../simulate/routing.py)的重用。完整準備及每腔重建沿用 [Single 的局部壽命](../../single_fluxonium/environment/README.md#reuse-and-lifetime)與 [ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。操作記憶體的實測範圍另見 [Lab cache budget 指引](../../../../../zcu_lab/simulation_envs/six_fluxonium/field-guide.md#cache-residency-budgets)。

## Independent coherence drift

從[各顆的 `drift` 設定](../config/README.md#共用與逐電路設定)啟用獨立 log-OU。Seed 派自 Q1 的 root 和穩定的 Q1–Q6 身分，不依賴 YAML 順序、其他 qubit 的 seed 或 ADC 路由。關掉 drift 不改原取樣流；要重現各顆的漂移，須用相同 root seed 及相同的取數時刻序列。六個來源共用同一 `SimulationClock`，只有外層 binding 補一次完成輪的時間。有效損耗的更新次序依 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)。可從 [`SixFluxoniumSource.sources`](runtime.py) 的 Q1–Q6 順序查各來源收到的設定。

啟用者各寫一筆至同一 session 的 `~/.local/state/zcu-tools/simulation/six-fluxonium/<session>/truth.jsonl`；`truth_log` 可指定其他路徑。逐筆用 `qubit` 區別，停用者不寫。[共用 truth writer](../../single_fluxonium/environment/drift.py)定義欄位與失敗條件；I/O 錯誤會在 admission 傳出。

## Debug capture

依[共用開關與 manifest 契約](../../README.md#debug-capture)啟用。只有頂層開關管理一個 buffer，六腔的 Engine 路由一起發布；巢狀 qubit 開關不各自發布。

## Acquire telemetry

一筆 [acquire summary](../../README.md#acquire-telemetry) 彙整全部來源、路由組與投影前綴、續接；不用巢狀設定產生逐腔 JSONL 列。
