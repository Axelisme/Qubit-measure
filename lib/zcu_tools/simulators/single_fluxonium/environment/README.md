**讀者：** framework-dev、lab-author、agent。組裝單腔取數環境，或把同一腔的多個 ADC 交給共用的投影鏈。

# Single-fluxonium 環境

[`zcu_tools.simulators.single_fluxonium.environment.single_fluxonium`](runtime.py) 接收[已驗證的模型或 YAML 路徑](../config/README.md)，以及 caller 提供的 [board `soccfg`](../../README.md#物理模擬環境)。它回傳 `SimulationEnvironment`，組合固定 A/V 單位的 DC 裝置、SoC 和一個 ADC。所有已設定的 generator 都能以該 ADC 取得 transport admission；只有設定的讀出 generator 產生物理讀出。建立環境不開硬體，也不提前演化。關閉與重接見[共用環境所有權](../../README.md#environment-ownership)。操作員從 [Lab 接線與取 Run 的步驟](../../../../../zcu_lab/simulation_envs/single_fluxonium/README.md)開始。

## 執行資源

直接呼叫的 `workers` 預設 1，控制多 timeline 的 Engine 寬度，不在組裝時開 worker pool。小於 1 時 Engine 拒絕。GUI startup 選 worker 的方式見 [ADR-0097〈GUI simulation workers〉](../../../../../docs/adr/0097-simulation-environment.md#gui-simulation-workers)。是否先填編譯快取，見[共用背景編譯契約](../../README.md#background-compilation)。

## Complete timelines

[`plan_template`](template.py) 把一個 compiled template 和當輪 DC snapshot 轉成一個 `SingleFluxoniumPlan`。傳 request 的 `time_base`；數位脈衝時間和相位依[共用轉換](../../README.md#shared-readout-planning)解讀。各微波 generator 進自己的命名 track，以各自校準乘同一全 charge operator。未知 generator 報事件路徑及 channel。實際切分及選路交 [ADR-0078 的 Evolution 接縫](../../../../../docs/adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)。

沒有 fast-flux 設定時不綁 flux generator。有設定但沒有活動脈衝時，維持 live DC，不取樣磁通歷程。有活動脈衝時，查 [`plan_template` 的快磁通編譯](template.py)：因果響應與 passive tail 到 terminal，理想常值平臺則可用突然切換的 schedule。讀出使用 DC 模型，即使磁通尚未回到 DC。

每點須有 terminal block。預設 `pulse` 收單 tone；用 `mux` 的組裝可讓同一腔收同起點的相干 tones。中途觸發的 block 在開頭投影；多次 trigger 共享該次投影。未觸發的早期腔音保留在 `cavity_drives`，不增加投影或 ADC 事件。窗的 owner 與空 grids 見[共用讀出規劃](../../README.md#shared-readout-planning)。

### 投影近似

[`ProjectionRunner`](projection.py) 依 [ADR-0094 的 DC 投影規則](../../../../../docs/adr/0094-simulation-readout.md#projective-chain)準備轉移鏈。交界取下一讀、微波控制、磁通離開 DC 或有耦合時非零未觸發腔音的最早起點。交界前由固定跳躍率和讀出 MIST 推進布居。每個保留來源態從第一個控制續算到下一讀；若整段沒有控制，固定率部分用閉式解，不呼叫演化。逐發 raw 和 decimated 把 ADC 路徑在讀窗結束時的態接到下一讀；若控制更早開始，只接到控制開始時。有窗尾 MIST 時，自由跳躍最遲接到共同窗尾，再套用額外轉移與餘下的自由等待。若讀出起點仍在快磁通的濾波尾巴上，自由時間為 0，不接續 ADC 跳躍。這項限制持續到取樣波形回到 DC，時長取決於脈衝和濾波響應。

Single 和 integer 使用同一個 [MIST 計算](./_mist.py)。同一腔的接收器共用一組光子數歷程，先扣掉各自的傳輸延遲，再取共同取樣窗。單次與連續讀出都依 [ADR-0094](../../../../../docs/adr/0094-simulation-readout.md#projective-chain) 分配轉移。[光子躍遷表](../../../simulate/README.md#光子躍遷表)由[準備快取](#reuse-and-lifetime)保存，後續 acquire 在同一 DC 點與損耗下換脈衝時沿用。

未觸發腔音與交界後的殘場在每個 Evolution 段末改變布居。下一段接收轉移後的完整 DC density，保留未跳躍分量的相干。這裡不計腔驅動造成的 Stark 位移或額外量測退相干，不能用此近似預測腔脈衝後的 Ramsey 相移與對比度。使用者 2026-12-21 裁定本次只加入 MIST。

終端仍在鏈上，即使沒有 ADC 觀察。無中途投影時，走 terminal-only 的準備與抽樣路徑。

[`numerics.projection_prune_floor`](../config/schema.py) 只在有控制的點套用，以控制開始時的布居選續算態。低於門檻的列留在來源態；門檻設 0 就不略過任何態。路徑分布的 total variation 上界是該點各次轉移的 `uncontinued_probability` 之和。[`ProjectionDiagnostics`](projection.py) 分開記錄逐點續算態數、略過的權重及整批的實際 `evolution_calls`。無控制的點在前兩項都記 0，並且不送出演化。

## 同一腔的 ADC 組裝

[`SingleFluxoniumSource`](runtime.py) 持有 startup driver 本身。每輪 `snapshot()` 讀取 live A/V 值；registry 移除或更名不會把值改回 startup 初值。讀出能態次序是保留的 DC 能量次序；用模型所給的 `Basis` 取 populations，修正交 ADC 的 `normalize_populations`。

1. 呼叫 `preflight(request, snapshot, receivers=...)`。傳一個實體腔的完整 ADC 觀察集合，校準依 ADC request 順序。PSD 單位和換算為樣本方差見 [`Receiver`](../../../resources/simulation_schema.py)。省略 `receivers` 就使用單機的 receiver。這一步只驗證完整 template 與 layout，不演化、不求 ADC response。Layout 衝突會報 ADC、template 和布局。
2. 呼叫 `prepare_readouts(validated)`。設定和 request arrays 在兩步之間不可變動。回傳的 [`SingleFluxoniumPreparation`](acquire.py) 含同一腔的投影鏈或未投影讀出，以及依 receiver 排列的 `channels` 與 `raw.batches`。`prepare` 是只用 standalone receiver 的入口；多 ADC 時不能取單數的 `channel`。
3. 保留原邏輯 event ID。即使 ADC 只看 terminal，也不能把它重編成第一個 herald。相同腔同事件的 ADC 共享 CTMC 路徑，不共享 receiver noise。新 preparation 用 [ADC 殘場診斷](../../../simulate/adc/README.md#residual-field-between-reads)，可傳原 acquire 點號。Integrated/raw、trace 的取樣由 [ADC](../../../simulate/adc/README.md#integrated-raw-shots)負責；不能把 terminal 邊際當作投影鏈的 raw 輸入。

`numerics.time_scale` 預設 1，按物理時間 pacing；設 0 略過等待。建立環境時傳 `time_scale` 可覆寫設定檔的值。單輪時長與 Stop 如何打斷等待見 [Program 的 round pacing](../../../program/v2/simulation/README.md#round-pacing)。Integrated evolution 用合作式取消；ADC 取樣仍同步。

### Readout photon limit

Single 與 integer 共用[逐腔光子數判定與警告](../../README.md#dispersive-readout-photon-limit)，各有自己的 R1 校準。警告取每次讀出起點的布居，不計本次取樣窗內的轉移；重用準備結果時沿用同一份起點布居。組裝 integer 時傳 `readout_preset="integer_fluxonium"`；這個 factory 選項不是 YAML 欄位。

## Coherence drift and simulated time

可啟用的損耗及欄位驗證見 [Single YAML 的漂移設定](../config/README.md#驗證入口)。數值 log-OU 由 [`zcu_tools.simulate.drift.LogOU`](../../../simulate/drift.py) 負責；[`zcu_tools.simulators.single_fluxonium.environment.drift.CoherenceDrift`](drift.py) 從 root seed 派生獨立流，不耗 ADC RNG。第一次取數用 YAML 損耗，之後按時鐘推進。要重現損耗路徑，須使用相同 root seed 及相同的取數時刻序列，只有相同順序不夠。有效損耗與逐輪 DC 的凍結範圍見 [ADR-0097〈每輪輸入〉](../../../../../docs/adr/0097-simulation-environment.md#每輪輸入)。

工廠可注入 `clock=ExperimentClock(...)`；完成輪結算時間餘額，見 [Program〈Completed round credit〉](../../../program/v2/simulation/README.md#completed-round-credit)。Standalone source 可用 [`SingleFluxoniumRuntimeOptions`](runtime.py) 傳 clock 與 truth 路徑；無 binding 時由 `open_acquire` 開始一次漂移抽樣。

啟用漂移時，每個 acquire 寫一筆 `~/.local/state/zcu-tools/simulation/single-fluxonium/<session>/truth.jsonl`；`truth_log` 可另給路徑。[`LossRow` 與 `write_truth`](drift.py) 維護共用 JSONL 結構與錯誤契約，standalone 沒有 `qubit` 欄。I/O 錯誤在 admission 傳出。真值不是 Run 或 GUI 資料，存取規則見上引 ADR。

## Reuse and lifetime

直接使用 `SingleFluxoniumSource` 時，由 caller 序列化 source 呼叫。`open_acquire` 使上次 session 失效，新 session 不接續前次採樣態。要供其他環境組裝單腔時，以 [`SingleFluxoniumRuntimeOptions.engine`](runtime.py) 交入這個 source 獨占的 Engine。關 source 時釋放 Engine 與準備，不關 caller 的 drivers。已交付的 raw 保有獨立輸入，之後物化仍回傳新的陣列。單機的 `SingleFluxoniumAcquire` 擁有 [ADC raw plan memo](../../../simulate/adc/README.md#integrated-raw-shots)；完成、失效或關閉就退役，即使 telemetry 和 capture 都關閉。

單腔使用[共用準備快取](../../README.md#preparation-cache)。DC、有效損耗、設定或數值版本改變時清空準備；準備失敗、準備途中取消或關閉也會清空。光子躍遷表與 ADC 事件表依共用規則留到淘汰或關閉。只改損耗時保留 loss-independent 結構，重建 rates、model 和 plans。重指派 validated settings 不重接或重設 startup driver。

工廠的 Python 專用 `history` 可借用 `zcu_tools.simulate.routing.RoutingHistory`；關閉不清除借用的物件，取數完成後由 caller 呼叫 `clear()` 才會重解，不重設取樣流、時鐘或模型快取。`families` 限制送進演化的區段，含投影前綴及控制開始後的續算；跳躍率閉式解不經選路。未知名稱在組裝時拒絕，無可執行候選在取數時失敗，不跳出 allowlist。可執行但沒通過 guard 的處置見 [ADR-0078〈前置條件、guard 與數值失敗〉](../../../../../docs/adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)。兩項只能在 Python 組裝時傳入，不在模型 YAML 或 program cfg 設定，也不指定個別 span 的路由。

## Debug capture

用[共用 capture 開關與目錄](../../README.md#debug-capture)取 manifest。Single 在 `metadata.rounds` 保留各輪 DC 和 identity，可對回 `effective_settings` 查損耗；沒有輪快照則查 `admission_settings`。路由見 manifest 的 `inputs`。

## Acquire telemetry

`model_wall_s`、`evolve_wall_s` 與 `readout_wall_s` 各涵蓋哪些工作，見 [`SingleFluxoniumSource`](runtime.py)。開關、失敗列、延後 raw 與檔案保留見[共用 acquire telemetry](../../README.md#acquire-telemetry)。
