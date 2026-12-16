---
status: accepted
---

# 0097 — 模擬環境的組裝與每輪輸入

## Python 是環境入口，preset 的 YAML 是參數

**規則。** 呼叫端用可信 Python 組合模型、backend、binding、路由與裝置。Builder 回傳具名的 `zcu_tools.simulators.environment.SimulationEnvironment`，不接收 GUI controller。GUI 透過一般啟動介面裝上資源，不解析模型，也不按描述重建 backend。公開 `description` 不含模型真值。[ADR-0064〈Measure 啟動腳本〉](0064-process-startup.md#measure-啟動腳本)管理腳本選擇與信任邊界。環境入口不再加一層 DSL、registry、設定繼承、自動探索、熱載入或 sandbox：拓樸與模型要能組合不同實作，固定欄位不足以描述它們。

Preset loader 擁有 YAML schema，載入模型、數值設定及裝置初值。裝置初值只在啟動套用；當次 Program 的 pulse、sweep 與量測要求由編譯結果提供，YAML 不覆寫。FTF 模型 YAML 可指定模型如何接通道，但不覆寫虛擬板卡的 clock、DDS、通道類型或記憶體能力。舊案要求用固定能力規格，只讓模型設定改通道數與接線；SoC 和 `soccfg` 直接回傳，不再包一個 board 物件。現行 FTF startup 另以 `zcu_tools.program.load_soccfg` 載入板卡 YAML，`zcu_tools.simulators.ftf.environment.ftf` 以該 `soccfg` 組成匹配的 SoC，不從接線推導板卡能力。[FTF 執行期如何按板卡 profile 配對讀出路由](../../lib/zcu_tools/simulators/ftf/environment/README.md#readout-and-sampling)與 [lab 樣板的通道配對](../../zcu_lab/simulation_envs/FTF/field-guide.md#generatoradc-與-entry-接線對照)分開維護；[FTF loader](../../lib/zcu_tools/simulators/ftf/config/README.md)列模型欄位、驗證及錯誤位置。一般 Python 檔入口的 [`load_environment` 契約](../../lib/zcu_tools/simulators/README.md#environment-ownership)與 FTF 直接呼叫工廠是兩種接線方式。

`zcu_lab/simulation_envs/` 放 lab startup 與調參入口。使用者與 agent 調參時直接改 YAML 工作副本，不用程式覆寫代替操作。測試可經啟動或工廠參數暫時覆寫本次設定，不改工作副本。納入 Git 的樣板不是找不到工作副本時的 fallback。[FTF 啟動檔案](../../zcu_lab/simulation_envs/FTF/README.md#模擬環境)說明缺檔處置；[效能診斷如何關閉補等](../../zcu_lab/simulation_envs/README.md#關閉補等與-telemetry)說明測試用覆寫。`zcu_lab/kickstart/` 只建立 entry、components 與 aliases，不組裝模擬資源。Startup 與 kickstart 各自維護 `entry-template.yaml`，不先抽成共用範本；[FTF 啟動步驟](../../zcu_lab/simulation_envs/FTF/README.md#建立-entry-與啟動)說明如何建立或重開工作 entry。

**依據。** 使用者 2026-10-13、2026-10-14 裁定 Python 組裝、preset 用 YAML 調參，以及回傳已組好的資源以解耦 GUI，見[10-13 的未決事項與 10-14 接替](../discussions/2026-10-13-simulation-environment-ftf-preset.md#當時未決與-10-14-接替)。使用者 2026-10-16 採用固定能力規格，移除額外的 board 包裝。使用者 2026-10-21 裁定不過早共用範本；2026-10-26 裁定以工作副本調參，single、six 沿用 FTF 的方式。

## 獨立模擬的組裝與清理

**規則。** 安裝 `zcu-tools` 即可獨立模擬。組裝者呼叫模型工廠取得相配的 SoC、`soccfg` 和裝置，不必建立 GUI、Experiment 或 RunContext。Program 作者經 [`SimulationAcquireMixin` 的編譯與接線入口](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)取得同一套取數契約。兩個入口分開，Program 不必知道模型如何建立。

Builder 在成功回傳前負責清理。獨立使用不必手動關閉：現有後端的記憶體與 OpenCL 資源等到沒有人引用環境、SoC 或 binding 才回收，單次 acquire 結束不關閉。需要確定釋放時機才在取數結束後呼叫 `env.close()`，一次等完 warmup、釋放後端並關閉剩餘 drivers。即使釋放後端失敗，仍關閉這些 drivers。若後端持有程序外可見資源，由實際持有者登記 finalizer，不能掛在 bundle 上：caller 可能丟掉 bundle，仍保留 `env.soc`。實體 driver 由接收方關閉。[Environment ownership](../../lib/zcu_tools/simulators/README.md#environment-ownership)列跨 Notebook cells 重用與顯式關閉的用法。

GUI 成功接手 SoC 後持有其 release；成功 register 的 driver 移出環境管理器，交給 GUI，不以 `on_close` 重複清理。如此 SoC 與 driver 都由使用它們的一層管理。[ADR-0064〈啟動腳本交付的資源歸 GUI〉](0064-process-startup.md#啟動腳本交付的資源歸-gui)管所有 startup 的交付；[ADR-0076〈單名稱 registry〉](0076-device-activity-and-readback.md#單名稱-registry)管 driver 身分與註冊。這項接手規則不承諾失敗時回滾。

**依據。** 使用者 2026-12-04 接受兩個入口，見[獨立使用與 QICK 邊界的討論](../discussions/2026-12-04-native-qick-simulation-boundary.md)。使用者 2026-12-10 裁定無須預設手動關閉、顯式關閉時一次全關，並裁定所有 startup 交付的 SoC 與 driver 歸同一層。

## 顯式 cfg 與裝置環境

**規則。** 一次執行使用明確選定的環境。GUI 從 startup、Notebook 從 caller 取得匹配的 SoC、`soccfg` 與裝置，不從實驗 cfg 推測環境或建立第二份板卡設定。模擬與實機共用 cfg 的入口；[ADR-0069〈顯式 cfg 與裝置環境〉](0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境)定義 `CfgEnv` 與 `make_cfg` 的分工，[ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)管模擬參數不能從上層另開入口的限制。

**依據。** 使用者 2026-10-14 裁定 builder 回傳環境，由呼叫端採用，不將模型組裝交給前端；見[早期環境方案的 10-14 接替](../discussions/2026-10-13-simulation-environment-ftf-preset.md#當時未決與-10-14-接替)。

## GUI simulation workers

**規則。** 一般 GUI 模擬由 startup 顯式選多核，有餘裕時留一核給主機。這是使用端的資源策略，不更改工廠、Engine 的預設，也不套用到測試或研究。FTF GUI startup 要求背景 CPU 準備與可用時的 GPU 預編譯，避免把所有編譯成本留給首次取數。準備不執行 acquire。工廠不等背景工作才回傳；binding 在首次需要時等通用 ready 訊號，準備失敗仍可按需編譯。

[Lab workers 與 startup preparation](../../zcu_lab/simulation_envs/README.md#workers-與-startup-preparation)列 GUI、Notebook 與直接呼叫的差異；[FTF startup preparation](../../lib/zcu_tools/simulators/ftf/environment/README.md#startup-preparation)列覆蓋範圍、失敗狀態與何時等 ready。

**依據。** 使用者 2026-11-16 裁定一般 GUI 模擬採多核，包括所有 lab 物理模擬環境。2026-11-18 裁定 FTF GUI 啟用背景 CPU 與可用的 GPU 準備，見[FTF 預編譯取捨](../discussions/2026-11-18-ftf-gpu-dop853-backend.md#當時的-replay-與暖機決定)。

## 每輪輸入

**規則。** Program 每次 acquire 固定一份 `AcquireRequest`；環境在每輪執行前捕捉 `EnvironmentSnapshot`，記當下裝置值及可辨認的模型與校準身分。`zcu_tools.simulate.boundary.RoundRequest` 把兩者和輪次交給 backend。不能在準備階段提前凍結，也不在 ADC getter 重讀：正常的 round hook 改動 DC 後，下一輪得看到新值。同一 acquire 仍執行已編譯的 sweep；不同 DC 輪的平均是混合條件的平均，不自動新增 flux 軸。這不重載 YAML、不重編譯 cfg，也不繞過 [Measure 的外部操作放行與 lease](0066-operation-lifecycle.md#問題與決策)。[ADR-0094](0094-simulation-readout.md#固定訊號契約與重現)〈固定訊號契約與重現〉接續說明訊號與抽樣身份；[Program 模擬數值契約](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)記 snapshot 與 hook 的接點。

物理模型每個 shot 從明示的初態開始，不承接前一 shot、round 或 acquire 的量子態。Shot 內的 idle 仍演化；reps 之間的 relax delay 不積累殘留激發，也不形成跨 shot 的穩態。[FTF 物理模型的初態](../../lib/zcu_tools/simulators/ftf/physics/README.md)說明耦合 DC 基底的 Gibbs 態與共同溫度。

Single、six fluxonium 與 FTF 若啟用損耗漂移，依模擬時鐘在 acquisition 開始時抽一次有效損耗，整次取數共用；DC 仍逐輪捕捉。牆鐘等待自然計入，只有完成的 round 補入牆鐘尚未經過的物理時間。`zcu_tools.simulate.drift.LogOU` 負責純數值，`zcu_tools.simulators.single_fluxonium.config.schema` 負責共用設定。各環境接上時鐘、凍結損耗；six 用 `zcu_tools.simulators.single_fluxonium.environment.drift` 的逐設備漂移實作，FTF 重用該模組的 truth 記錄。[Single 的漂移契約](../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#coherence-drift-and-simulated-time)、[six 的逐設備漂移](../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md#independent-coherence-drift)及 [FTF 的漂移契約](../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)各列時計、抽樣與 truth 輸出。

Truth 與 debug capture 不進 Run、Labber、MCP 或 GUI。量測 agent 從 I/Q 取得初值、估計及裁定的依據。這些估計可供後續量測使用，不直接改寫模型真值。只有在使用者為 debug 明確授權的任務，才讀模型真值及其推導量；每輪和交付把這些數字標為 debug 對照，不當成量測結果。這是操作規則，不是本機檔案的存取控制。維護者診斷模型的介面另見[〈Debug 接線〉](#debug-接線)。

**依據。** 使用者 2026-10-13 接受各 shot 獨立及熱初態，2026-10-14 接受每輪快照以支援輪間 DC 變動，2026-11-19 限制量測 agent 讀真值的用途。漂移實作的 owner 分工為代裁，使用者同意記錄，未覆核分工本身。

## FTF Stop 用合作式檢查點，設計上 5 秒內

**規則。** FTF 使用合作式取消。以正常參數下相鄰查詢的工作區段不超過 5 秒為放置檢查點的目標；不設強制 timeout 或延遲 gate。環境推進投影鏈時查詢，Evolution 在自己的規劃與執行邊界查詢，binding 在 pacing 等待時查詢。只有當輪必須交付 raw 時，ADC 才借用該輪取消查詢，見 [ADR-0094](0094-simulation-readout.md#integrated-raw)〈Integrated raw〉。發佈、入帳、保留上一完成輪及零輪判定，見 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)規定。

[FTF Cooperative Stop](../../lib/zcu_tools/simulators/ftf/environment/README.md#cooperative-stop)列實作接點及冷快取等覆蓋限制。歷史診斷見 Git `15f1ba46a:docs/adr/0078-evolution-module-boundary.md`〈FTF Stop 用合作式檢查點，設計上 5 秒內〉：改用投影鏈前的非排他診斷未達整體目標，當次切換後未重新量端到端。局部檢查不證明端到端時延；啟動準備等待沒有 Stop 查詢，冷 raw 的區段也可能超過目標。

**依據。** 使用者 2026-11-21 裁定設計目標，見[為何不用強制上限](../discussions/2026-11-21-ftf-stop-checkpoints.md)。具體檢查點與覆蓋清單由 designer 代裁，使用者未覆核；當輪必要 raw 的取消與發佈條件由使用者 2026-11-22 覆核，見[必要 raw 與 Stop 的討論](../discussions/2026-11-21-required-raw-stop-publication.md)。

## Debug 接線

**規則。** 診斷工具走各模擬器共用的具名介面；模型特有資料放擴充欄位。環境附上模型與 round 脈絡，數值層記實際輸入與選路。工具讀當時的 dump 定位問題。Acquire 與 round 可引用同一份錄製內容，但重現需要的模型、波形與設定必須可從錄製資料取得，不可只留會被覆寫的路徑。缺資料就補 manifest，不為除錯重算整段或保留舊 kernel。這是維護接縫，不是對外格式相容的承諾，也不是量測 agent 讀真值的許可。

直接以 `ModelSource` 呼叫 Engine 時，用 [Engine capture](../../lib/zcu_tools/simulate/evolution/README.md#engine-capture)錄製數值輸入。它不含未執行的前端和讀出耗時，也不是[完整的 ADC 取樣紀錄](0094-simulation-readout.md#固定訊號契約與重現)。[環境的 Debug capture](../../lib/zcu_tools/simulators/README.md#debug-capture)列各環境的 manifest、檔案與記錄範圍；[Acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)列計時及彙總。量測版本與 dirty 標誌由 caller 提供，library 不執行 Git，見[實測數字的來源裁定](../discussions/2026-11-22-stale-measured-numbers.md)。

**依據。** 使用者 2026-11-16 裁定共用調試介面，供模擬器維護者定位與驗證問題。其中一個例子是[當時共用欄位與模型擴充的 telemetry 方案](../discussions/2026-11-16-shared-acquire-telemetry.md)。使用者 2026-11-18 裁定優化不必遷就私有重播格式，以 dump 保留實際計算脈絡，見[移除私有重播的取捨](../discussions/2026-11-18-remove-private-replay.md)。使用者 2026-11-22 裁定量測工具提供版本與工作樹狀態。
