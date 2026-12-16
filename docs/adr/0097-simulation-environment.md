---
status: accepted
---

# 0097 — 模擬環境的組裝與每輪輸入

## Python 是環境入口，preset 的 YAML 是參數

**規則。** 呼叫端用可信 Python 組合模型、backend、binding、路由與裝置。Builder 回傳具名的 `zcu_tools.simulators.environment.SimulationEnvironment`，不接收 GUI controller。GUI 透過一般啟動介面裝上資源，不解析模型，也不按描述重建 backend。公開 `description` 不含模型真值。[ADR-0064〈Measure 啟動腳本〉](0064-process-startup.md#measure-啟動腳本)管理腳本選擇與信任邊界。環境入口不再加一層 DSL、registry、設定繼承、自動探索、熱載入或 sandbox：拓樸與模型要能組合不同實作，固定欄位不足以描述它們。

Preset loader 擁有 YAML schema，載入模型、數值設定及裝置初值。裝置初值只在啟動套用；YAML 不覆寫 [Program 編譯結果提供的當次脈衝、掃描與量測要求](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。FTF 由 Python 呼叫端提供相容的板卡設定，工廠按該設定組成 SoC。工廠入口及錯誤見 [FTF 環境〈從編譯控制到數值輸入〉](../../lib/zcu_tools/simulators/ftf/environment/README.md#從編譯控制到數值輸入)。模型 YAML 指定模型如何接通道，不推導或覆寫板卡的 clock、DDS、通道類型或記憶體能力。FTF 執行期的[板卡時鐘與通道換算](../../lib/zcu_tools/simulators/ftf/environment/README.md#control-conversion)、[ADC 頻帶與取樣](../../lib/zcu_tools/simulators/ftf/environment/README.md#readout-and-sampling)與 [lab 樣板的通道配對](../../zcu_lab/simulation_envs/FTF/field-guide.md#generatoradc-與-entry-接線對照)分開維護；[FTF loader](../../lib/zcu_tools/simulators/ftf/config/README.md)列模型欄位、驗證及錯誤位置。一般 Python 檔入口的 [`load_environment` 契約](../../lib/zcu_tools/simulators/README.md#environment-ownership)與 FTF 直接呼叫工廠是兩種接線方式。

`zcu_lab/simulation_envs/` 放 lab startup 與調參入口。使用者與 agent 調參時直接改 YAML 工作副本，不用程式覆寫代替操作。測試可經啟動或工廠參數暫時覆寫本次設定，不改工作副本。納入 Git 的樣板不是找不到工作副本時的 fallback。[FTF 啟動檔案](../../zcu_lab/simulation_envs/FTF/README.md#模擬環境)說明缺檔處置；[效能診斷如何關閉補等](../../zcu_lab/simulation_envs/README.md#關閉補等與-telemetry)說明測試用覆寫。`zcu_lab/kickstart/` 只建立 entry、components 與 aliases，不組裝模擬資源。Startup 與 kickstart 各自維護 `entry-template.yaml`，不先抽成共用範本；[FTF 啟動步驟](../../zcu_lab/simulation_envs/FTF/README.md#建立-entry-與啟動)說明如何建立或重開工作 entry。

**依據。** 使用者 2026-10-13、2026-10-14 裁定 Python 組裝、preset 用 YAML 調參，以及回傳已組好的資源以解耦 GUI，見[10-13 的未決事項與 10-14 接替](../discussions/2026-10-13-simulation-environment-ftf-preset.md#當時未決與-10-14-接替)。使用者 2026-10-16 裁定 SoC 和 `soccfg` 不加一層 board 包裝，模型設定不覆寫板卡能力。使用者 2026-10-21 裁定不過早共用範本；2026-10-26 裁定以工作副本調參，single、six 沿用 FTF 的方式。

**FTF 板卡入口的依據。** 使用者 2026-12-15 裁定，未找到既有使用者裁定時，以現行程式校正文檔。

## 獨立模擬的組裝與清理

**規則。** 安裝 `zcu-tools` 即可獨立模擬。組裝者呼叫模型工廠取得相配的 SoC、`soccfg` 和裝置，不必建立 GUI、Experiment 或 RunContext。Program 作者的取數邊界見 [`SimulationAcquireMixin` 的編譯與接線入口](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)。

Builder 在成功回傳前負責清理；回傳後由持有者管理。獨立使用不要求手動關閉，也不在單次 acquire 後關閉；需要確定釋放時機，由呼叫端在取數結束後要求一次釋放後端與剩餘 drivers。即使釋放後端失敗，仍關閉這些 drivers。若後端持有程序外可見資源，由實際持有者登記 finalizer，不能掛在 bundle 上：caller 可能丟掉 bundle，仍保留 `env.soc`。實體 driver 由接收方關閉。[Environment ownership](../../lib/zcu_tools/simulators/README.md#environment-ownership)列跨 Notebook cells 重用與顯式關閉的用法。

模擬 startup 依 [ADR-0064 的資源交付規則](0064-process-startup.md#啟動腳本交付的資源歸-gui)移交 SoC 與成功註冊的 driver；移交與清理的操作見 [Simulators〈Environment ownership〉](../../lib/zcu_tools/simulators/README.md#environment-ownership)。[ADR-0076〈單名稱 registry〉](0076-device-activity-and-readback.md#單名稱-registry)管 driver 身分與註冊。這項接手規則不承諾失敗時回滾。

**依據。** 使用者 2026-12-04 接受兩個入口，見[獨立使用與 QICK 邊界的討論](../discussions/2026-12-04-native-qick-simulation-boundary.md)。使用者 2026-12-10 裁定無須預設手動關閉、顯式關閉時一次全關。

## 顯式 cfg 與裝置環境

**規則。** 一次執行使用明確選定的環境。GUI 從 startup、Notebook 從 caller 取得匹配的 SoC、`soccfg` 與裝置，不從實驗 cfg 推測環境或建立第二份板卡設定。模擬與實機共用 cfg 的入口；[ADR-0069〈顯式 cfg 與裝置環境〉](0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境)說明 Notebook 呼叫端如何直接建立 typed cfg 並交給 Run，[ADR-0086〈支援格與模擬器邊界〉](0086-simulator-charter.md#支援格與模擬器邊界)管模擬參數不能從上層另開入口的限制。

**依據。** 使用者 2026-10-14 裁定 builder 回傳環境，由呼叫端採用，不將模型組裝交給前端；見[早期環境方案的 10-14 接替](../discussions/2026-10-13-simulation-environment-ftf-preset.md#當時未決與-10-14-接替)。Notebook 的 cfg 入口以現行程式為準，依上述 2026-12-15 裁定校正。

## GUI simulation workers

**規則。** 一般 GUI 模擬由 startup 顯式選多核，有餘裕時留一核給主機。這是使用端的資源策略，不更改工廠、Engine 的預設，也不套用到測試或研究。[Lab workers 與 startup preparation](../../zcu_lab/simulation_envs/README.md#workers-與-startup-preparation)說明 GUI 和 Notebook 的保留核心策略，以及工廠預設從哪裡查。

**依據。** 使用者 2026-11-16 裁定一般 GUI 模擬採多核，包括所有 lab 物理模擬環境。

## 背景編譯

**規則。** GUI startup 建好物理模擬環境後明示啟動背景編譯，避免第一次 Run 承擔全部編譯時間。工廠不自行啟動編譯，從呼叫端就看得出在哪一步開始。編譯由程序共用的子程序執行，GUI 啟動與程式關閉都不等待它編完。它只填磁碟快取，不碰裝置、RNG 或 Engine。`simulate` 擁有要編譯的目標，`simulators` 擁有啟動與等待。

Acquire 在取得許可後、取用 RNG 序號前等編譯結束；binding 的等待和失敗契約見 [Program Simulation〈Admission 與背景編譯〉](../../lib/zcu_tools/program/v2/simulation/README.md#admission-與背景編譯)。Stop 只放棄這次 acquire 的等待，不停編譯。編譯失敗不擋 Run，缺的部分仍按需編譯。子程序由同一程序的環境共用，所以 `env.close()` 不等待也不終止它。狀態、等待方式與程序結束時的行為見 [Simulators〈Background compilation〉](../../lib/zcu_tools/simulators/README.md#background-compilation)；[FTF startup preparation](../../lib/zcu_tools/simulators/ftf/environment/README.md#startup-preparation)列 FTF 另外編譯的 GPU 程式。

**依據。** 使用者 2026-12-15 裁定把介面綁在環境上，四個模擬器共用，並用子程序隔離編譯。這取代 2026-11-18 只在 FTF GUI 與 Notebook 用背景執行緒準備的做法，見[當時的 FTF 預編譯取捨](../discussions/2026-11-18-ftf-gpu-dop853-backend.md#當時的-replay-與暖機決定)。沒有採用的做法：

- 讓工廠收旗標：看不出何時開始編譯，每個工廠也得重複接受同一個旗標。
- 讓呼叫端傳保留態數：環境已持有這個設定，重傳可能編錯維度。
- 只補齊 FTF：其他三個環境仍由第一次 Run 承擔編譯。

## 每輪輸入

**規則。** Program 每次 acquire 固定一份 `AcquireRequest`；環境在每輪執行前捕捉 `EnvironmentSnapshot`，記當下裝置值及可辨認的模型與校準身分。`zcu_tools.simulate.boundary.RoundRequest` 把兩者和輪次交給 backend。不能在準備階段提前凍結，也不在 ADC getter 重讀：正常的 round hook 改動 DC 後，下一輪得看到新值。同一 acquire 仍執行已編譯的 sweep；不同 DC 輪的平均是混合條件的平均，不自動新增 flux 軸。這不重載 YAML、不重編譯 cfg，也不繞過 [Measure 的外部操作放行與 lease](0066-operation-lifecycle.md#問題與決策)。[ADR-0094](0094-simulation-readout.md#固定訊號契約與重現)〈固定訊號契約與重現〉接續說明訊號與抽樣身份；[Program 模擬數值契約](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)記 snapshot 與 hook 的接點。

物理模型每個 shot 從明示的初態開始，不承接前一 shot、round 或 acquire 的量子態。Shot 內的 idle 仍演化；reps 之間的 relax delay 不積累殘留激發，也不形成跨 shot 的穩態。[FTF 物理模型的初態](../../lib/zcu_tools/simulators/ftf/physics/README.md)說明耦合 DC 基底的 Gibbs 態與共同溫度。

Single、six fluxonium 與 FTF 若啟用損耗漂移，依模擬時鐘在 acquisition 開始時抽一次有效損耗，整次取數共用；DC 仍逐輪捕捉。牆鐘等待自然計入，只有完成的 round 補入牆鐘尚未經過的物理時間。`zcu_tools.simulate.drift.LogOU` 負責純數值，`zcu_tools.simulators.single_fluxonium.config.schema` 負責共用設定。各環境接上時鐘、凍結損耗；six 用 `zcu_tools.simulators.single_fluxonium.environment.drift` 的逐設備漂移實作，FTF 重用該模組的 truth 記錄。[Single 的漂移契約](../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#coherence-drift-and-simulated-time)、[six 的逐設備漂移](../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md#independent-coherence-drift)及 [FTF 的漂移契約](../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)各列時計、抽樣與 truth 輸出。

Truth 與 debug capture 不進 Run、Labber、MCP 或 GUI。量測 agent 從 I/Q 取得初值、估計及裁定的依據。這些估計可供後續量測使用，不直接改寫模型真值。只有在使用者為 debug 明確授權的任務，才讀模型真值及其推導量；每輪和交付把這些數字標為 debug 對照，不當成量測結果。這是操作規則，不是本機檔案的存取控制。維護者診斷模型的介面另見[〈Debug 接線〉](#debug-接線)。

**依據。** 使用者 2026-10-13 接受各 shot 獨立及熱初態，2026-10-14 接受每輪快照以支援輪間 DC 變動，2026-11-19 限制量測 agent 讀真值的用途。漂移實作的 owner 分工為代裁，使用者同意記錄，未覆核分工本身。

## FTF Stop 用合作式檢查點，設計上 5 秒內

**規則。** FTF 使用合作式取消。以正常參數下相鄰查詢的工作區段不超過 5 秒為放置檢查點的目標；不設強制 timeout 或延遲 gate。環境推進投影鏈時查詢，Evolution 在自己的規劃與執行邊界查詢，binding 在等待背景編譯與 pacing 時查詢。當輪 raw 何時借用取消查詢、入帳及零輪判定見 [ADR-0083 的 round 交付規則](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)；ADC 的合作式取樣見 [ADR-0094〈Integrated raw〉](0094-simulation-readout.md#integrated-raw)。

[FTF Cooperative Stop](../../lib/zcu_tools/simulators/ftf/environment/README.md#cooperative-stop)列實作接點及冷快取等覆蓋限制。局部檢查不證明端到端時延，冷 raw 的區段可能超過目標。

**依據。** 使用者 2026-11-21 裁定設計目標，見[為何不用強制上限](../discussions/2026-11-21-ftf-stop-checkpoints.md)。具體檢查點與覆蓋清單由 designer 代裁，使用者未覆核。

## Debug 接線

**規則。** 診斷工具走各模擬器共用的具名介面；模型特有資料放擴充欄位。環境附上模型與 round 脈絡，數值層記實際輸入與選路。工具讀當時的 dump 定位問題。Acquire 與 round 可引用同一份錄製內容，但重現需要的模型、波形與設定必須可從錄製資料取得，不可只留會被覆寫的路徑。缺資料就補 manifest，不為除錯重算整段或保留舊 kernel。這是維護接縫，不是對外格式相容的承諾，也不是量測 agent 讀真值的許可。

數值輸入的錄製見 [Evolution〈Engine capture〉](../../lib/zcu_tools/simulate/evolution/README.md#engine-capture)。固定 ADC 訊號的重現另見 [ADR-0094〈固定訊號契約與重現〉](0094-simulation-readout.md#固定訊號契約與重現)。[環境的 Debug capture](../../lib/zcu_tools/simulators/README.md#debug-capture)列各環境的 manifest、檔案與記錄範圍；[Acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)列計時及彙總。量測版本與 dirty 標誌由 caller 提供，library 不執行 Git，見[實測數字的來源裁定](../discussions/2026-11-22-stale-measured-numbers.md)。

**依據。** 使用者 2026-11-16 裁定共用調試介面，供模擬器維護者定位與驗證問題。使用者 2026-11-18 裁定優化不必遷就私有重播格式，以 dump 保留實際計算脈絡，見[移除私有重播的取捨](../discussions/2026-11-18-remove-private-replay.md)。使用者 2026-11-22 裁定量測工具提供版本與工作樹狀態。
