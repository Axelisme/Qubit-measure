---
status: accepted
---

# 0072 — 模組定位與依賴邊界

## 脈絡

原先 `zcu_tools` 的 15 個頂層 package 只有 7 條 import-linter contract。其他邊界靠文字約束，agent 容易把既有耦合當成先例，也不會主動寫 contract。

例如 `experiment/base.py` 的 `PersistableExperiment` 呼叫 `datafile`，卻自行處理 Labber 版面、讀回驗證、通道型別與 comment 編碼。當時能力模組也出現兩個循環：`resources → program → simulate → resources` 和 `resources → program → analysis → simulate → resources`。

使用者於 2026-10-04 的討論決定 package 定位。本篇規定各 package 的責任與依賴方向，由 `.importlinter` 檢查。尚未搬移或仍以 `ignore_imports` 記帳的項目列於〈債務〉。

## 決策

### 模組定位

**規則。** 新程式碼按責任放置。所有其他類別都不合，才放 `utils`。

| package | 負責 | 不負責 |
|---|---|---|
| `datafile` | Labber、`data.h5`、streaming、grouped 等量測資料檔；版面、讀回 schema 驗證、通道型別與 metadata 編碼 | 存檔位置與批次（[[0063]]）；實驗語意 |
| `device` | pyvisa 儀器定義與控制介面 | 實驗流程 |
| `program` | ZCU216／QICK 控制、模擬 SoC binding、板子 profile 到 QickConfig 的轉換，以及由檔案或記憶體建立 arb envelope | 參數及資產保存；不在 lib 存硬體時脈、channel 型別或數量 |
| `analysis` | 分析工具及模型自己的公開 renderer，使用與客製化由 caller 決定 | 檔案讀寫；實驗的圖形政策 |
| `plotting` | 具名 Figure、owner 更新機制、共用診斷圖 | 分析計算；lab 的 live 工具與格式 |
| `simulate` | 數值模擬、通用數值輸入與參考解 codec、`warmup_njit` 與宣告的編譯目標 | 讀取量測資料容器、裝置佈局或使用者環境參數；模型數值由 caller 提供 |
| `simulators` | 白噪音與具體物理模型的 environment、共用組裝、讀出規劃與背景編譯的啟動及等待 | 通用演化、ADC、bath、元件 Hamiltonian 等，這些留在 `simulate` |
| `resources` | 實驗領域資料容器與 YAML、JSON、CSV I/O；分析工作檔；waveform 資產命名、formula 語意與 NPZ 實體 I/O | 量測資料檔；program 執行機制；重複實作 waveform codec |
| `core` | 共用無狀態型別與格式，例如 `core.waveform_format` 的樣本驗證、雜湊、NPZ 及 opaque JSON recipe codec | 檔案 I/O、formula 語意、GUI、資源 scope 或硬體 |
| `cfg_model` | 配置 schema 與注入依賴契約；仍在原位置，見[共享核心](#共享核心-core-與-cfg_model) | 執行行為與 I/O |
| `utils` | 無法歸入其他類別的工具 | 已有 owner 的能力 |
| `progress_bar`、`qick_remote` | 進度列及 QICK 遠端能力 | — |
| `experiment` | 實驗介面、AxesSpec、RunRecord、RunContext、runtime 與註冊機制 | 檔案格式；具體實驗 |
| `gui` | 各 GUI app 的框架 | 具體實驗 adapter |
| `notebook` | Notebook 特化工具 | 通用分析；具體實驗 |
| `mcp` | 各 MCP 的框架 | 具體 recipe |
| `apps`、`mcp_servers`（repo 根目錄） | GUI 與 MCP 組合根，注入 lab 定義與 GUI module 名稱 | framework 與 lab 的可重用實作 |
| `zcu_lab`（repo 根目錄） | 具體實驗、recipes 與 GUI、Notebook 附件 | 離線遷移的對照與宣告，這些放 `migrations/` |

不依賴 Qt、也不持有 GUI 狀態的物件，GUI 以外的呼叫端也需要時：

- notebook、mcp 或下層能力模組需要的，放進它所屬的能力模組。
- 只有 GUI 與 GUI 以外的腳本、agent 或 `zcu_lab` 需要，而且服務某個 GUI app 流程的，放在該 app 的 `core` 子模組。`core` 不 import Qt、GUI state、session、controller、UI 或 GUI 錯誤型別，由 import-linter contract 檢查。

GUI remote 契約（`gui.remote`、`gui.app.<app>.remote`）由 [[0068]] 管轄，不適用這兩支規則。
已有自己的 Qt-free import contract 的 GUI 框架子模組，視同第二支的 `core`，目前是 `gui.form` 與 `gui.form_adapter`。

**例子。** 從板子 YAML 建 QickConfig 用 `program.load_soccfg`，已解碼的 mapping 用 `program.build_soccfg`。如果要查 FTF 或 single_fluxonium 某次演化的 Engine 輸入、逐列 routes、seed、每輪 DC、model identity 或當時有效設定，開 `numerics.debug_capture` 後讀 manifest。見[模擬器的 debug capture](../../lib/zcu_tools/simulators/README.md#debug-capture)。

Measure adapter 與在 MCP 程序執行的 lab recipe 共用 `gui.app.measure.core.FluxPickResult`，因為選線結果只服務 Measure 流程。
MCP bridge 共用的 framing 留在 `gui.remote`。CPMG recipe 使用 `gui.form_adapter.log_points.PositiveLogIntegerPoints` 定義對數間距的脈衝數。

**邊界。** 中性物件的放置是全 repo 的長期規則；GUI remote 契約由 [[0068]] 管轄，已有 Qt-free import contract 的 Form 框架子模組視同 app 的 `core`。
需要更多除錯資訊就補 manifest，不為了重播重建舊數值路徑。設定與機制的分工見[下一節](#框架機制與模型參數)。

**否決的選項。**

- 只在本次搬移使用中性物件的放置規則。後續新增的中性物件仍會缺少共同準則。
- 要求本次一併清理全庫既有違例。全庫邊界整理不屬於腳本能力的補齊，另案處理。
- 把所有中性物件放進下層能力模組。只服務 app 的規則會反向耦合到下層。
- 把所有 GUI 衍生的中性物件放進 app 的 `core`。Notebook 等下層呼叫端不能匯入 GUI，便無法使用共用 alias 表。
- 把與 app 無關的 remote 傳輸層搬到新下層模組。這會改掉 [[0068]] 指定的傳輸 owner，GUI 呼叫端也要改匯入路徑。
- 把 remote 契約全部搬出 GUI。Measure remote 型別依賴 Measure app 的 adapter 型別，搬走會讓下層反向依賴 app。
- Recipe 改用一般 Pydantic model 與 recipe 自訂的 log points 型別。這會重複既有型別，也可能改變 MCP 輸入 schema。
- 把 Form 框架搬進能力模組。這會改動 100 多個表單檔，也與 [[0065]]、[[0073]] 規定的 Form owner 分工衝突。

**依據。** Package 定位出自 2026-10-04 的使用者討論，原始討論未入庫。2026-11-18，使用者：「你需要的资讯应该本身就在 dump 的结果里了。如果你会需要 replace 多余的资讯、多余的算法，那就是你 dump 的资料不够多嘛。」見[移除 private replay](../discussions/2026-11-18-remove-private-replay.md)。

使用者 2026-12-12 裁定。談到把只服務 GUI app 流程的中性物件移到其他模組時，使用者指出：「丢到其他模块可能会让跨模块耦合变得比较严重。」原始討論未入庫。

### 框架機制與模型參數

**規則。** 框架提供機制和最簡單的範例，不硬編模擬參數。Caller 以獨立 YAML 提供板子 profile，`zcu_tools.simulators` 擁有具體物理模型。

**例子。** `white_noise` 是最簡單的框架範例；編譯所需的板子設定從[呼叫端 YAML](../../lib/zcu_tools/program/v2/README.md#呼叫端-yaml-編譯設定)取得。

**邊界。** 具體模型不為了提供範例搬入框架。配置值不因 lib 提供讀取或編譯機制而變成 lib 的常數。

**依據。** 2026-11-01，使用者：「框架應該只有機制本身以及最簡單的範例，比如white_noise，絕對不可以hardcode參數」。回答板子 profile 的來源「b，模擬器就是要能設定模擬參數」，回答具體物理模型的位置「A」。原裁決未附入庫討論，見 Git `53a726c3d`。

### 模擬器是封閉的子模塊，模型由使用方聲明

**規則。** `simulate` 不 import 其他 `zcu_tools` package，其他 package 可以依賴它。前端與 environment 共用的 acquisition 邊界型別歸 `simulate.boundary`。`simulate` 提供聲明模型的介面，使用方負責裝置組合。模擬器量測工具與測試只依賴模擬器並接收模型聲明；量真實模型時，由使用方的入口注入，工具不 import 具體模型。

**例子。** Caller 以 `ModelSource` 注入 `build: Callable[[FluxLevel], SecularModel]`。`SingleFluxoniumModel`、transmon 和 resonator 模態 builder 只接物理參數，留在 `simulate`；FTF 耦合與 resonator 配置、six 路由由 `simulators` 定義。邊界資料與 Numba 快取細節見 [Acquisition boundary](../../lib/zcu_tools/simulate/README.md#acquisition-boundary) 和 [Numba machine-code cache](../../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)。`simulate` 自行解析快取根目錄，規則與 `utils.cache.user_cache_root` 相同，封閉不改快取位置。

**邊界。** 測試用的兩能階等合成模型可隨 `simulate` 的測試放置。三個 environment 不共用基底或 acquire 流程，只共用中性的 telemetry writer、欄位型別與 evolution 錄製 buffer。FTF 的腔記憶和 six 的 scatter 不做成可選 hook，見 [ADR-0078〈模擬器帶通用調試介面〉](0078-evolution-module-boundary.md#模擬器帶通用調試介面)。C19 仍禁止 `core` import `simulate`，舊 `core.simulation` 不留 re-export；`simulate-closed` 連間接 import 也檢查，不設 `ignore_imports`。新增頂層 package 時同步加進清單。`simulators` 組合板子、程式與裝置介面，但不依賴 Experiment 或 GUI。`simulator-environments-no-host` 禁止直接與間接依賴。不改[工具與測試不讀使用者環境參數的規則](#使用者空間的依賴原則)。整包獨立仍是[草稿方向](draft/simulator-standalone-package.md)。

**依據。** 2026-11-15，使用者：「先告訴你，我預計將模擬器功能獨立出zcu_tools成獨立的package，後者依賴前者，目前作為封閉子模塊可以」。對模型位置答「C，模擬器應該提供一個方法讓使用方透過繼承或是組合或是依賴注入的方式讓使用方聲明模型」，對 `SingleFluxoniumModel` 的位置答「1A」，對原則與真實 FTF 量測的推論答「A」。見[模擬器封閉成子模塊](../discussions/2026-11-15-simulator-closed-submodule.md)與[搬遷順序](../discussions/2026-11-17-simulate-closure-expand-order.md)。

### 真實 acquire 與模擬邊界

**規則。** 真實硬體 acquire 不執行模擬。原生 QICK v2 `AveragerProgramV2` 與 repo 的 `MyProgramV2` 都只經 `SimulationAcquireMixin` 接入模擬。Program 的模擬專用邏輯、參數與型別留在 `program.v2.simulation`。拿掉 `SimulationAcquireMixin`，Program 不留任何模擬邏輯、參數或型別；docstring 說明模擬時的行為可留；lab 不傳模擬專用參數給 Program。模擬環境依自己的接線與編譯所得的 generator 事件決定路由。

**例子。** `request_round_time_s` 移進 `program/v2/simulation/`，只供模擬 binding 使用，見 [ADR-0084〈模擬 round 時長〉](0084-simulation-integer-time-base.md#模擬-round-時長)。`charge_requirements` 刪除，STIRAP 用同一個 `Schedule.run_acquire_summed` 呼叫在 FTF 或 Single-fluxonium 取數。編譯所得的 Pump 與 Stokes 事件已有 generator、載波與 envelope。模擬環境用這些事件與自身接線運算，不從脈衝名稱推斷角色，見 [Single-fluxonium 的完整時間軸](../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#complete-timelines)。Import contract 守住 Program 其他模組不直接 import 模擬套件。

**邊界。** `program-simulation-imports` 禁止 `zcu_tools.program` 在 `zcu_tools.program.v2.simulation` 之外直接 import `zcu_tools.simulate` 或 `zcu_tools.simulators`，包括兩者的子模組。既有 [`framework-no-simulators`](#分層) 不變，整個框架仍不得依賴 `zcu_tools.simulators`，mixin 也不例外。直接 import 檢查不取代執行路徑的審閱。環境仍檢查 generator 與 ADC 路由，operator 仍核對實機接線。Experiment 的 Run provenance 不辨認模擬 SoC，也不讀取模擬 binding。Lab 用 `simulate.fluxonium` 做物理擬合不屬於 Program 的模擬邏輯。

**依據。** 2026-10-26，使用者：「我不太希望真实 acquire 还会走模拟的模块。」2026-11-22，使用者：「据我所知啦，模拟器这个功能啊，应该只局限在一个 mixin 内，也就是说，如果把这个 mixin 拿掉，我的 program 就没有模拟功能。这个是解耦的设计。」「我认为这两处可能有违背了我的设计理念。对我来说，只要把这个 mixin 拿掉，我的 program 就不会有模拟的逻辑存在了。」Designer 依 2026-11-23 的授權代裁，移除僅供模擬端驗證的線路要求，並用 import contract 守住 Program 邊界。使用者於 2026-11-23 追認做法並核准原則措辭：「0242採用建議」。比較與舊裁決見 [Program 的模擬邏輯只在 mixin 內](../discussions/2026-11-23-program-simulation-mixin.md)。

### 獨立模擬的組裝與清理

**規則。** `zcu-tools` 是安裝單位。呼叫方有兩個接入點：組裝端用模型的具名工廠取得 SoC、`soccfg` 與裝置，Program 作者透過 `SimulationAcquireMixin` 接入取數。板子 YAML 用 `load_soccfg(path)` 載入，已解析的板子設定用 `build_soccfg(mapping)`；這兩個函式不選模型、不連硬體。環境建好後不需要關閉。後端只持有程序內的記憶體與 OpenCL handle；沒有物件再引用環境、其 `soc` 或 binding 後，由 Python 的循環 GC 回收，程序結束時也會回收。`env.close()` 可選，呼叫時一次關閉全部：釋放後端，再關閉 `devices` 內所有 driver；後端釋放失敗也照樣關閉裝置。只關裝置時用 `env.devices.close_all_devices()`。GUI startup 以 `release=env.close` 把 SoC 交給 GUI，登記 driver 後從 `env.devices` 移出，不登記 `on_close`；GUI 卸載 SoC 時呼叫 `env.close()`，見 [ADR-0064〈啟動腳本交付的資源歸 GUI〉](0064-process-startup.md#啟動腳本交付的資源歸-gui)。只有程序外看得到的資源（真實儀器 session、子程序、shared memory、開啟的檔案）需要顯式關閉：真實 driver 由接收方關閉；後端若持有這類資源，由持有它的物件自行登記 finalizer，不掛在環境上。

**例子。** 同一 Notebook 環境可跨 cells 反覆取數，用完不必關閉。要在同一 kernel 重建大模型時，可先呼叫 `env.close()`，一次釋放舊引擎並關閉舊裝置。GUI 關閉時先卸載 SoC，由 `env.close()` 釋放引擎，再關閉已登記的 driver。

**邊界。** 範圍是 `simulators` 的所有環境與 `zcu_lab` 的模擬 startup，長期規則。不需要 Experiment、RunContext、GUI、另裝模擬套件或模型 registry。環境不追蹤裝置交接。`env.close()` 不取消進行中的取數，也不等待或終止同進程其他環境共用的編譯子進程；無後端資源可用空實作。單次 acquire 結束不自動關閉環境。釋放時機取決於循環 GC，需要確定時機時呼叫 `env.close()`。既有框架與模擬套件的 import 邊界不變。

**否決的選項。**

- 在 `SimulationEnvironment` 掛 `weakref.finalize` 或 `__del__`：環境只是 bundle，資源掛在 `soc` → binding → 後端。呼叫者保留 `env.soc` 而丟掉 `env` 時，finalizer 會關掉仍在使用的後端，且會在觸發 GC 的執行緒上等待 Engine lock。
- 由 startup 腳本同時持有 SoC 與 driver、GUI 只借用：與 GUI 擁有 driver disconnect／reconnect 的設計衝突，見 ADR-0076。
- `close()` 只釋放後端、裝置另關，或把它改名為 `release_backend()`：環境一次建立，就該一次關閉，只關一半不自然。
- `with env` 或 `try`/`finally` 包住使用範圍：使用者認為寫法不自然，且 Notebook 跨 cells 使用時無法包住。

**依據。** 2026-12-04，使用者：「我可以要求安裝zcu-tools，但模擬功能應該要能單獨使用。」「你建議的兩個接觸點我同意。」「是可以，雖然我傾向手動管理close，因為可能在jupyter notebook中跨cell使用env」。見[原生 QICK 模擬邊界的討論](../discussions/2026-12-04-native-qick-simulation-boundary.md)。使用者 2026-12-10 裁定改為不需關閉，理由是 SoC 與 driver 應歸同一層管：「从架构角度来看，应该两个要归同一个物件来管，或者是说同一个负责的层来管。」同日裁定 `close()` 一次關閉全部：「模拟环境应该是生成就是一口气生成全部，然后关闭就是一口气关闭全部」「单纯的 close 应该是全关的」。同日依 ADR-0064 的所有權規則，GUI startup 改以 release 把 SoC 交給 GUI。原始討論未入庫。當時的實測（`9ae012aa5`，實驗室 FTF 設定，單次取數）：丟掉所有引用並 `gc.collect()` 後，`soc`、binding、後端與 Engine 全部回收；強制 OpenCL 後不呼叫 close 直接結束程序，exit 0、stderr 無輸出。回歸測試：不關閉也回收見 `tests/simulators/*/environment/test_routing_controls.py`，`close()` 一次全關見 `tests/simulators/test_environment.py`。

### Mux PFB channel 查詢與 carrier selection 的 owner

**規則。** Program 擁有 QICK PFB channel assignment 的查詢；FTF 只做 event／carrier selection，不組 QICK register 結構或重做 folding 算式。

**例子。** `program.v2.mocksoc.pfb_channel` 用 caller 提供的 QickConfig 呼叫 QICK 公開的 `calc_ro_freq` 並取 `pfb_ch`。見 [program 的查詢契約](../../lib/zcu_tools/program/v2/README.md#呼叫端-yaml-編譯設定)。

**邊界。** Experiment 沿 C8、C9 依賴 program 取得查詢結果，不新增或放寬 import contract。

**依據。** 2026-10-31，使用者對 mux 濾波答「Mux的可以」。Advisor 依授權「1代理模式就都給你決定，我事後看就好」代裁 owner 分工，未見使用者覆核這項技術細節的紀錄。原裁決未附入庫討論，見 Git `5c15e701d`。

### Manifold 衰減模與分析診斷的 owner

**規則。** `simulate.fluxonium.coherence` 組 directional rate matrix 並計算所有衰減模。`notebook.analysis.t1_curve` 選主模、算次模佔比並標記圖表。

**例子。** Manifold forward 每個 flux 點回傳全部 `Mode`，以 signed amplitude 由大到小排列；`t1_curve` 取振幅最大的模作 model T1。局部型別、結果與失敗契約見 [coherence README](../../lib/zcu_tools/simulate/fluxonium/coherence/README.md) 和 [t1_curve README](../../lib/zcu_tools/notebook/analysis/t1_curve/README.md)。兩種 T1 的物理定義與共同單位見 [[0071]]。

**邊界。** Simulate 不選主模、不回傳 secondary fraction、不套非單指數標記門檻。C8 允許 notebook → simulate，C9 檢查無循環，不新增或放寬 contract。

**依據。** 2026-10-28，使用者：「我覺得工具就應該保持單純」。Advisor 復述為 simulate 回傳所有模、t1_curve 選主模並做診斷，使用者答「對」。原裁決未附入庫討論，見 Git `6a9341bc2`。

### 模擬損耗漂移的數值、設定與 truth owner

**規則。** `simulate.drift` 擁有純 log-OU 數值。`resources.single_fluxonium.schema` 擁有 single、six、FTF 共用的 `DriftParameter` 和 `CoherenceDrift`。Experiment 擁有設定編排、acquisition 開始的取值凍結與 truth log I/O。每個環境自己組 effective settings 和 loss streams。

**例子。** FTF 透過 `experiment.single_fluxonium.drift` 的 `LossRow` 和 `write_truth` 寫三個環境共用的 truth JSONL。Coupler 沒有的 q_ind／xqp 記為 null。FTF 不複製格式，也不建 single settings adapter。FTF 與 single-fluxonium 啟用 `numerics.debug_capture` 時，manifest 的 `metadata.effective_settings` 記錄觀察到的 round model identity 當時的設定，包括取樣後損耗；發布用對應的 round snapshot。

**邊界。** `LogOU` 只接 mean、sigma、tau_s 與 RNG，用 caller 提供的時間算精確轉移，不讀 YAML、clock 或檔案。見[純數值漂移](../../lib/zcu_tools/simulate/README.md#numeric-parameter-drift)。Truth 是模擬 acquisition 診斷，不進 Run record、GUI、MCP 或 Labber metadata。C8、C9 下仍是 experiment → simulate／resources，resources 不反向依賴 experiment。物理前提見 [[0078]]。

**依據。** 2026-10-27，使用者：「另外我想引入跨acquire的T1/T2漂移，這樣overnight量測才有意義」。Advisor 依本篇模組定位與使用者授權「B你可以自己開task，不用我看過」，於 2026-10-27 與 2026-10-28 代裁 owner 分工。未見使用者覆核分工的紀錄；2026-10-28 的「寫」允許記錄，未單獨追認細節。原裁決未附入庫討論，見 Git `257e8cc3a`。

### 實驗計算與 GUI 接線

**規則。** 各實驗在自己的 `core.py` 取數、分析與畫圖。Core 擁有擬合、逐 tone 計算、失敗隔離、結果型別和 `run` 的即時圖。`gui.py` 接線、解析來源、決定 writeback 與 operator guide。

Lab 回傳給 measure GUI 的 analysis 摘要最多隨掃描點數 O(log N)。數值 helper 可回完整結果，core 用它畫圖。摘要型別由數值 helper 的 owner 定義，GUI 不另定型別、不重算或重跑 fitter。

**例子。** Mux onetone core 只收每 tone 的 edelay 種子，回傳擬合與單 tone outcomes；adapter 選手動值、capture prior 或全域搜尋，記錄來源、解析 route prior 並決定 writeback。Mux flux 各 leaf 自己建 program 並跑 flux 迴圈，共用工具只算數值、設定 flux 和組 Result。Mux T1／T2echo 回傳本次模型擬合，比較替代壽命模型與疊圖由 `zcu_lab/workflows/common` 擁有。Local flux reset 用 lab 的範本組裝 `reset/pulse`，由 [gain](../../zcu_lab/v2/twotone/reset/flux/gain/guide.md) 和 [length](../../zcu_lab/v2/twotone/reset/flux/length/guide.md) 校準，重用 reset check，不新增框架 reset 型別或專用 check。讀出鏈統計量的定義放 `zcu_tools.analysis`，目前是 `readout_chain_stats` 的 49 維統計量；`readout_chain_t1` 只累加與存檔，MIST 要用同類統計量時用同一個定義，不另建一套。

**邊界。** 不呼叫其他實驗的 `run` 或 `analyze`，也不組假 source 或用旗標隱藏各 leaf 的取數。含 `core.py` 的實驗目錄不 import 其他實驗或其他家族的家族層模組；自己家族的 helper、`support` 及家族 `__init__.py` 匯出子實驗不受此限。Cfg、validator、分析選項、結果與摘要、本地小訊號轉換、GUI 選項及 review 文字留在使用它們的實驗或數值 owner；實驗只宣告用到的欄位，放在使用它的檔案。Cfg 不繼承其他實驗，原 validator 除另有裁決須保留。

共用資料分析進 `zcu_tools.analysis`；認得 lab 型別的放家族私有模組或跨家族的 `zcu_lab/v2/support`，單一家族的序列產生與查表留家族層。Helper 換 owner 不留 re-export。設定座標軸、標題與標籤，或畫線、點和誤差條時，在各實驗直接呼叫 Matplotlib。只在畫法一致、常見且複雜時共用繪圖 helper。Lab／support 不替多個實驗建分析圖；`onetone/freq`、`mux/onetone` 用 `support.resonator.fit_resonance` 的數值結果，在各自 Figure 決定何時畫、是否用 lib 模型的公開 renderer，不複製 renderer 或呼叫私有方法。Mux GE 各自逐 tone 用 `analysis.singleshot` 的 GE confusion 工具並畫圖。分類、population correction 與 confusion 數值同屬該 owner，只收明填選項；各 lab 實驗從自己的分析結果組 `GECalibration`，不傳 lab cfg；預設、存檔、GUI 文字及圖也留在實驗。介面見 [analysis README](../../lib/zcu_tools/analysis/README.md#子模組)與 docstring。

GUI 為 writeback 檢查有限值或整理摘要不算分析。發布前 `summarize_analysis` 拒絕任一攤平後超過 64 元素的 ndarray、list 或 tuple，raise `ValueError`，不截斷。小於 64 的 O(N) 資料仍不是摘要。隨掃描點數或 shot 數成長的陣列只在 `analyze` 內畫圖，不回傳。`RabiJointFitSummary`、`Centroid3Summary` 是小摘要。C8、C9、C15、C16 保護依賴方向，計算與接線的分工用直接審閱，不新增靜態內容測試。

**依據。**
- 2026-10-24，使用者：「怎麼會有分析寫在gui ,這是違規吧」「分析修正可以做」。
- 2026-10-30，對 T1／T2echo workflow 比較答「18A」；對 edelay 指出「這不對勁，聽起來像是adapter的邏輯漏進core」，答「A」。對共用分析圖說「不能獨立重複分析嗎？可以共用分析工具，但畫圖就有點超過了，不利於客製化」。對 flux reset 答「1A 2同意 3感覺復用reset/check就好？倒是reset/可以加一個flux_reset，4同意」，並對 lab 組裝與校準答「確認」。
- 2026-12-06，使用者：「画图的 helper 呢，请不要包装那些简单操作，比如说怎么坐标轴啊，或者是什么画线啊，那种东西用原生 Matplotlib 的写法。」「我说的是 Helper 是指说那种非常非常一致且。常见的复杂画图逻辑，简单的就直接 inline 就好了。」
- 2026-11-02，使用者：「為什麼會把很大的數據用json.dumps？這不合理」，裁定「summarize_analysis可以檢查結果的大小，太大就報錯。summarize請不要放隨著掃描參數成O(N)以上的結果。最多O(logN)」，對 64 元素與修改 core 答「64可以，CPMG選a，core」。同日對獨立取數答「a，我想討論的是initial_values與Form.default_input的定位問題」。
- 2026-11-12，使用者對各實驗獨立分工答「確認」，說「實驗間重複算是偶然耦合而不是實際耦合。」2026-11-12，對數值與繪圖分離及公開 renderer 例外裁定「接受」。2026-11-12，對 GE confusion 的 owner 與介面答「可以」。
- 2026-12-03，讀出鏈重做提案把 90 統計量的定義放在 MIST 也能使用的共用位置，使用者對整份提案答「D2，不用兼容，完全沒用過」。被否決的選項是 T1 與 MIST 各用一套定義：模擬比較中 T1 只再好 2–8%、溫度 3–12%，卻要維護兩套定義（研究工作檔未入庫）。
- 原裁決未附入庫討論；見 Git `2df4196e2`、`3a75e54ca`、`e94d0f30f`、`df5d654dd` 與 `a95315c32`。

### Two-tone 廣掃的選峰與窗口

**規則。** `twotone/freq` 暴露 Model type、Expected center 和 Min SNR。`analysis.fitting.spectrum.fit_spectrum` 以明填 `local_peak=True` 負責數值選峰與窗口。Lab 留下選項、IQ 投影與圖上的實際窗口標示，數值工具不讀 lab options。

**例子。** 同一廣掃有強 transition 與一個高度不到它 0.2 的弱 transition 時，可用 Expected center 選附近最高的局部極大值，而不因全譜 range 比例拒絕。中心空白時選最顯著峰。Min SNR 仍可拒絕弱峰；失敗回報候選數與門檻，不改擬合遠處強峰。預設 SNR 5 見 frequency guide 的[序列與設定](../../zcu_lab/v2/twotone/freq/guide.md#sequence-and-key-settings)；左右各六個半高寬、中點裁切但至少取最近六點的契約見[頻譜判讀](../../zcu_lab/v2/twotone/freq/guide.md#read-the-figures)。

**邊界。** 此 GUI 策略只適用於 `twotone/freq`。Notebook fluxdep 與 workflow calibration 不受影響。其他 caller 自行選擇門檻或窗口，不繼承 `twotone/freq` 的 GUI 選項。C8、C9、C15、C16 下仍是 lab → analysis。

**依據。** 2026-11-16，使用者：「你twotone/freq的算法不好，對於廣掃，多transition peaks是很常見的，gui控制應該只需要model type/expected center兩個就好。」並補充「取6個半高寬。其他門檻，如果預設可能會導致找不到峰，那要考慮曝露。」對保留 Min SNR、移除相對 prominence、其餘兩門檻固定為零答「A」。依使用者要求未另建討論快照，見 Git `e827dbecc`。2026-11-18，使用者過目說「我大概看了一遍，基本上是没问题」，但說明這類規則「并不算是裁决，而算是建议」。此實作是 agent 的選擇，只作參考先例，見 Git `1f4b16aa0`。

### 即時圖工具與機制

**規則。** Lib 擁有 Plots、FigureCollection、PlotHost、owner 更新與 lifetime。已顯示的圖不論即時或一次性改動，都經 `@plots.on_plot_thread`。Lab 共用支援套件的直接層擁有 live helpers、typed handles 與線圖、熱圖、非均勻熱圖、scatter 格式，不另建 plotting 子套件。實驗作者自己排 subplots、修改格式或擴充工具。

**例子。** `live_line(ax)` 掛在指定 axes，作者在 decorator 本體回傳 `line.set(xs, signals)` 的 changed artists。Show 前只修改 artists，不 refresh 或載入 ipympl。後續 `fig.show()` 或 `finish(present=True)` 呈現最新圖。Lifetime、deepcopy、artist 歸屬、refresh 及失敗行為見[原生 matplotlib 更新](../../lib/zcu_tools/plotting/README.md#原生-matplotlib-更新)；其他 live 工具和資料格式見 [lab 的即時圖工具](../../zcu_lab/v2/README.md#即時圖工具)。

**邊界。** Lab helper 在 caller thread 更新，不建圖、不加標籤或標題、不 refresh、不 present，也不綁 Plots lifetime。Helper 與 decorator 不登記 axes 或檢查佔用；共用 axes 由作者協調 artists、autoscale 和色階。混合回傳只 refresh 已呈現的圖；外來圖即使未呈現也拒絕。Notebook／Qt host 的 refresh 前提不變。Fluxdep 的非均勻底圖由專用 renderer `plotting.fluxdep.fit.plot_spectrum_backgrounds` 處理，不依賴 lab 工具；Singleshot 專屬分類圖留在 lab，Amp／Len Rabi 的 joint-fit 診斷圖由各自的 lab core 擁有，數值 owner 不搬動。[GE 模型 histogram](../../lib/zcu_tools/experiment/README.md#ge-模型診斷) 由 experiment 的 `fitting_ge_and_plot` 繪製，不屬於 Rabi joint-fit 診斷圖移入 lab 的範圍。獨立 liveplot plotter／backend、reference marker、錄影以及 LiveUpdate、字串圖名 draw 和舊 helper 均不再使用。依賴仍為 lab → plotting，由 C8、C15、C16 保護。

**依據。** 2026-10-24，使用者：「框架與機制留在lib可以，live_line的定位應該是工具，可按需求擴充，但放在lib裡很難改。以及liveplot模塊應該可以考慮刪除，我以為plotting已經取代他了。」2026-10-30，使用者：「畫圖採用建議，但名字叫live不太好懂」、「@plots.on_plot_thread好了，隱藏執行線程的機制資訊可能在某些時候造成難以發現的bug」和「我也傾向後者，live_line只是本地執行緒的」。2026-11-01，全實驗完成 owner 更新和 lab helper 遷移。原裁決未附入庫討論，見 Git `8ba70ea3b`、`0a56d4bac` 與 `f44a7c8e9`。

### 分層

**規則。** 五層由下到上排列。上層可依賴下層，下層不知上層。

1. 能力模組：`datafile`、`device`、`program`、`analysis`、`plotting`、`simulate`、`resources`、`core`、`cfg_model`、`utils`、`progress_bar`、`qick_remote`。
2. 實驗框架：`experiment`。
3. 前端框架：`gui`、`notebook`、`mcp`。
4. 使用者空間：`zcu_lab`、`scripts`，內容與結構由使用者決定。
5. 組合根：GUI 在 `apps/`，agent MCP 在 `mcp_servers/`。兩者同層、不互相 import，可依賴 `zcu_tools`，對 lab 只直接 import `zcu_lab.assembly`。MCP 以注入的 module 字串啟動 GUI，不 import GUI 組合根。

**例子。** `scripts/sync_data.py` 是獨立使用者入口，只把 checkout 交給 `utils.data_sync`。Rclone 傳輸不解讀量測資料格式或實驗容器，依[模組定位](#模組定位)由 lib 實作。C21 禁止 lib 反向依賴 scripts。

舊 Fluxdep spectrum collection 先備份，再用離線工具轉成 v3。操作員明確執行 `python -m migrations.upgrade_spectrums`。轉換和入口都在 `migrations/`，`scripts/` 不保留舊入口的 shim。共用工作檔 reader 只讀 v3，不 import 遷移模組。

**邊界。** `zcu_tools` 不 import `zcu_lab`；框架也不 import `simulators`，由 `framework-no-simulators` 檢查。`tools/` 對 lab 也只直接 import assembly，固定 Pareto 場景不 import lab。`migrations/` 可直接 import 舊資料所屬的實驗與元件。Tests 不依賴 `zcu_lab`、`scripts`、實驗流程或預設值。框架測試用最小合成 workflow／adapter，框架 UI 用 ComponentDriver。Review 檢查 import，必要時 grep，不暫移 lab 跑 pytest、不加 `ZCU_LAB` 環境變數或 import hook。

Lab 定義改動（含畫面）以 `experiment.probe` 分別驗 `run_stage`、`save_stage`、`analysis_stage`，各回具名結果。Run 和 analysis 回 PNG bytes，不寫磁碟、不串 e2e；save 寫 native `data.h5` 並 restore。三階段無 CLI。Agent 用 `synthesize` 與回傳 ArrayLike 的模型合成輸入，或用 `sample_iq_shots` 合成 raw IQ。Agent 看圖並記下判讀。Probe 與結果留 task scratch，不入庫為 durable 測試。API 與完成條件見 [offline experiment probe](../../lib/zcu_tools/experiment/README.md#offline-experiment-probe)及[測試文件](../../tests/README.md#ui-驗證)。

**依據。**
- 2026-10-12，使用者：「我給你一個判斷方法，如果我刪除zcu_lab測試會報錯，那測試就是寫錯了。」2026-10-16，改定查核方式：「算了，我認為不用真的測試ZCU_LAB移開後會不會出現錯誤。這中東西直接看有沒有import就好，偷偷做的在review也會被抓到，感覺是浪費時間測試」。Tests 不依賴 lab 的原則不變。原裁決未附入庫討論，見 Git `f63e7b3b4`、`1db0dd51f`。
- 2026-10-19，使用者：「不要把依賴放在scripts, 後者的每個檔案都該被理解為獨立腳本入口，需要用到的內容可以放lib裡」。原裁決未附入庫討論，見 Git `87b098d34`。2026-10-25，兩組合根的分層與注入裁決答「乙」，見 [[0068]]。
- 2026-10-30，使用者：「關於測試實驗定義的方式，用ui跑e2e有點太重量級了，我認為可以修改規則，透過建立context的方式測試run與analysis」，選「B」，即改驗收規則並提供共用 probe，各實驗只需提供實驗與 cfg。Durable lab 測試不在裁決範圍。2026-11-01，使用者：「run跟analysis本來就該分開測試，不要有e2e的測試」，stage-tests 見 Git `2f5e933c3`。原裁決未附入庫討論；[probe snapshots 討論](../discussions/2026-11-16-probe-snapshots.md)記錄了後續工具使用的邊界。
- 2026-12-06，使用者同意把 Fluxdep spectrum 的轉換與入口一起移入 `migrations/`：「那就移過去囉」。原始討論未入庫，見 [Fluxdep spectrum 升級歸屬討論快照](../discussions/2026-12-06-fluxdep-spectrum-upgrade-owner.md)。

### 使用者空間的依賴原則

**規則。** GUI、MCP 組合根和開發工具需要 lab 宣告時，只直接 import `zcu_lab.assembly`，不重組其內部定義。固定 optimizer benchmark 的核心 pulse 序列與每個場景的模型值由工具持有，不 import lab 或讀可變的 lab YAML。入庫且持續使用的模擬量測工具與測試不讀 `zcu_lab/simulation_envs/`；一次性研究可讀已提交的環境參數。

**例子。** `apps/measure.py` 用 `lab_definitions()`，不 import `zcu_lab.v2.twotone.freq.core`，lab 可在入口後調整實驗、元件、recipe 與 workflow 的佈局。[實驗 Run 牆鐘](../../tools/README.md#實驗-run-牆鐘)也只從 assembly 取得宣告。工具持有場景清單、FTF 設定及乾淨 point；每列開現行 Form 並派送 Controller Run。Lab 改標準 preset 或加 adapter 不會改場景；改已選實驗的 Form，工具會用新的 Form。

固定 optimizer benchmark 可重複核心序列以便直接閱讀，lab 改序列不會自動更新量表。量表有公開 program 編譯的場景、直接用 `SingleFluxoniumModel` 的單段場景，以及用公開 FTF 模型和多段 `TimelineBatch` 的 gate 場景。它們共用 producer CLI；固定設定、builder、`numeric_builder`、資源生命週期及路徑見 [Tools README](../../tools/README.md#fixed-scenarios-companions-and-reference-cache) 和 [Freeze numeric scenes](../../tools/README.md#freeze-numeric-scenes)。

**邊界。** `migrations/` 可直接識別舊實驗格式；若改成不同 lab 共用的框架，就改用 assembly。這不保證刪除 lab 後現有組合根仍可啟動，也不新增位置字串或 Python entry point 註冊。需要真實 lab 宣告的品質檢查仍走 assembly，不複製 lab。

凍結數值不入庫，各 worktree 共用 repo 快取，每筆 record 一檔。Git 只用 synthetic／real 兩份 index 釘住名稱和 hash，身份不含存放位置。Codec 由 `simulate.evolution` 擁有，只接顯式路徑，負責清單及單筆檔讀寫、hash 核對與原子發布；tools 解析 Git 位置和更新清單。數值不含 solver 或裝置 builder；producer 自持 `Scene`，每筆有入庫 builder，不依賴 tests 的案例。消費者和 tests 側參考解 producer 缺凍結檔就列 producer 指令並失敗，不 import producer 或 program 就地重建。重建不符釘住身份（包括 native thread 差異影響浮點末位）就停；必須明確更新清單並重算受影響的參考解。Report 用每筆的 `name`、`physical_sha256`、`oracle_sha256` 和 `metadata_sha256` 識別。參考解由 tests 經檔案交接，見 [[0078]] 與[開發工具的數值交接](#開發工具的數值交接)。

例外：family Pareto 的[共用特徵場景庫](0078-evolution-module-boundary.md#pareto-預設集合是共用特徵場景庫)把每列數值檔放進 git 的 `tools/data/family_pareto/scenes/`，成為預設場景來源；`--scene-cache` 照舊可覆寫。參考解仍留共用快取，缺件時在 Colab 重解，pin 不變。物理改變時重建一版。其他凍結數值照舊不入庫；存放與重建流程見 [family_pareto 資料](../../tools/data/family_pareto/README.md)。

**否決的選項。**（共用特徵場景庫的數值存放）
- 數值與參考解都留快取：快取遺失且重建對不上 pin 時，要重釘、重解，舊比較作廢。
- 數值與參考解都進 git：每版 repo 多約 9–10 MB，只省下罕見的快取遺失後約一天的重算。

**依據。**
- 2026-11-12，使用者：「我其實不樂意看到tool依賴zcu_lab，我認為你要測試，那就只複製最核心的pulse序列來模擬啊，又不需要整個experiment」。另說：「你這個工具的目的是對優化器做benchmark吧？那場景自然是挑選過的」、「而且這樣tool也能提高可讀性，我寧可重複也要提高可讀性」。
- 2026-11-14，使用者：「其实应该是 B， 因为我对这个 repo 的期望是，我把 [zcu_lab] 删掉，也可以正常运作。而 [zcu_lab] 是使用者自由的、控制的、写的、安排结构的模块。」並澄清：「我的意思是 ，Script 的定位与 [zcu_lab] 比较像，而 Tool 的定位是用于开发。我不确定该不该让它依赖 Lab。MCP 需要发现、实验，而也确实是需要一种正规的方法来宣告你有哪些实验。我不确定要怎么好的结合两者，让 MCP 尽量不依赖[zcu_lab]。」對註冊取捨說：「但是呢，我又不想把注册逻辑搞得太复杂，导致实作行数太多。有简单的方法吗？还是我就放弃？我就是让它可以依赖，但是只依赖局部的部分的档案。」對 assembly 入口和 migrations 例外答「好，甲」。引文以 `[zcu_lab]` 代替語音輸入的 lab 名稱。
- 2026-11-15，使用者：「但腳本也不應該依賴於我的模擬器環境參數設定，而是自己為每個場景設定的固定環境」，並界定範圍：「研究的话就没差，都可以用。但是如果你要持久的工具的话，麻烦请不要依赖于作者可能会改到的东西。」以上三日的比較見 [Lab 依賴邊界討論](../discussions/2026-11-14-lab-dependency-boundary.md)。
- 2026-11-16，使用者：「檔案大就請不要入庫，用類似快取的方式來減少重複計算，記得考慮跨worktree也能復用的方案」；對範圍與釘住方式答「1a 2a」，對共用快取提案答「R」。見[凍結場景存放](../discussions/2026-11-16-frozen-scene-storage.md)。
- 2026-11-22，使用者：「沒有，我還是覺得工具應該自備一份」。2026-11-23 對完整 Run 是否複製演化序列，使用者以維護為先，裁決「就照你的建议，以呼叫实验定义来聊就好了。」見[牆鐘工具量手選場景](../discussions/2026-11-23-curated-wall-time-scenes.md)。
- 使用者 2026-12-11 裁定共用特徵場景庫的數值檔入庫。原始討論未入庫。

### 開發工具的數值交接

**規則。** 量表 caller 擁有選取、reference preflight 與 check 的結束點。獨立 solver 和 cache producer 留 tests，量表只讀 reference，不求解。Check 與量測共用 `tools.family_pareto_reference`，呼叫公開 `reference_key` 與 `load_reference`，不重寫 key。它一次列出所有缺失的名稱與 key，整批成功才開始 policy 或 Engine。

`tools.family_pareto_results` 擁有結果型別、誤差、資格與 dominance；runner、report 和 summary 共用，report 不 import 執行入口。`tools.simulator_measurement` 管理 prepared session 的 mode transition、暖機、history 及 wall／process clock，`tools.paired_benchmark` 才擁有跨 worktree 的 controller、child、ABBA 統計與 telemetry 校準。

**例子。** `family_pareto.select_inputs` 交出工具 `Input` 與原 `FrozenRecord`，metadata hash 用公開 `digest`；預設從共用清單只選已宣告的 Pareto 名稱，讀 payload 前先查重與必需名稱。單列 profile 可顯式選取，但不當 family 去留證據。`family_pareto.measure_family` 提供獨立 reference，將 observations 轉回原量表 schema；計時只包一次 `routing.evolve`。來源、具名單選、批次 preflight、明確新增列與 exact name set 的契約見 [Freeze numeric scenes](../../tools/README.md#freeze-numeric-scenes) 和[共用清單與 Pareto 選集](../discussions/2026-11-17-pareto-selection-and-scene-append.md)。

**邊界。** 計時 owner 只接準備好的 session callbacks，不 import 場景 producer、solver 或 tests。建構、history reset、暖機、誤差與 telemetry 整理在 timer 外。Sample 建構拒絕負值、NaN 與 infinity；秒數為零原樣記，不補 epsilon 或重取，process CPU 不必小於 wall。

成對比較先確保兩側有相同 committed 工具；controller 走公開來源接縫和 solver-free codec，重用 prepared session，不設轉送層。Warm child 長駐、first／cold 每筆新 process；first 只量一筆，不套慢 family 協定或新增 owner API。Child 沿用外層獨占 runner 的 process group 和鎖。兩側各 clock 的 telemetry overhead 皆在各自 noise IQR 閉區間內才共同開啟。輸出保留原始區塊、reference 證據和完整 density 誤差；額外診斷不混入比值。細節見[共用計時](../../tools/README.md#shared-simulator-measurement)與[成對計時](../../tools/README.md#paired-engine-benchmark)。量測 consumer 不寫 records 副本、不保留舊 freeze helper 或 import producer。測試側 exclusion estimator 及唯一 caller 測試已退休，不留替代 module，不再由該處反向 import tools。

**依據。** 選取、寫入與角色分工見[共用清單與 Pareto 選集討論](../discussions/2026-11-17-pareto-selection-and-scene-append.md)、[成對 Engine 計時](../discussions/2026-11-16-paired-engine-timing.md)、[共用計時](../discussions/2026-11-16-shared-simulator-measurement.md)及 [[0078]]。淘汰的介面與理由見[量表 cache-only 遷移](../discussions/2026-11-16-family-pareto-cache-only.md)和 [Exclusion estimator 退休](../discussions/2026-11-16-exclusion-estimator-retirement.md)。

### Lab 定義與組合根

**規則。** Lab 擁有宣告與模組佈局。唯一入口 `zcu_lab.assembly.lab_definitions()` 回傳 frozen `LabDefinitions`，只取得宣告，不註冊 components、不開 entry、不啟動 GUI 或 MCP。Lab 從已安裝的 `zcu_lab` 與 `zcu_tools` 定位 package roots，並提供 reload 邊界和額外 logging namespaces。欄位見 [Lab 組裝與註冊](../../zcu_lab/README.md#lab-組裝與註冊)。Framework 的四個入口各自擁有只含所需欄位的 Protocol：

| 入口 | Protocol owner（省略 `zcu_tools` 前綴） | 欄位 |
| --- | --- | --- |
| Measure GUI | `gui.app.measure.lab.MeasureGuiLab` | `register_components`、`register_experiments`、`templates`、`workflow_attachments`、`catalog_reload_policy` |
| Fluxdep GUI | `gui.app.fluxdep.lab.FluxDepGuiLab` | `register_components`、`fluxdep_export_planner`、`fluxdep_experiment_types`、`recorded_flux_device` |
| Dispersive GUI | `gui.app.dispersive.lab.DispersiveGuiLab` | `register_components`、`dispersive_experiments`、`recorded_flux_device` |
| Measure MCP | `mcp.measure.lab.MeasureMcpLab` | `register_components`、`recipes` |

Lab 的 `register_experiments` 可接收選填 `record_source`，在 Registry 接受 Adapter 後交付該 key 和直接宣告常量或 factory 的模組。值與來源取自同一模組，不經 re-export、不讀 Run，也不另維護來源表。

**例子。** 三個 GUI 根解析 CLI、取 lab 宣告，用 `functools.partial` 綁 behavior 參數。Launcher 先建 logging，再呼叫 zero-arg factory，讓註冊與建構錯誤進 session log。`logging_namespaces` 直接取 lab tuple，不另設 Protocol。Fluxdep 根另外傳入 simulation database 目錄。`FluxDepGuiBehavior` 與 `DispersiveGuiBehavior` 都註冊 lab 元件，不在啟動時開 entry。Fluxdep behavior 另注入寫回 planner。註冊與建構錯誤原樣傳遞。API 見[程序 runtime](../../lib/zcu_tools/gui/README.md#process-runtime-runtimepy)。Measure MCP 用 `main(lab, *, gui_module)` 註冊元件及取 recipes。

[Registry key 路徑檢查](../../tools/README.md#registry-key-paths) 用 assembly 提供的 registrar 和真 Registry 核對一對一覆蓋。例如 ZigZag 的 gain 和 freq 是兩個 key，來源都是直接宣告兩個 Adapter 的 `zigzag_scan.gui`。

**邊界。** 來源 callback 只供開發工具查核。成功登錄後，來源問題和偏離命名慣例都只警告；來源不完整或無效時跳過整表比對。Lab 載入、factory 或登錄本身失敗仍是錯誤。Registry 和 Framework Protocol 不攜帶來源，啟動與 reload 仍只傳 Registry。框架的 pytest 使用合成 registrar，不載入 Lab。

Lab 與合成 lab 以結構符合 Protocol；`CatalogReloadPolicy` 由 measure owner 定義，供兩者使用。C16 禁止 framework import 具體 lab dataclass；C13 禁止 MCP 為分享 lab 型別新增 GUI import。也不把欄位搬進共用 framework lab package，否則不需要的入口會間接取得 measure catalog、workflow 或 fluxdep policy。`lab-assembly-only` 允許間接載入，不允許 `apps`、`mcp_servers` 或 `tools` 直接 import 其他 lab 子模組。新增 lab 直接子模組時補 `forbidden_modules`。組合根不重做 lab 組裝，仍決定本次程序的 project root 與 log 路徑。Measure 組合根也選擇 startup 腳本與 control port，見 [[0064]]。

**依據。** 2026-10-28，使用者：「認同這個建議」。原裁決未附入庫討論，見 Git `cbac6041d`；直接 import 邊界的後續討論見 [Lab 依賴邊界](../discussions/2026-11-14-lab-dependency-boundary.md)。2026-11-25，designer 提出[由成功登錄交付直接來源](../discussions/2026-11-24-registry-key-paths.md#後記來源隨成功登錄交付)。2026-11-26，覆核的方案保留此來源契約，但不把查核結果當成登錄門檻。使用者說：「S2報錯就超過了，警告可以，這是慣例而不是規則，是為了方便維護而不是提供阻礙。」見[實驗選單 key 路徑警告](../discussions/2026-11-26-registry-key-path-warning.md)。

### 使用者元件與模擬環境的放置

**規則。** `zcu_lab.components` 以 `base.py` 放基礎元件、共用欄位與 resonator wiring 型別，以 `qubit.py` 放共用 qubit 定義與轉換；Fluxonium、transmon、resonator、JPA 和 mux 各有子模組。入口顯式匯出並提供 `register_all()`，不在 import 時註冊。GUI／Notebook 共用的模擬參數與 startup 放 `zcu_lab/simulation_envs/`。每個 startup 與 kickstart 各持同目錄的 `entry-template.yaml`。

**例子。** Resonator 自宣告 `WiringSchema(ch, ro_ch)`；qubit 經 `QubitBaseSchema` 用 `QubitWiringSchema(ch, lo_flux_ch)`；JPA 與 current source 沒有通道讀取者就不宣告 wiring。Mux 用自己 schema 的 `gen_ch` 和有序 `ro_ch`，不從單 tone resonator 推導。有值時檢查 ADC 與 resonators 等長，unknown wiring 的契約見 [Components README](../../zcu_lab/components/README.md#wiring)。GUI 執行 caller 選定的可信 startup，不探索目錄；Notebook 可直接呼叫 `zcu_tools.simulators.ftf.environment.ftf(...)`，模型 YAML 與板子設定見 [Notebook 範例](../../notebook_md/demo/single_qubit.md#load-the-environment)。FTF 不設離線建庫入口。`zcu_lab/kickstart/<env>/` 只建 entry、元件參數及 alias，不連 SoC 或 device；改一份 template 只影響使用該腳本的新 entry。

**邊界。** `BuiltinComponent` 只給 `ext`、`module` 與 unsupported-field migration。C14、C16 禁止框架反向 import 使用者定義。Workflow 自組 program 並呼叫 runner，可沿用實驗 core 的 Cfg、Result 與 `AXES_SPEC` 存檔，不借用其他實驗的取數和分析。專屬 helper 留 workflow 目錄，共用 helper 放 `zcu_lab/workflows/common/`，不把客製需求放進 core 或 lib。`@recipe` 與 `@workflow` 同形；recipe 由 `zcu_lab/recipes` 顯式登記。Startup、recipe 和 workflow 的作者慣例見 [lab policy](../../zcu_lab/POLICY.md)。

**依據。**
- 2026-10-16，使用者：「比如components我希望除了基礎原件，其他的都是獨立的子模塊檔。」並確認「可以移到zcu_lab/simulation_envs/中嗎？2同意」。
- 2026-10-21，使用者：「3我希望startup腳本間獨立，而不是過早共用template」，並定目錄「既然都叫kickstart了，那我認為可以將envs/FTF改成kickstart/FTF」。同日較早的 workflow helper 放置方式已被下述裁決取代，原話見 Git `9b4b9812c`。
- 2026-10-23，使用者：「mux group的屬性沒有寫好，simulation/FTF 的startup忘了寫mux group的gen_ch，而ro_ch沒有意義，因為有多個ro_ch」，並問「為什麼BuiltinComponent有那麼多無用的欄位，他不該是……儘量空的嗎？」
- 2026-11-01，使用者：「所以我才不想要一個實驗使用另外一個實驗，twotone freq與workflow用的helper應該要獨立實現需要的流程」，並說「3a可以，b是根據一個設計理念，耦合的邏輯就該放在同一個位置，這樣改邏輯的修改範圍才局部」。原裁決未附入庫討論，見 Git `a56424f46`、`695553673`、`ad9e6f811` 與 `e97bead1c`。

### Library 分組與 module slot

**規則。** Library 的設計是元件 → 分組 → Pydantic model。現行分組為 `pulses`、`readout`、`reset`、`gates`、`waveforms`，分組清單歸 Library owner。前四組存 module，`waveforms` 存包絡。Gate 類型只能寫入 `gates`。Module slot 指向下游實驗要使用的模組，不為每一種校準方案另存 slot。單音 readout 與 readout slot 歸 resonator，不歸 qubit。Qubit 經自己的 `resonator` 欄位與 session 的 `resonator: $qubit.resonator` alias 取得讀出。

**例子。** `R1.module.readout` 可指向 `R1.readout.readout_rf`。`twotone/ro_optimize/*` 把最佳化 module 寫到 `$resonator.readout.readout_dpm`，並提議更新 `$resonator.module.readout`。Apply module 和 slot 後，使用該 resonator 的實驗都沿此 slot 取最佳化讀出。`$qubit.ext.best_ro_freq`、`best_ro_gain`、`best_ro_length` 的位置與用途不變。`coupler.module.cz` 可指向 `coupler.gates.cz`，其中 `gate/cz` Spec 保存兩個 qubit 元件名、各自的 inline PulseSpec，以及各自的 virtual Z correction（度數或 null）。

**邊界。** `zcu.module-library` 新建及非空提交寫 2.1，讀取 2.0 不改原檔。分組是現行格式的一層，不保證未來仍保留。`gate/cz` 的 `pulse_qubit1` 與 `pulse_qubit2` 不接受 pulse key。這兩支 pulse 的 waveform 仍可引用 waveform key 或 arb 資產。`module` 是可擴充的 `dict[str, str]`，增 slot 不改 component schema。單 qubit 表單不讀 qubit 的舊 readout slot；resonator 無 slot 時用 readout 範本，不遷移既有 point。如何累積參數、哪些實驗提參數、哪些收尾實驗更新 module，由作者決定。Framework 不提供通用齊全檢查或累積機制，欄位、reset 名稱、pair 方向留在 lab 作者文件。

**依據。** Library 分組原裁決日期未記錄。使用者原話「我無法知道元件下會需要什麼欄位，我認為元件->xxx->pydantic model比較適合，不規定只有四種」及「我選D，但暫時沒有超過這四種的需求」，是設計方向，不是立即改格式。2026-10-16，使用者在 map 結案時以「都採用建議」確認沿用方向；同日以「都採用建議」確認 module slot 的歸檔範圍。2026-10-25，使用者：「目前onetone/freq的readout module writeback是寫到qubit裡，但我認為應該是寫入到resonator componenet裡。而qubit要使用的readout應該是去綁定的resonator中找才對」。對方案及遷移答「選甲，不遷移，應該說，目前module欄位下應該沒有限制型態吧？應該可以擴充吧？」同日以「Readout採用建議」確認最佳化讀出也寫進 resonator 並換掉 slot 指標。原裁決未附入庫討論，見 Git `854f4198b`、`e150a6c6d`。2026-12-05，使用者：「我其实不是很满意 coupler 下有一个子分类叫 get 叫 real 叫 post 之类的，就有一点鸡肋这一层中间层，但先不管，那你就先叫 get 吧，之后我再想办法怎么处理它。然后你举的这个例子，确实是我会想要的。然后我也确实是要动 library 格式。之后我应该会设计让 library 对于到底有几种 module 分区是无知的，甚至是根本没有分区。对，暂时先多加一个分区。」（語音輸入：「get」指 gate，「real」指 readout，「post」指 pulse。）同日，使用者裁決 gate 的子 pulse：「那我觉得统一用 inline 吧。不要内部再 reference 其他 pulse」。選項與裁決見 [一個 library gate 保存兩路 CZ 與 local Z](../discussions/2026-12-05-cz-gate-module.md)。原始討論未入庫。

### Mux group 是實驗室的 component 定義

**規則。** Lab 在既有 ComponentRegistry 註冊 `MuxGroupSchema` 為 `group/mux`，不加 framework registry、RPC 或保存格式。Group 擁有 readout module 及有序 resonators。完整 readout 的 `tones[i]` 綁定 `resonators[i]`，重排不改 module owner。Lab 將 cfg 的 participants 原始索引按輸入順序交給 program／raw 的 `active_tones`。Program 不知道 group 或 resonators。RunRecord 存完整 readout 與 selection，資料軸不重編號。Cfg 不存 group snapshot 或 writeback 目的地。

**例子。** Scalar alias `mux=MG12` 讓 adapter 從固定 DocumentSetCapture 讀 `$mux.resonators` 和 `$mux.module.readout`。一般 mux 與 FTF 有 slot 優先用 library 的完整 tones 與 scalar 設定；一般 mux 無 slot 用 blank 加 group tones，FTF 八張表單用 blank，rb 仍 Invalid。Mux onetone 在副本套 group tones 和 ringup 初值，缺 qubits 也可手填 readout。Mixer 初值取 group 的有限 LO MHz，不從 tone 頻率或 κ 猜。Group 與 resonator 的 `time_of_fly` 是各自路徑的頂層有限非負 µs，不讀 ext、不自動遷移。Group TOF 或任一 κ 缺值時，無 slot 的 mux onetone 將 trigger 和 pulse length 留空必填；不用單 resonator 路徑的 TOF。初值公式與欄位見 [mux readout 與表單初值](../../zcu_lab/v2/README.md#mux-readout-與表單初值)。

**邊界。** Model 驗證 1 至 8 個 resonator 名稱、選填 qubits 等長且不重複；`resonators` 取代 `members`，無相容讀取，也不反推 qubits。選填 `flux_dev` 只記預設 global coil，不綁 qubits 或保存各 qubit 校準。Global fluxdep 分別提出 `<qubit>.flux.period.<device>` 和預設勾選的 `<qubit>.flux.offset`，append 原始擬合 record，沿 [[0082]] 的 flux 定義及 [[0063]] 的單文件 mapping-leaf 合併與交易。Group 也容許未知 wiring、`mixer_freq` 或 `time_of_fly`，文件允許 `wiring: {}`，缺 ADC wiring 時各 tone 表單 `ro_ch` 留空必填。Schema 與 I/O 分界見 [lab 組裝](../../zcu_lab/README.md#lab-組裝與註冊)及 [wiring](../../zcu_lab/components/README.md#wiring)。

提供 qubits 時，lab Form 在 Open／Reset 用固定 capture 檢查兩邊元件存在及 kind，逐項核對 `qubits[i].resonator == resonators[i]`，缺失或 null 也拒絕。錯誤指出欄位、index 與實際值，不排序、猜配對、修正或另拒重複 resonator。通用 alias owner 解析 `$participants` 的有序名稱，lab 負責從固定 capture 建立 participants。轉換時機、原始索引及 tone 初值見 [ADR-0079 的固定具名元素與參與清單](0079-form-field-transitions.md#固定具名元素與參與清單)及 [lab 的 Mux 參與名單解析](../../zcu_lab/v2/support/measure/README.md)。Program cfg 的 `active_tones` 驗證沿宿主 result／Run 診斷拒絕 Run。表單無可靠對應欄位時，Qt 顯示原路徑和理由，不猜欄位。Preview／describe 的局部欄位觀察不做 lowering，見 [[0065]]。

Adapter 的 writeback 只從 Run／Load capture 解析 `$mux.resonators` 和成功 active tones。不能猜位置或讀目前 alias。缺 capture 只提 module 並顯示原因；capture 可解析時也提 `$mux.module.readout` 指向新 root，完整 tone 數與 resonators 不符時仍保留 module 與 slot 提案，但省略逐 resonator scalar 並說明。新 qubit 實驗須核對全 tone 數才投影 active tones，成功 tone i 寫 `qubits[i]`；onetone 仍寫 `resonators[i]`。固定 module target 是 `$mux.readout.readout_rf`，與當前 slot 無關。Framework resources、session、program 不解讀這些關係，具體 cfg 與 recipe 由 lab 接線。依賴沿第 4 層到下層、C15 與 C16 不變。

**依據。**
- 2026-10-16，對專屬 group component 答「我選B」，對 scalar alias 答「B」。使用者提議「一個MG component類，內部屬性綁定到R1, R2，gui中預設指定MG，寫回目標也是從MG的綁定取」，並補充「為了能只讀特定幾個R，可以考慮MG外cfg另外提供mask之類的」；對 active_tones 答「可以」，對報錯答「報錯我選B」，對寫回答「應該參考其他使用alias是怎麼寫回的」。
- 2026-10-18，使用者：「或是改寫mux_group這個原件的欄位吧，qubits分resonators」。必填 resonators、選填 qubits 並逐項檢查、不留舊欄相容讀取，答「12都同意」。
- 2026-10-20，使用者：「不只twotone，應該說除了onetone與readout optimize/mist等本身就在處理readout相關，其他實驗的readout預設值請優先使用ref。」
- 2026-10-23，使用者：「mixer frequency屬性請加入到mux group中，並用於生成預設值。」「讓mux group有自己的time_of_fly屬性，也用於生成預設值。」「將time_of_fly轉正吧。不在放ext裡了。」同日指出「但kickstart應該是生成欄位讓用戶填，必填的話無法做到」。原裁決未附入庫討論，見 Git `b529634c7`、`31aa46de3`、`c3d979805`、`244ec7aed` 與 `753c0c1d3`。

### 能力模組的兩類

**規則。** 依賴指向穩定的一方。被許多模組依賴的模組應少變，常加功能的模組不供其他模組依賴。

| 類別 | 模組 | 規則 |
|---|---|---|
| 穩定工具與值型別 | `core`、`cfg_model`、`utils`、`analysis`、`simulate`、`plotting`、`datafile`、`progress_bar` | 任何模組可使用；工具之間可依賴但不可循環 |
| 有狀態的能力模組 | `program`、`resources`、`device`、`qick_remote` | 彼此不 import，以 `cfg_model` 的型別與 Protocol 溝通 |

**例子。** 只用 fitting 時不因 `analysis` 初始化載入 fluxdep 的互動 line picker。`utils` 只在 `format_obj` 轉換時載 QICK；`datafile` facade 按公開名稱載入 owner，storage 用 path helpers 不會載 HDF5。公開名稱、計算、保存契約不受影響。

**邊界。** 純工具接收與回傳數值，不自行讀容器、硬體或其他外部狀態；檔案操作限其既有責任。`simulate` 甚至不依賴同列的穩定工具；見[封閉子模塊](#模擬器是封閉的子模塊模型由使用方聲明)。C8、C9、C12 的方向不變。

**依據。** 分類沿用本篇的 package 定位與 `.importlinter`，專用依賴延後載入見 Git `e2570b14a`。原分層裁決未附入庫討論。

### 共享核心 core 與 cfg_model

**規則。** `core` 只依賴標準庫、外部函式庫與 `utils`，擁有共用的無狀態表示轉換與 waveform 格式。`cfg_model` 擁有 `ConfigBase`、module／waveform cfg schema 及有狀態模組共同需要的契約；型別至少有兩個有狀態模組使用才進 `cfg_model`。Resources 解讀 formula、管理檔案並用核心 schema 做 DocumentStore model；program 將 cfg 轉為執行型別並依 `type`／`style` 選 builder，模擬器用編譯後的 envelope。

**例子。** `normalize_numpy_scalar` 為 AnalysisDocument 與 AcceptedWrite 轉換 numpy scalar，不遞迴。Waveform samples、hash、NPZ codec 及單一 `WaveformFormatError` 由 [core](../../lib/zcu_tools/core/README.md) 擁有，recipe 只驗 JSON 語法。`cfg_model` 的 schema 欄位、驗證、`set_param` 及 `ModuleResolver`／`WaveformAssetInfo` 見 [cfg_model README](../../lib/zcu_tools/cfg_model/README.md)。Resources 實作契約，驗證 context 注入固定 library 和資產能力。`ModuleCfgFactory.from_core` 以 `assets.path_for` 將持久 arb 轉為含 data key 和絕對 path 的 native cfg，不留 provider、不查 global DB。CZ 優化候選直接用 `InMemoryArbWaveformCfg` 的唯讀樣本，不存入資產庫；採用的最佳樣本仍用既有 NPZ arb 格式保存。

**邊界。** Finite／strict JSON 驗證留在 datafile、resources 各自邊界，方向沿 C8、C9、C12，轉型只需 numpy，符合 C19。`cfg_model` 只依賴外部函式庫、utils、`core.waveform_format`、`core.complex_codec`，不做 I/O；classifier 複數中心共用既有 tag codec。`cfg_model` 和頂層 `format_version.py` 仍在原處，搬遷排在 waveform 接線後，尚無排程。持久 library 不接受 native `arb_memory`，它沒有 key 或 path，不能序列化。兩種 native arb 共用 envelope 取樣，檔案 arb 以 channel＋path、記憶體 arb 以 channel＋樣本雜湊共用。

核心 schema 寫進檔案，例如工作點的 `library.yaml`。Library 的 format／format_version 只管 header 和容器，不因 Spec 欄位變更自動升版。Library 新增 `gates` 改動容器，因此升為 2.1，仍可讀 2.0 容器。兩版的 entry 均驗證現行 schema，不以 forward minor 放寬 extra。Library 逐條驗證，個別 Spec 過時不影響合法條目，略過無效 Spec、查原因及讀取不改檔見 [[0063]]。

**依據。** 2026-10-12，使用者：「採 1：core.numeric_scalar.normalize_numpy_scalar 放 core（同 complex_codec 的無狀態表示轉換），finite/strict JSON 驗證留在兩個 boundary，core README 補一行。」2026-10-15，使用者：「只是改Module而已真的需要升Library版本嗎？就像加一個Component原件定義，不應該讓舊版本不能讀對吧」「不要一次驗證，而是best-effort」「1可以，2A，3保留2.0」。原裁決未附入庫討論，見 Git `c0158f785`、`fbcb48e91`。2026-11-19，使用者：「我不希望的一个情况是，随机演算法中途的波形被存到永久的资产库里」，對 program 直接收樣本答「可以」。見[記憶體 arb 討論](../discussions/2026-11-20-in-memory-arb-waveforms.md)。

### 分析 app 的 entry/component owner

**規則。** Fluxdep 與 dispersive 用路徑讀寫，不在啟動或頂列開 entry。Entry 和 Qubit 是 Export 區的選填寫回目標。兩欄留空只寫指定輸出檔；要寫回則兩欄都要有值。GUI 與 Notebook 共用匯出函式。

- `datafile.read_spectrum_source` 讀 native 或 Labber source；`analysis.fluxdep.native` 將已讀取的資料投影成光譜。兩個 app 共用 `gui.app.analysis_project.native_dialog.NativeSpectrumDialog`，由 caller 提供裝置選項和 lab 的 `recorded_flux_device`。對話框搭配檔案 snapshot 調整選項，不從 component 推導。掃描儀器名稱屬於實驗 cfg，只有 lab 知道欄位與佈局。
- `gui.app.analysis_project.core.open_analysis_entry` 唯讀開啟指定的既有 entry。`ExportTarget` 驗證寫回元件，重用 `fluxonium_components` 的 kind 判斷。`gui.app.analysis_project.export_fields.EntryQubitFields` 提供兩個 GUI 共用的 Entry 和 Qubit 欄位。Alias 語法仍歸 `resources.entry.AliasTable`，見 [[0063]]。
- `gui.app.fluxdep.core.export_fluxdep_fit` 透過 `analysis.fluxdep.flux_frame` 從各譜的對齊線推導 predictor 的 flux frame。`gui.app.dispersive.core.export_dispersive_fit` 寫接受的 g 與 bare_rf，保留既有輸出的 `plot_transitions`。提供 target 時，各函式先驗證，再提交 global，最後原子替換輸出檔。沒有跨檔 rollback。
- `resources` 擁有 predictor、dispersive 與 [spectrums v3](../storage-format-history/fluxdep-spectrums-v3.md) 的格式。數值分析與結果型別留在 `analysis`，離線轉換留在 `migrations`。

**例子。** 使用者將 Fluxdep predictor 匯出到任意路徑，再用 Dispersive 的 Predictor 欄選取它。Dispersive 可直接匯出接受的結果。要寫回，再選既有 entry 目錄與 fluxonium。GUI 與 Notebook 用同一個匯出函式，只把 GHz 值寫進 global 的 `ext.g` 與 `ext.bare_rf`，不加固定欄位。重複匯出覆蓋這兩個值，保留其他欄位和 `ext` 內容。元件沒有 `ext` 時不寫任何檔案。有效的 global `qubit` alias 會預選 Qubit，否則由使用者明選。Fluxdep 搜尋後修改輸入不阻止匯出已有的 fit，背景搜尋交付仍驗證輸入版本。

**邊界。** 這是兩個分析 app 的長期分工。三個分析 core 各有一條 [import-linter contract](../../.importlinter)：`analysis-project-core-no-gui`、`fluxdep-core-no-gui`、`dispersive-core-no-gui`。它們不 import Qt 或同 app 的 state、controller 和 UI；兩個匯出 core 可依賴 `gui.app.analysis_project.core`。`shared-no-analysis-project` 禁止共用 GUI、session、remote、measure 與 workflows 依賴分析 owner。分析 app 不建立 entry、不呼叫 Database Save，也不以舊 `params.json` 為 fallback。GUI 與 Notebook 共用的兩個匯出函式都不追加 ledger 事件；`resources.entry.RecordsLedger` 仍可讀既有的 `analyzed` 事件。Measure 的 entry binding 與 predictor 選單維持原契約。Framework 不 import lab。

**否決的選項。**

- 先開 entry 才能讀譜或匯出。外部光譜可能沒有 entry。
- 從 entry 推導輸出路徑。選擇寫回目標不代表要更改輸出位置。
- 腳本經 GUI state 匯出。路徑、fit 與選填的寫回目標已足以表達匯出。
- 將 fluxonium kind 分別放進兩個 app 或從 lab 注入。兩個 app 與腳本共用同一個元件判斷。

**依據。** 使用者 2026-10-20 裁定建立共用的 `gui.app.analysis_project`，2026-10-23 裁定元件範圍。使用者 2026-12-12 裁定由 `datafile` 讀取 native source。使用者 2026-12-15 確認 spectrums v3 的 owner 與手動匯出不拒絕過期 fit，並裁定兩個分析 app 的 Export 都不記 ledger。使用者 2026-12-14 與 2026-12-16 裁定路徑式匯出。使用者 2026-12-16 裁定 dispersive 寫回 `ext`，不過早新增固定欄位。原始討論未入庫。

### Device snapshot 標量的解讀 owner

**規則。** `device` 擁有 acquisition snapshot 到 `DeviceScalar(value, unit)` 的解讀。`device.snapshot_scalar_values` 讀指名的儀器，`device.snapshot_numeric_values` 讀全部帶有限數值的儀器。Fluxdep Load 用後者保存每台有有限數值的儀器，不限於被掃儀器。兩個 app 的共用 Load 對話框用 `device.snapshot_numeric_names` 建立裝置選項，只讀有限數值的儀器名，不讀單位。`analysis.flux` 擁有換算時的單位比對，apps 不解讀 driver settings 或 cfg。

**例子。** 指名讀取時，名稱缺席不回傳該鍵，名稱在但沒有有限數值則報錯。讀全部時，缺值、非數值、bool 或非有限數值都略過。兩種讀法都把缺單位視為 `native`，讀取的數值項帶無效單位就報錯並指名。詳細契約見 [Device README](../../lib/zcu_tools/device/README.md#實驗控制與-acquisition-snapshot)。

**邊界。** 這是 device 與呼叫模組之間的長期分工。Fluxdep Load 不比對 component 單位。換算時，被掃儀器的值來自掃描軸，不重加 snapshot 值。其他儀器只在參與換算時比對單位；Fluxdep Export、Dispersive Load 與切換 predictor 都使用 `analysis.flux.require_compatible_device_units`。`native`、`a.u.` 或空白代表未記錄，和任意單位相容；兩個已記錄的單位不同就拒絕。多儀器聯立求解仍精確比對。兩種規則都不換算。Dispersive 只用掃描軸與 predictor 和 snapshot 皆有的儀器。整份 snapshot 未記錄或只缺某台儀器時，該儀器都貢獻 0，並指名提示。Fluxdep Export 仍區分兩種情形：整份未記錄的譜不進方程，個別缺席依 [[0082]] 貢獻 0。

**否決的選項。**
- 替 `snapshot_scalar_values` 加上「全部儀器」模式。同一函式收到同一份含非數值項的 snapshot，會因模式不同而在報錯與略過之間切換。

**依據。** 指名解讀的分工由 advisor 於 2026-10-27 代裁，使用者未覆核，見 Git `257e8cc3a`。讀取全部數值儀器由使用者 2026-12-14 在 fluxdep 載入改版中裁定，使用者 2026-12-15 確認實作規格。Dispersive 單位相容規則由使用者 2026-12-14 與 2026-12-16 裁定。使用者也在 2026-12-16 裁定，dispersive 不區分整份 snapshot 未記錄或個別儀器缺席。原始討論未入庫。

### 模組之間的合作

**規則。** 能力屬於別的模組而該模組不提供時，擴充 owner 或停下來問。不在 caller 重做。兩個有狀態模組要合作，由需求方定義最小 Protocol，組合根注入實作，或把組合放到上一層。

**例子。** Caller 如果驗證 callee 的輸出格式、組 callee 的內部版面或修補其回傳，先調整責任，不複製實作。

**邊界。** 只有實作由外部決定才注入。框架常用的支援直接放內部子模組；使用者腳本為保持獨立可以自行集成算法。

**依據。** 2026-10-20，使用者：「C太多注入也不是很好維護，有些可以是框架提供支援的幾種功能，已內部內聚子模塊實現，而不是用注入的方式。script有些是為了獨立性而集成算法。」原裁決未附入庫討論，見 Git `a501b9352`。

### 可執行投影

**規則。** [`.importlinter`](../../.importlinter) 投影本篇的依賴方向，編號 contract 如下：

| contract | 類型 | 內容 |
|---|---|---|
| C8 | `layers` | 前端框架 > `experiment` > 能力模組 |
| C9 | `acyclic_siblings` | `zcu_tools` 頂層 package 無循環 |
| C10 | `independence` | `program`、`resources`、`device`、`qick_remote` 彼此獨立 |
| C11 | `forbidden` | `cfg_model` 不依賴有狀態模組、實驗及前端；可用 `utils`、`core.waveform_format` 與 `core.complex_codec` |
| C12 | `forbidden` | 穩定工具含 core，不依賴有狀態模組 |
| C13 | `forbidden` | `mcp` 只使用 `gui.remote` 與各 app 的 wire spec |
| C15 | `forbidden` | 使用者實驗 core 不依賴 GUI framework |
| C16 | `forbidden` | `zcu_tools` 不 import `zcu_lab` |
| C19 | `forbidden` | `core` 在 repo 內只依賴 `utils` |
| C21 | `forbidden` | `zcu_tools` 不依賴使用者入口 `scripts` |

**例子。** `composition-roots-above-framework-and-lab` 檢查 `apps : mcp_servers` > `zcu_lab` > `zcu_tools`，兩根不互相 import。三個 GUI 根與 measure MCP 根各注入 lab 描述。`lab-assembly-only` 檢查根與 tools 只直接 import lab 的 assembly。`experiment-directories-independent` 檢查實驗和家族邊界，不新增 `ignore_imports`。`simulate-closed` 像 [[0080]] 的 `datafile-standalone`，明列其他頂層 package 與 `format_version`，不用 `ignore_imports`。

**邊界。** Import-linter 的 roots 是 `zcu_tools`、`zcu_lab`、`migrations`、`apps`、`mcp_servers`、`scripts`、`tools`。`migrations` 與 `scripts` 不在 `lab-assembly-only` 的 source_modules。離線程式與對照放 `migrations/`，lab 和 lib 不 import，遷移完成後可整個刪除。Tests 的 lab 獨立性用 review 檢查 import，必要時用 grep，不新增 tests contract。債務的 `ignore_imports` 按確切 module 對列出，不用萬用字元，註解寫明「債務，由誰移除」，只減不增。

**依據。** 2026-10-14，使用者：「我自己會預期，我遷移完後刪除migrations就可以了」。原裁決未附入庫討論，見 Git `00f18a5b6`。現行依賴方向見上述設定；assembly 和封閉子模塊的討論分別見[使用者空間](#使用者空間的依賴原則)與[模擬器邊界](#模擬器是封閉的子模塊模型由使用方聲明)。

## 債務

| 債務 | 移除方式 | 記帳位置 |
|---|---|---|
| `program → resources` | `program` 改依賴 `cfg_model` 的 Protocol | C10 `ignore_imports`：`program.v2.modules*` → `resources.context` |
| `notebook/analysis` | 通用分析移到 `analysis`；實驗專屬 helpers 已由 `zcu_lab` 附件擁有 | 尚未搬移 |
| `utils` 的 `shot_classification`、`tomography` | 移到 `analysis` | 尚未搬移 |

## 後果

- 增減功能時，工具之間的依賴很少變，有狀態模組之間不新增直接依賴。兩個有狀態模組合作時，以 Protocol 接線或上移組合。
- 新的跨 package 依賴會被 contract 擋下或由 review 檢查，不會因留在程式中就成為先例。
