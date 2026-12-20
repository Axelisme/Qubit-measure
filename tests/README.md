**讀者：** framework-dev、agent。放置或搬遷測試、找 fixture、選執行範圍，以及驗收框架 UI 或實驗定義。

# 測試套件

本頁管測試的[路徑對應](#路徑對應)、[狀態隔離](#狀態隔離)與執行方式；[程式碼品質〈測試驗證可觀察契約〉](../docs/code-quality.md#測試驗證可觀察契約)管測試範圍和斷言。本頁的 task scratch 指[目前任務的暫存目錄](../docs/workspace.md#暫存檔生命週期)。

| 管轄本套件的 ADR | 用它決定什麼 |
| --- | --- |
| [ADR-0072〈分層〉](../docs/adr/0072-module-boundaries.md#分層) | 框架測試與 lab 定義的依賴及驗收分界。 |
| [ADR-0092〈圖以固定存檔幾何排版〉](../docs/adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版) | 存檔 PNG、前端嵌入及互動畫布各驗什麼。 |
| [ADR-0096](../docs/adr/0096-simulation-validation.md) | 模擬的前端、取數、後端精度與效能分開驗收。 |

## 放置新增測試

1. 先找擁有這項行為的模組及既有測試。在同一契約的測試檔加 regression。責任可獨立命名時才另建 `test_*.py`，不按票號或階段切檔。依語意判讀名稱，例如 `T1` 可指物理量。案例名稱寫情境與預期結果。
2. 依[路徑對應](#路徑對應)找到目錄，跨模組測試放在擁有整合行為的一側。不要另建頂層 unit／integration／e2e 目錄。Notebook helper 的公開契約放在 helper 的模組路徑，不必為了測試把它提升成通用工具。
3. 核對這次新增的斷言可區分正確和錯誤結果，再依[公開接縫與協作者替換規則](../docs/code-quality.md#測試驗證可觀察契約)選測法。碰到 registry 或 cache 時，先查所在目錄的 fixture 與 guard。

依 [ADR-0072〈分層〉](../docs/adr/0072-module-boundaries.md#分層)檢查框架測試是否依賴 lab 定義。Review 在正常目錄布局查 import，不靠搬開 `zcu_lab/`、改 `ZCU_LAB` 或裝 import hook。[實驗定義](#實驗定義)另有離線流程。

### 路徑對應

測試位於 root `tests/`，檔名使用 `test_*.py`。含 `test_*.py` 的目錄必須對應一個實際存在的模組目錄。對應是模組層級，檔名不受約束。

| `tests/` 下的路徑 | 對應的模組目錄 |
| --- | --- |
| `apps`、`mcp_servers`、`migrations`、`scripts`、`tools`、`zcu_lab` | repo root 的同名目錄 |
| 其餘 | `lib/zcu_tools/` 之下 |

`contract` 與 `parity` 為保留名稱，豁免該段及其以下，但其前的路徑前綴仍須對應。新增保留名稱需使用者同意。

用 `tools/check_quality.py test-paths` 判定。只看本次改動觸及的路徑；若有既有違規，不以全庫總數判定本次改動。

### 狀態隔離

測試不依賴外部狀態。修改 module-level 集合、cache、registry 等 mutable state 後必須還原。共用狀態的測試在 module 前後比對，並由 guard 指出污染者。

### 跨接縫時找哪個 owner

| 改動 | 先看的測試入口 |
| --- | --- |
| Form、持久 Spec 或欄位編輯 | [Form 描述與 state](gui/form/)、[core cfg／Spec 投影](gui/form_adapter/)、[FormEditor 操作](gui/widgets/form/)。 |
| Measure 的 Form 到 Run、Load 或 writeback | [Adapter 契約](gui/app/measure/adapter/)、[tab capture 與服務](gui/app/measure/services/)、[draft 與 Apply](gui/app/measure/writeback/)。Analyze 參數使用 adapter 回傳的 dataclass，不另組 dict。Writeback 分別驗 Form batch、draft 編輯與 target 提交，不假定跨檔原子提交。 |
| Canonical Load | [Adapter 預設 Load](gui/app/measure/adapter/test_base_load.py)、[服務狀態](gui/app/measure/services/test_load.py)、[按鈕與檔案對話框](gui/app/measure/ui/test_main_window_ui.py)、[RPC dispatch](gui/app/measure/remote/)。 |
| Workflow 註冊到執行 | [Engine 與 effects](experiment/workflows/)、[Measure host](gui/app/measure/services/)、[RPC](gui/app/measure/remote/)與 [MCP](mcp/measure/)。MCP fixture 各自建 session、bridge、tool table，用 [`WireTransport` 記錄 RPC 方法與參數並提供回覆](mcp/measure/_support.py)。測試內宣告的 recipe 用 [`write_recipe`](_recipe_files.py) 寫成檔案，再經正式載入器執行。需查真 loopback 上的來源傳遞，見 [RPC Save 與紀錄來源](gui/app/measure/remote/test_native_save_rpc.py)。 |
| 遠端 request／reply 與推播 | [共用 remote 接縫](gui/remote/)。修改錯誤分類時直接審閱 method 宣告及 catch 範圍，再用公開 request／reply 核對 wire 錯誤碼。Measure 的 [wire 相容](gui/app/measure/remote/test_expected_error_wire_compat.py)與[MCP timeout／操作](mcp/measure/)分開驗。 |
| 實驗 runtime 或 QICK 編譯 | [Schedule 與 acquire runtime](experiment/v2/runtime/)；真實編譯、sweep 與 IR 歸 [Program v2](program/v2/)。 |
| Device 與角色 | [Driver／Info](device/)；registry 的[鎖與取消](device/test_manager_lock.py)及[關閉](device/test_manager_close.py)各有 owner。角色到名稱的映射用明示 device 欄位的合成 cfg，不讀硬體。Guard 驗 cache 不可用時的 admission，不斷言沒有公開接縫的 driver 次數；讀取與保存的 metadata 從 Run 的 GUI 或 Notebook owner 驗。 |
| Device 的 live-read 與 app 關閉 | [Device service polling](gui/session/services/test_device_polling.py)驗 off-main 讀取與過期交付；[Measure lifecycle](gui/app/measure/test_device_lifecycle.py)驗關閉時的 drain 與資源。 |

大型 golden 可保留作 characterization，但先寫 focused invariant 說明它保護的語意，再改 payload。若必須比對預設或派生值，從 production schema、constant 或 helper 取期待值，不複製一份設定表。

## Fixture 與測試支援碼

一檔專用的 fixture 留在測試檔。跨檔共用放到最近的 `conftest.py`，全套件才放 root。目錄決定可見範圍，`scope=` 決定實例活多久。共用 setup 須有相同語意，不靠多個旗標混用。不 import `conftest.py` 或其他 `test_*.py`；可匯入的 builder、fake 和 recorder 用獨立支援模組。替身沿用[型別契約](../docs/code-quality.md#在適當位置建立資料與錯誤契約)，用相容 fake；fixture 型別過寬時用 runtime assertion 收窄。故意輸入錯型別的案例不把公開簽名放寬成 `Any`。

| 需要 | 入口與用法 |
| --- | --- |
| 暫存專案、資料與裸 `tempfile` | 優先明傳 `tmp_path`。[Root fixture](conftest.py)替裸呼叫配置進程私有目錄並還原；[`ContextDirectoryGuard`](_temp_directory_guard.py)報 `context-*` 首次殘留的 nodeid。裸呼叫仍須清理，guard 不掃全域 `/tmp`、顯式的外部 `dir` 或子進程。 |
| Qt application、輸入、對話框 | 宣告 [pytest-qt `qapp`](#測試進程的-qapplication-所有權)；用 [`ComponentDriver` 的鍵鼠操作與觀察介面](gui/_user_input/driver.py)取樣可見狀態。Widget 有 `DialogPresenter` 接縫時，注入 [`RecordingDialogPresenter`](gui/_dialog_fakes.py)；未經該接縫的互動才替換實際對話框協作者。 |
| Measure 啟動、重開與真實 UI | [`launched_measure_app`](gui/app/measure/_app_launch.py)組裝 window、remote adapter 與 MCP client；由呼叫端擁有生命週期。 |
| Device registry、driver、控制面 | [Device `manager`](device/conftest.py)每案新建，不代關閉。Registry 用真 `FakeDevice`；service 若要注入不是 `BaseDevice` 的替身，用 [`FakeDeviceRegistry`](gui/session/services/_device_fakes.py)。Control forwarding 用 [typed recording fakes](gui/_control_fakes.py)與表驅動契約；signal、event disposer、rebind 則驗可觀察交付。 |
| 編譯、module 宣告或取數 | 依序選 [QICK 編譯 fixture](#qick-編譯-fixture)、[Module declaration fixture](#module-declaration-fixture)或 [Offline acquisition transports](#offline-acquisition-transports)。 |

### QICK 編譯 fixture

[`mock_soccfg`](program/v2/conftest.py)跑真 QICK ASM，不連板。用 `TimelineBuilder.build()` 或 `TimelineProgramV2`，依需要選 [`_profiles.py`](program/_profiles.py) 的輸入：

| Helper | 何時用 |
| --- | --- |
| `profile_soccfg(name)` | 用具名測試 YAML，保留板卡設定，不從模型 wiring 猜 channel 數。 |
| `load_soccfg` | 一般 compile-only；需要指定 channel 數時由 YAML 原型拓展。 |
| `load_mux_soccfg` | 要 PFB readout、指定 `ro_chs` 的 compile-only 案例。 |

用測試自己的 YAML 經 `program.build_soccfg` 和公開時脈換算推導期待值，或驗證量化後的相等、整除或單調性。不硬寫 profile 時脈、channel 數或 PFB 間距。只有驗 builder 公式才用專門小 YAML 和手算值。[Compile profiles](../lib/zcu_tools/program/README.md#yaml-compile-profiles)列板卡輸入與換算入口。QICK 升級缺欄位時，先找使用中的 YAML／builder，不在測試期待值補另一份設定。

### Module declaration fixture

[Module fixtures](program/v2/modules/conftest.py)的 `ProgramTrace`／`mock_prog` 隔離硬體，供 cfg parsing、constructor overrides、declaration、emission 與 `set_param` 契約使用。只在順序本身是契約時斷言順序。Program emission 用 typed recorder，不用鬆散 `MagicMock`；刻意注入錯誤或非 program 協作者另選替身。

### Offline acquisition transports

一般無模擬 binding 的取數用[確定性 transport](program/_acquisition_soc.py)。要驗模擬取數時，明建 `white_noise(soccfg, std_adc=..., seed=..., routes=...)` 或數值 `SimulationBinding`，再經公開 acquire／get_raw。沒有 fixture 默裝白噪音。離線取數的 cache 也要隔離。Window／RPC 用[合成實驗](gui/app/measure/test_simulation_run.py)驗宿主接線，不驗物理模型真值。

## 搬遷驗收

1. 搬檔前記錄舊案例到新案例的映射，逐案核對情境、斷言和 marker。
2. 搬後以 `--collect-only` 比較選集，核對 fixture 查找、覆寫和生命週期，再跑受影響選集和共同父目錄。檔數或案例總數相同不能證明 fixture 未變。
3. 涉及共用狀態時，另核對不同執行順序和平行選集。先審純搬檔，再審斷言改寫與刪除重複案例。

## 執行測試套件

使用[目標 worktree 的環境](../CLAUDE.md#3-使用正確環境)。測 GUI 或 client 前確認所需 optional dependency。從 worktree 根目錄執行；少量用 `-n 0` 避免重複 collection。跨多檔先用 `-n 4 --dist=worksteal`，不按核心數選 `-n auto`，見 [worker 數比較](../docs/reference/test-speed-comparisons.md#worker-數比較)。紀錄中的選集與單輪秒數不是目前的效能基準。

```bash
uv run --directory "$PWD" --no-sync -- pytest tests/program/v2/modules/test_dmem.py::test_auto_compress_off_keeps_values -n 0
uv run --directory "$PWD" --no-sync -- pytest tests/analysis/test_readout_chain_model.py tests/analysis/test_readout_tuning.py -n 4 --dist=worksteal --durations=25
```

先選受改動的 owner，再補上受影響的 caller。`-k` 可縮小檔內情境；只看 discovery 用 `--collect-only`。`-m` 取代 [`pyproject.toml` 的預設](../pyproject.toml)，不疊加。票內只在改到 `lib/zcu_tools/simulate/` 時才加入 `sim` 的受影響選集。

| 用途 | Marker 選擇 | 含 slow |
| --- | --- | --- |
| 日常受影響案例 | 不傳 `-m`，即 `not slow and not sim` | 否 |
| 只補慢測試 | `-m slow`，不是整套驗證 | 是 |
| CPU 模擬 | `-m 'sim and not requires_opencl'`；日常另加 `and not slow` | 視選擇 |
| OpenCL GPU | `-m requires_opencl`。需要 `gpu` extra 與 FP64 OpenCL GPU，缺少依賴或裝置報錯 | 是 |
| 全樹，未改模擬 | `-m 'not sim'` | 是 |
| 全樹，改模擬，CPU lane | `-m 'not requires_opencl'` | 是 |
| 全樹，改模擬，GPU lane | `-m ''`，包含全部案例 | 是 |

是否擴大到全樹依任務流程及[完成前驗證](../CLAUDE.md#5-完成前驗證)的風險判斷。先在 task scratch 建立輸出目錄，把下方 `<log-dir>` 換成該路徑。全樹 pytest 與 full Pyright 用[重計算執行器](../tools/README.md#重計算執行器)排隊；不要另開未授權的全套暖機。計時若分開量模擬與非模擬，用 `sim` 和 `not sim`，不把空 marker 與 `not sim` 相加。

```bash
uv run --directory "$PWD" --no-sync -- \
  python tools/run_heavy.py --log <log-dir>/pytest.log 1800 -- \
  pytest --rootdir "$PWD" -c "$PWD/pyproject.toml" \
  -n 4 --dist=worksteal -m 'not sim' --durations=25 \
  --failure-log <log-dir>/pytest-failures.jsonl \
  > <log-dir>/pytest-receipt.json
```

改模擬時換成表內對應的全樹 marker。用 `--rootdir` 和 `-c` 固定 checkout，避免 pytest 由已存在於外部 checkout 的 `--failure-log` 推算根目錄；執行後核對 log 標頭 `rootdir:`。Watchdog 中止時若沒有失敗摘要，從 JSONL 找已記錄的失敗 nodeid。沒傳此旗標就不寫 failure log。

[`tests/simulate/conftest.py`](simulate/conftest.py)標記該目錄的 `sim` 案例。其他目錄用 pytest-cov 的 `--cov=zcu_tools.simulate --cov-context=test` 跑受影響選集，再用 `coverage json --show-contexts` 查引擎函式本體的執行行屬於哪些案例。將 `COVERAGE_FILE` 和報表的 `-o` 路徑指到 task scratch。只有實際驅動 `simulate/evolution/`、`adc/` 或 `ftf/` 引擎函式才標 `sim`；只 import 型別、常數、predictor 或模型 helper 不算。一檔過半才用 `pytestmark`，其餘逐案標。

能力 marker 如 `requires_loopback` 不拿來控制耗時。`slow` 只留給非保留不可的昂貴驗證；先修重複計算、過重 fixture 和不必要的 sleep／輪詢，再以全套實測決定標記門檻，在 task receipt 說明。下方單案預算不是 `slow` 的固定切分值。

全域 `filterwarnings` 只濾第三方 noise。允許 production fallback 的案例，以 test-local `filterwarnings` 明示預期退化。

### 測試成本

測試函數內不平行化計算，`-n 0` 單案預算低於 30 s；用 `--durations=0` 檢查。先用小合成模型、解析解、不變性或最小輸入對照獨立解。完整精度或效能量測留給任務的量測腳本。[Evolution 精度矩陣](#evolution-精度矩陣)列參考解成本的處理順序及唯一具名例外。

單案自己啟動的 CPU 密集 worker、thread 或 process 建議不超過兩個，以免和其他 pytest worker 搶 CPU。RPC、I/O 和等待中的 worker 不計。需要更多時在測試旁寫理由，不以數量判為違規。[BLAS 啟動設定](_blas_environment.py)為 xdist worker 預設單執行緒，尊重呼叫端設定，不改 serial。

Store 回歸驗工作量，不斷言秒數。用合成資料從公開讀寫接縫計數，例如觀察外部編輯後重新驗證、內容不變時重用已驗證的快照。不要替換被測私有函式。真正的延遲另用同一 harness、同資源設定背靠背比較；見 [Store 讀取效率的回歸與量測分工](../docs/discussions/2026-10-23-store-read-efficiency.md)。

### 暫存與冷跑

[Root conftest](conftest.py)替各次 pytest 配置獨立 basetemp，呼叫端傳 `--basetemp` 時沿用其路徑。GUI persistence 與 session discovery 使用進程私有 `ZCU_TOOLS_CACHE_DIR`，不是 basetemp。巢狀 pytest 結束也不還原；由 [cache bootstrap](_cache_environment.py)在進程退出時清理。

同一 worktree 的 workers 與多次 pytest 共用 `.pytest-tmp-numba-cache`，不使用呼叫端的 `NUMBA_CACHE_DIR`。日常保留；刻意冷編譯時，先確認該 worktree 沒有 pytest 使用 cache，只移除本 worktree 此目錄。這不重設 OS page cache 或 Python bytecode cache；磁碟命中也不是同進程暖 JIT。效能對照記錄初始 cache 狀態、選集、worker 數、順序與成本。Simulator 版本隔離見 [Numba machine-code cache](../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)。

### Evolution 精度矩陣

新增 family 或改 guard 時，加一個代表輸入；有數值 guard 時再加一個剛在邊界內的輸入。[模擬器維護流程](../lib/zcu_tools/simulate/maintenance.md)說明何時跑矩陣與其他量測。

在 worktree 執行，先把 `<log-dir>` 換成 task scratch 中已建立的輸出目錄：

```bash
uv run --directory "$PWD" --no-sync -- \
  python tools/run_heavy.py --log <log-dir>/accuracy.log 1800 -- \
  pytest --rootdir "$PWD" -c "$PWD/pyproject.toml" \
  tests/simulate/evolution/contract/test_accuracy_matrix.py \
  -n 4 --dist=worksteal -m 'sim and not requires_opencl' --durations=0 \
  > <log-dir>/accuracy-receipt.json
```

有 GPU 的 lane 改用 `-m requires_opencl`。矩陣用 telemetry 驗實際執行的 family、OpenCL row 及 tableau。`tight-budget` 用小於 `1e-3` 的 budget 驗 GPU 保留 DOP853。GPU 與 CPU 的最大 density 差須低於 `1e-3`。另驗 trace 誤差 ≤ `1e-8`、Hermiticity 誤差 ≤ `1e-10`，因為元素誤差合格不代表[交接 density 合法](../docs/discussions/2026-11-19-evolution-valid-density.md)。CPU DP5(4) 案例明定 `backend="cpu"`，用獨立 interaction-frame 解比完整 density；合成 960-knot 雙 tone 重建代表輸入的形狀，不需要原始 FTF 工作負載或共用快取，見 [DP5(4) 的驗證範圍](../docs/discussions/2026-11-18-short-dop853-dp54.md)。

[矩陣](simulate/evolution/contract/test_accuracy_matrix.py)以 `routing.evolve(..., families=(family,))` 固定候選，再查 `paths.segments_by_kernel` 確認真正走到。代表案例另用預設選路驗空／暖歷史。只量通過 guard 的路徑；精度拒收後能跑完的 fallback 不充作該 family 的觀察。多段案例每個參與 family 都記同一條 timeline 的最終誤差，不把它當局部段誤差。Dispatch 比價與共用建構看[共同選路](simulate/evolution/contract/test_shared_multitone_routing.py)，RWA 邊界看 [inventory guard](simulate/evolution/contract/test_routing_boundaries.py)與[分群拒收](simulate/evolution/contract/test_sampled_rwa_groups.py)，GPU fallback 和釋放看 [OpenCL 選路](simulate/evolution/contract/test_opencl_routing_boundaries.py)。

- **參考解收斂。** 用獨立的 full-Hamiltonian Lindblad 解，兩次 `rtol/atol` 為 `2e-10/2e-12` 與 `2e-12/2e-14`。兩解完整 density 最大絕對差不超過 `2e-6` 才可當參考。固定 DC 類案例也檢查兩種參考解在此限內一致。[`interaction_reference`](simulate/evolution/contract/interaction_reference.py)用靜態 H0 的精確旋轉座標，保留完整 drive 與 bath，不做 RWA；適合 lab-frame 成本太高的單一 schedule level 輸入。它拒絕 continuous flux waveform 或同 shot 多個 level，不 import production kernel、dispatch 或 Engine。
- **被測輸出。** [ADR-0096 的封套與取捨](../docs/adr/0096-simulation-validation.md#歷史控制與精度驗收)說明為何不以上一版輸出當真值，以及何時能改門檻。矩陣 summary 按 case/family 觀察記最大完整 density 誤差、最大參考收斂差與最差案例；不同 history 分別計次。`PASS` 表示誤差 ≤ `2e-3`，`FAIL` 保留超標值，`NOT EXERCISED` 用 `-` 而不是 `0`。OpenCL DOP853 另計實際走 GPU 的案例。已知超標用 strict xfail，summary 仍列 `FAIL`；未走到預期 family 或參考未收斂直接失敗。`single_tone_gate` 的 diagonal 邊界內案例及邊界外 fallback 另用 `1e-3` 的指定 budget 判定；summary 的通用門檻不取代該斷言。新超標回報使用者，不放寬門檻。

參考解先在每個 worker 的 session 內共用。仍太慢時用本機 hash cache，key 含完整物理輸入、兩級容差、參考程式碼及 runtime 版本，收斂後才寫；刪 `.pytest_cache` 會重算。首次重算仍無法接受，才請使用者核准入庫並用 hash 驗輸入與版本。`single_tone_sideband` 是唯一具名的 30 s 例外：雙容差 lab-frame 解需涵蓋 18 態 joint dressed 模型的驅動與 ringdown，縮短會改變驗收軸。Worksteal 分到不同 workers 時各算一次。以後的長案例依上述共用、快取、核准的順序處理，不新增具名例外。

共用場景用[凍結 index 與參考交接](../tools/data/family_pareto/README.md#owner-與用途)。測試在 `tmp_path` 由公開 `write_frozen_index`、`write_scene_record` 建最小資料，不填共用快取。[Reference producer](simulate/evolution/contract/family_pareto_reference_producer.py)可從指定 index 重建或補 miss。求解前先取得成本授權，依當次 heavy runner 與鎖規則；換成獲准的 cache 路徑再執行：

```bash
uv run --directory "$PWD" --no-sync -- python -m tests.simulate.evolution.contract.family_pareto_reference_producer \
  --converged tools/data/family_pareto/frozen-synthetic.index.json \
  --interaction tools/data/family_pareto/frozen-real.index.json \
  --scene-cache /absolute/scene-cache --cache /path/to/approved/reference-cache
```

`--converged` 與 `--interaction` 明示各 index 使用的 solver，可重複指定。只做一列用 `--scenario NAME`，仍須授權。選列須唯一，缺 payload 不補建；遇不支援的模型也不換 solver。參考容器與交接責任見 [ADR-0096〈凍結數值輸入與參考解交接〉](../docs/adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

### FTF numeric and acquisition tests

依 [ADR-0096 的分層](../docs/adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)選接縫。配置與固定座標模型歸 [FTF config](simulators/ftf/config/) 與 [FTF physics](simulators/ftf/physics/)；共用 bath、source、evolution 與 ADC 數值歸 [`tests/simulate/`](simulate/)。[FTF environment](simulators/ftf/environment/) 從公開 acquire 驗 timeline、讀出與 ADC 交接，注入不演化的 Engine 回答。查[維度與 basis 交接](simulators/ftf/environment/test_dynamic_dimension.py)或[投影讀出到 ADC](simulators/ftf/environment/test_projective_readout.py)的接縫時，從各自的 owner 開始。重複讀出用固定 `builder.repeat(...)`，經編譯得到每 shot 次數，再驗實際 trigger count。

跨 FTF、single、six 的 [capture lifecycle](simulators/test_capture.py)也用不演化的 Engine；出版與 codec 歸 [capture writer](simulate/evolution/test_capture_writer.py)。資料交接或固定 IQ parity 不代替完整 density 驗收。

## 決策

### 測試進程的 QApplication 所有權

**規則。** 需要 Qt 的測試與 fixture 一律直接或間接宣告 pytest-qt `qapp`，不覆寫它，也不自行建立、替換或析構 app。每進程至多一個，按需取得並持有到進程退出；巢狀 pytest 沿用。驗 app 本身的生命週期才隔離至子進程，其他測試只清理各自擁有的 Qt 物件。Qt slot 與虛擬方法保留 pytest-qt 的預設例外捕獲；否則未處理例外可能在沒有 pytest traceback 的情況下中止 worker。

[Qt 進程守衛](_qt_process.py)也接管已存在的產品 `QApplication`。teardown 檢查它未被換掉或析構、進程未出現其他類別的 app、C++ child 刪除後 wrapper 仍失效；最後一項不需先有 app。違規列在肇事 nodeid 的 teardown；同進程後續宣告 `qapp` 的測試報原肇事者，其他測試繼續。動態 `getfixturevalue("qapp")` 不受提前阻擋，不用它代替宣告。若已有非 `QApplication` 的 app，`qapp` setup 直接失敗。

測試啟動時強制 Qt offscreen 與 generic theme。Linux 指定 Matplotlib 隨附的 DejaVu Sans 及 slight hinting，因文字寬度也受 hinting 影響；[bootstrap](_qt_process.py)管理每進程私有字型設定與 cache，非 Linux 不改字型設定。

**依據。** 使用者 2026-11-27 裁定。見[巢狀 pytest 為何會破壞 app 及其 wrapper](../docs/discussions/2026-11-27-qt-app-owner.md)。

### pytest 中的 Matplotlib callback

**規則。** [Matplotlib 測試 plugin](_matplotlib_callbacks.py)在外層 pytest 載入 conftest 前安裝，讓新建 `CallbackRegistry` 省略的例外處理器用 `None`，帶原 traceback 重拋。避免同一錯誤因前面的測試建過 app 就只印到 stderr 而漏報。明定的處理器、已建 registry、一般 stderr、產品 runtime 與 pytest-qt 的例外處理不變。巢狀 session 沿用，外層退出才還原預設。

**依據。** 使用者 2026-12-03 裁定。見 [Agg callback 的對照與取捨](../docs/discussions/2026-12-03-pytest-matplotlib-callbacks.md)。

### 實驗定義的快照比較

**規則。** 改到 Form、adapter 或預設值時比較 base 和 candidate 的 [Entry 快照](../tools/README.md#entry-快照)。範圍是所有註冊入口的 Form 欄位樹、preview 及 cfg，不含編譯程式、包絡與寫回提案。實作者逐條判讀變更是否預期，land review 對 target branch 再比。快照和判讀留在 task scratch，不入庫或進 gate；改預設值不用維護 pytest 期待值。快照工具本身以合成 adapter 驗框架；Run、Save、Analyze 按[實驗定義](#實驗定義)選 stage。

**依據。** 使用者 2026-12-05 裁定。見[快照為何比較兩次輸出及 CZ gate 重播](../docs/discussions/2026-12-05-entry-snapshot.md)。

### Analyze GUI 接線的核對

**規則。** 改到實驗 adapter 提供給 GUI 的 Analyze 或 PostAnalyze 選項、摘要行或寫回提案時，在 task scratch 用合成的 Run 與分析結果直接呼叫 [adapter 的公開方法](../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)。合成資料要走到這次改的分支。核對選項的預設、摘要文字，以及每筆提案的目標、數值、誤差、`selected` 與 `note`，不執行 Apply。

Probe 直接呼叫 core 的分析，快照只比 Form、preview 與 cfg，兩者都看不到這段。例如讀出鏈 T1 的標準誤大於 T1 時，若仍預先勾選 T1 與樣本紀錄，兩種驗收仍會通過。

**依據。** 使用者 2026-12-16 裁定，適用全 repo 的實驗定義。

## UI 驗證

框架 UI 改動走下列元件情境；實驗定義包含 live plot 或分析畫面時走離線 probe，不要求 ComponentDriver 走查。同時改兩側就各做一次。存檔 PNG 的版面看[圖形指南 R7](../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)；前端嵌入和指標座標依 [ADR-0092〈圖以固定存檔幾何排版〉](../docs/adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版)分開驗。

### 框架 UI

1. 在 owning module 的 `tests/` 用合成 adapter 建情境。啟動與 teardown 可用公開 fixture；操作與判定只經 [`ComponentDriver` 的公開操作與快照](gui/_user_input/driver.py)，直接呼叫 Controller／`MainWindow` 指令的 smoke 不算。
2. 依使用者可見文字或既有 objectName 操作，送真鍵盤／滑鼠事件。不繞過 disabled、hidden 或全被 scroll viewport 裁掉的元件；可見區域依 Qt，不偵測其他 OS 視窗遮蔽。下拉選項 tooltip 要先開選單，再用 `hover_option` 在可見選項停留，不選取。
3. 判定具名可見狀態，如底部 status、元件可用性、tooltip、對話框、欄位值、圖例、軸標及可見曲線數。不讀 Controller、state store、私有屬性或結果資料。圖磚可比較 Figure 邏輯大小與成像像素邊界，包含 Data 縮圖及 `View figure`；曲線觀察只讀公開 Matplotlib artist 的可見狀態，仍看 PNG。背景完成用 [Qt owner-loop 等待](#qt-owner-loop-等待)。
4. 每步把視窗 PNG 存到呼叫端的 task scratch 或 `tmp_path`。回報驗證結果（`review-done`）前親自看過每張圖，留下重跑命令、路徑與判讀。使用者走查外觀及操作手感，不代替行為驗證。

### 實驗定義

1. 在 task scratch 寫 probe，import 受影響 Experiment 與它的 Cfg／Result 型別。用型別化物件填完整 cfg 及分析 options，不從 GUI Form 組 cfg 或手寫 JSON cfg。先過 Pyright、Ruff 再執行。依 [Lab 離線驗收](../zcu_lab/README.md#實驗定義的離線驗收)準備腳本與命令，按 [probe API](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)建環境和處理失敗清理。
2. Run、存檔映射、分析分別選 `run_stage`、`save_stage`、`analysis_stage`。改到哪一階就驗哪一階，不必串完整流程。記錄 cfg、Result、options、環境接線、seed、精確命令、exit status、階段輸出；失敗保留原 traceback，不把殘留檔案當成功證據。
3. 核對 run record 的 shape／dtype。存檔通常要 `roundtrip_equal is True`，另判讀 `cfg_issue`。已知不存的 run-only 欄位先記原 record 的差異，再用副本驗其餘欄位；[probe 的 `compare_roundtrip`](../lib/zcu_tools/experiment/probe/_comparison.py)定義怎麼比。分析要判讀實際輸出，fit 後段拋錯則[查看同一 `Plots` 的殘留圖](../zcu_lab/README.md#準備-python-檔)。
4. 保存該階段的每張 PNG，逐張開啟並記錄路徑、預期和實際判讀。核對曲線或熱圖、軸標、單位、圖例和改動涉及的外觀。預期有圖卻沒有就記驗收缺口；檔案存在或數值通過都不等於看圖。[R7](../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)界定 Agg PNG 能驗的範圍。
5. 若也改到 Form、adapter 或預設值，做[快照比較](#實驗定義的快照比較)，交付時附逐條判讀。改到 Analyze 選項、摘要行或寫回提案，做[接線核對](#analyze-gui-接線的核對)。新增實驗另依[新實驗檢查清單](../zcu_lab/v2/experiment-authoring.md#寫新-experiment-時的檢查清單)開 GUI 給提出需求的人看過再交付。

Probe 驗 core 與存檔，不經 adapter 或 GUI lifecycle。`analysis_stage` 直接呼叫 `Experiment.analyze`，不驗 GUI [capability](../zcu_lab/v2/gui-contracts.md#capability-宣告與實作)或 [lifecycle hooks](../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks)如何建立 Analyze options、發布摘要，也不建 writeback draft。離線通過不代表實機校準、物理模型，或 [R0 讀者包](../zcu_lab/v2/figure-style.md#組讀者包)已驗收；需要同次 Run 的證據不能用不同 Run 的圖及摘要拼接。框架 stage 測試用最小合成實驗，不逐家族驗 fitting 回復真值。

## GUI 等待與清理

### Background work 的 teardown

Worker 完成後，queued signal 仍可能等待 owner thread 交付。等 worker 和交付都完成，再刪除 view 或釋放 runner，否則下一次事件泵可能 dispatch 到已釋放的 C++ 物件。持有 Measure `Controller` 呼叫公開 `close()`，不讀內部 runner；它停止 admission 並等交付，`TimeoutError` 不吞。直接持有 `BackgroundRunner` 則用 `quiesce()`，見 [device service fixture](gui/session/services/test_device_manager.py)。單次 `processEvents()` 只適合 flush 已排入的事件或 layout，不證明背景工作停下。

### GUI 可見視窗的 teardown guard

[GUI `conftest.py`](gui/conftest.py)在 fixture 清完後直接取樣，報失敗 nodeid 及殘留 top-level 視窗的 class、objectName、標題，保留原 teardown 錯誤。不先 GC、drain 或送 `DeferredDelete`，也不代關視窗。[可見視窗守衛的裁定](../docs/discussions/2026-11-17-gui-teardown-visible-window-guard.md)解釋取樣時機；app 和 wrapper 由[進程守衛](#測試進程的-qapplication-所有權)另查。

只關閉並釋放自己建立或明確登記的視窗，不以「新增 top-level」推定擁有。Widget 先 `close()` 再 `deleteLater()`；已安排自行刪除的對話框可能已由 pytest-qt 交付事件，teardown 不能假設還在。Measure `MainWindow.close()` 會進互動式非同步 shutdown；測試做完 owner shutdown、drain 與自己擁有的 callback／硬體清理，再呼叫公開 `dispose()`，不另 `deleteLater()`。Hidden widget 仍須由 owner 釋放，QObject filter 或 scheduler 不用 QWidget 的 close 模式。

### GUI plotting 狀態的 module guard

[Module guard](gui/conftest.py)比對前後 shutdown 旗標與 live container attachments。Setup 若見 shutdown 或 attachment，先派送 `DeferredDelete`、GC 再取基準；teardown 只有與基準不同才清理並重查。只剩弱引用的 figure 不算污染。持有 `FigureContainer` 先 `clear_dynamic_canvases()`，再關閉、釋放自己的 Qt stack。Pyplot Qt manager window 也由建立它的 fixture 關閉並釋放。

### 等待、時間與完成條件

先安排能保證到達的事件，再以 responder、受控 owner queue、release 與 join 建立先後。呼叫前 `attempted` 只證明準備呼叫，不證明已排隊、取得 admission 或進鎖競爭。不要以正向短時限、固定 sleep、秒數上界、retry 或 skip 驗成功。外層通常設 30 秒 watchdog，旁註為何等的事件必達；只防掛住，不驗效能或把收到 cancel 視為已停止。即使失敗也在 `finally` release blockers、join、傳回 worker 例外，再關 session 或釋放 Qt 物件。

驗 timeout 或 debounce 時控制外部 timer／虛擬時鐘，明確交付到期事件並驗返回值、副作用及後續仍可完成的行為。只有公開契約保證同分支才用零時限 poll；timeout 不代表 cancel 或證明 worker 已抵達。這個做法不取代物理 duration、production 計時或離線 benchmark。

要觀察 RPC／transport，可在公開方法委派前暫停、記錄或 set Event，原參數、回傳與例外照傳，不替換 admission、序列化、cancel、save，也不讀寫私有 lock 或狀態。Mathtext 鎖測試對第三方 `matplotlib._mathtext.Parser.parse` 的觀察只准用於這個協作者：從公開 parse 走真鎖，保留 install／prewarm、fresh expression、還原 patch、release／join。Matplotlib 升級核對該路徑，消失就失敗，不 skip 或 fallback。

### 負向敏感窗與事件終止取樣

只有缺少公開抵達點，且要驗證某事未發生，才用短負向窗。在案例旁寫缺哪個抵達點。時間只改變抓錯機率，不能讓正確實作因負載失敗；不宣稱競爭者已排隊，也不把敏感窗換成沒有同步的 `is_set`。互斥案例由 responder／recorder 記錄進出，holder 未 release 就進入要失敗，release 後 join 並驗完整順序與終局。Blocking waiter 的 pending poll 不證明下一次 blocking await 已抵達。

Finish-boundary hammer 由 leader 完成或 release 等事件終止，之後 join。不能要求 N 次短 wait 內看到某個交錯；仍驗 close-once、空 registry 或 before／after 等終局。若需新的 production 同步接縫，交任務決策者裁定，不以 backlog 代替修復。

### Qt owner-loop 等待

真實 Qt signal 與 owner 交付用共用 `qapp` 及 [`qt_until(completed, label=...)`](gui/_qt_waits.py)，不另寫 duration helper 或換 pytest-qt 等待 API。零間隔 QTimer 每個 owner-loop turn 取樣受控 Event 或公開終局，成立才成功。獨立 30 秒 watchdog 防掛住；取樣次數、時間與 queue arrival 不是成功條件。Helper 傳出 predicate 例外，不在 predicate 內重入阻塞 RPC。非 Qt 契約可用既有 manual owner scheduler。

Debounce 測試不使用 `QTest.qWait`、定時退出的 `QEventLoop` 或 stub 掩蓋未交付。等 async device connect 同時觀察成功與 `operation_failed`，等其中一項已交付才斷言，以免失敗路徑掛住。

## Program 與 IR 回歸

Compile regression 先找 [module integration](program/v2/test_modules_integration.py)的同一契約，用該檔的 `_make_prog(modules=[...])` 建構，再從編譯結果檢查該案區分的語意。Register-driven repeat 的 count 要有合法 producer，例如從現有 sweep index `LoadValue` 載入；branch 用現有 loop 的零起算 index，case 只計局部 timeline。Parallel body 經公開 compiled timing 檢查共同起點和逐點最大結尾。

### LoadValue 壓縮閾值

依 [DMEM tables](../lib/zcu_tools/program/v2/modules/README.md#dmem-tables)選跨壓縮閾值且可 packing 的輸入。壓縮路徑可用 64 個值，非壓縮路徑用 3 個值。[Lookup 回歸](program/v2/modules/test_dmem.py)須驗 [tProc shift-count 限制](../lib/zcu_tools/program/v2/README.md#打包的-data-memory-lookup)下 register／data-memory 的取值，僅看物理模擬事件不足。

### Dispatch 與最佳化 guard 驗收

[IR pass reference](../docs/reference/ir-pass-behavior.md)說明 pass 做什麼。從[公開 IR pass 或 pipeline](program/v2/ir/)用有效 block 驗輸出；不要以 `_optimize_tree()` 物件身分判斷改動，或繞過 block 不變量測私有方法。`estimate_*` 接受 `list[IRNode]`，fixture 宣告此元素型別，不傳 invariant 的 `list[BasicBlockNode]`。

Register-driven unroll 要有非空 body、可用 register，以及足夠時間與 PMEM 預算。[Loop pass 的 jump-table 案例](program/v2/ir/test_ir_passes_loop.py)有可用 register 與 `pmem_budget=1024` 的 setup。[Pipeline 測試](program/v2/ir/test_ir_passes_optimization.py)從 branch 目標驗 dispatch，例如用 `PipeLineConfig(pmem_capacity=512)` 明配低容量。`disable_opt` 用有效 block 輸入並比 IR，不斷言 `_process_block` 是否被呼叫。驗 peephole 分清可清掉的 `IR_` 註記與必須保留的 `NOP`。驗 constant unroll 填顯式 `IRLoop.trip_count`，不從 QICK loop asm 形狀推論。

### Cfg 解析測試的 import 注意事項

持久 Spec 及引用展開用 `zcu_tools.cfg_model.ModuleCfgFactory` 或 `WaveformCfgFactory`；經 `from_raw` 注入明示 resolver、asset capability 的 `CfgValidationContext`，不需要這些依賴的 inline cfg 可省略 context。Native program cfg 的轉換用 `zcu_tools.program.v2.modules.ModuleCfgFactory`。Unknown cfg 的負向案例須不在 `ModuleCfg` union，才能驗 factory 的拒絕而非某個已登錄類別。
