**讀者：** framework-dev、agent。放置或搬遷測試、找 fixture、選執行範圍，並按改動選專項驗收。

# 測試套件

本頁管測試的[路徑對應](#路徑對應)、[狀態隔離](#狀態隔離)與執行方式；[程式碼品質〈測試驗證可觀察契約〉](../docs/code-quality.md#測試驗證可觀察契約)管測試範圍和斷言。本頁的 task scratch 指[目前任務的暫存目錄](../docs/workspace.md#暫存檔生命週期)。

跑測試先看[選集與命令](#執行測試套件)。寫測試前先看[各層驗什麼](#測試分工)。新增或搬遷測試先找[案例位置](#放置新增測試)與[共用 fixture](#fixture-與測試支援碼)，搬檔時另做[搬遷驗收](#搬遷驗收)。

| 改動 | 專項驗收 |
| --- | --- |
| 框架 UI 或 `zcu_lab/` 實驗定義 | 實作與 review 前讀 [UI 驗證](gui-validation.md#ui-驗證)，依改動選元件情境或離線 probe。 |
| GUI 測試、繪圖或背景工作 | 依 [GUI 等待與清理](gui-lifecycle.md)核對 Qt 事件、callback 與 teardown。 |
| Program、IR 或編譯輸入 | 用 [Program 編譯與回歸測試](program.md)選 fixture，核對編譯結果與最佳化條件。 |
| 模擬後端、FTF 或模擬取數 | 依[模擬精度與取數測試](simulation.md)選接縫。要量耗時，另從[開發工具](../tools/README.md)選計時方式。 |

| 管轄本套件的 ADR | 用它決定什麼 |
| --- | --- |
| [ADR-0072〈分層〉](../docs/adr/0072-module-boundaries.md#分層) | 框架測試與 lab 定義的依賴及驗收分界。 |
| [ADR-0092〈圖以固定存檔幾何排版〉](../docs/adr/0092-experiment-figure-presentation.md#圖以固定存檔幾何排版) | 存檔 PNG、前端嵌入及互動畫布各驗什麼。 |
| [ADR-0096](../docs/adr/0096-simulation-validation.md) | 模擬的前端、取數、後端精度與效能分開驗收。 |

## 測試分工

**規則。** 每條規則由擁有它的模組完整驗證。其他層只驗自己多做的事，也就是拿掉這一層的程式碼後會壞掉的行為。

| 層 | 驗 | 不驗 |
| --- | --- | --- |
| 擁有規則的模組 | 每個分支與邊界，失敗後留下什麼 | 誰呼叫它 |
| GUI 服務與草稿，不開視窗 | 狀態怎麼變、發布什麼事件 | 檔案內容、owner 的其他無效輸入 |
| GUI 視窗 | 每個使用者操作走一次，看得到結果或被擋的原因 | 數值邊界、參數組合 |
| RPC | 參數解讀、回覆格式、每類錯誤對應的錯誤碼 | 回滾、檔案內容 |
| MCP | 呼叫哪些 RPC、停在哪一步、怎麼回報 | GUI 內部狀態 |
| Notebook | 參數怎麼轉成 owner 的輸入，錯誤原樣傳出 | owner 的規則 |

- **協作者。** 上層用真的 owner，走一個成功和一個失敗。MCP 用假的 RPC 回覆，每條寫入流程另留一案從 MCP 走到真 GUI。
- **視窗案例。** 每個使用者操作用真鍵鼠走一次，其餘情況不開視窗驗。相關操作可以在同一案依序做，每個操作後各自斷言。例如四個 Reset 按鈕在一案依序按，「只還原自己那組」不開視窗驗。
- **參數化。** Owner 的每個分支或邊界一案，互不影響的維度不做全組合。其他層每類錯誤留一個代表。便宜的 owner 案例不必特地刪。
- **截圖。** 長期測試不截圖，除非斷言要讀像素，例如縮圖有沒有被裁掉。能查元件屬性或圖層狀態時不讀像素。

代價是上層繞過 owner 時不一定抓得到。例如 RPC 若自己寫檔，RPC 測試不會發現。

**依據。** 使用者 2026-12-30 裁定。同一條規則以前常在每一層各驗一遍，而開視窗的案例平均比不開視窗的貴數倍。`550604217` 的 fluxdep GUI 測試在 Numba 快取已建好時跑兩輪，兩輪都是 `ui/` 280 案平均每案 1.4 秒，不開視窗的 284 案 0.14 秒。只留幾條完整流程的做法被否決，因為按鈕沒接上時可能漏抓。

## 放置新增測試

1. 先找擁有這項行為的模組及既有測試。在同一契約的測試檔加 regression。責任可獨立命名時才另建 `test_*.py`，不按票號或階段切檔。依語意判讀名稱，例如 `T1` 可指物理量。案例名稱寫情境與預期結果。
2. 依[路徑對應](#路徑對應)找到目錄，跨模組測試放在擁有整合行為的一側。不要另建頂層 unit／integration／e2e 目錄。Notebook helper 的公開契約放在 helper 的模組路徑，不必為了測試把它提升成通用工具。
3. 核對這次新增的斷言可區分正確和錯誤結果，再依[公開接縫與協作者替換規則](../docs/code-quality.md#測試驗證可觀察契約)選測法。碰到 registry 或 cache 時，先查所在目錄的 fixture 與 guard。

依 [ADR-0072〈分層〉](../docs/adr/0072-module-boundaries.md#分層)檢查框架測試是否依賴 lab 定義。Review 在正常目錄布局查 import，不靠搬開 `zcu_lab/`、改 `ZCU_LAB` 或裝 import hook。[實驗定義](gui-validation.md#實驗定義)另有離線流程。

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

這張表列測試入口。各入口只驗[自己那一層的事](#測試分工)，不重驗同一條規則。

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

一檔專用的 fixture 留在測試檔。跨檔共用放到最近的 `conftest.py`，全套件才放 root。目錄決定可見範圍，`scope=` 決定實例活多久。

與測試目的無關、語意相同的接線可以共用。多個案例要核對同一項契約時，可以共用相同的預期值與斷言，避免改規則時漏改一處。
把決定情境的前提留在案例裡。擁有規則的模組即使斷言相同，也保留能分辨不同錯誤的案例。其他層依[測試分工](#測試分工)留代表。若要追多個旗標才看得懂，分開寫。

不 import `conftest.py` 或其他 `test_*.py`；可匯入的 builder、fake 和 recorder 用獨立支援模組。替身沿用[型別契約](../docs/code-quality.md#在適當位置建立資料與錯誤契約)，用相容 fake；fixture 型別過寬時用 runtime assertion 收窄。故意輸入錯型別的案例不把公開簽名放寬成 `Any`。

| 需要 | 入口與用法 |
| --- | --- |
| 暫存專案、資料與裸 `tempfile` | 優先明傳 `tmp_path`。[Root fixture](conftest.py)替裸呼叫配置進程私有目錄並還原；[`ContextDirectoryGuard`](_temp_directory_guard.py)報 `context-*` 首次殘留的 nodeid。裸呼叫仍須清理，guard 不掃全域 `/tmp`、顯式的外部 `dir` 或子進程。 |
| Qt application、輸入、對話框 | 宣告 [pytest-qt `qapp`](gui-lifecycle.md#測試進程的-qapplication-所有權)；用 [`ComponentDriver` 的鍵鼠操作與觀察介面](gui/_user_input/driver.py)取樣可見狀態。Widget 有 `DialogPresenter` 接縫時，注入 [`RecordingDialogPresenter`](gui/_dialog_fakes.py)；未經該接縫的互動才替換實際對話框協作者。 |
| Measure 啟動、重開與真實 UI | [`launched_measure_app`](gui/app/measure/_app_launch.py)組裝 window、remote adapter 與 MCP client；由呼叫端擁有生命週期。 |
| Device registry、driver、控制面 | [Device `manager`](device/conftest.py)每案新建，不代關閉。Registry 用真 `FakeDevice`；service 若要注入不是 `BaseDevice` 的替身，用 [`FakeDeviceRegistry`](gui/session/services/_device_fakes.py)。Control forwarding 用 [typed recording fakes](gui/_control_fakes.py)與表驅動契約；signal、event disposer、rebind 則驗可觀察交付。 |
| 編譯、module 宣告或取數 | 依序選 [QICK 編譯 fixture](program.md#qick-編譯-fixture)、[Module declaration fixture](program.md#module-declaration-fixture)或 [Offline acquisition transports](program.md#offline-acquisition-transports)。 |

## 搬遷驗收

本節管搬檔。重新設計測試時不逐案對照，改為依[測試分工](#測試分工)列出該保護的行為，並說明怎麼確認沒漏抓，例如在產品程式刻意放入錯誤，比較新舊測試。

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

測試函數內不平行化計算，`-n 0` 單案預算低於 30 s；用 `--durations=0` 檢查。先用小合成模型、解析解、不變性或最小輸入對照獨立解。完整精度或效能量測留給任務的量測腳本。[Evolution 精度矩陣](simulation.md#evolution-精度矩陣)列參考解成本的處理順序及唯一具名例外。

單案自己啟動的 CPU 密集 worker、thread 或 process 建議不超過兩個，以免和其他 pytest worker 搶 CPU。RPC、I/O 和等待中的 worker 不計。需要更多時在測試旁寫理由，不以數量判為違規。[BLAS 啟動設定](_blas_environment.py)為 xdist worker 預設單執行緒，尊重呼叫端設定，不改 serial。

Store 回歸驗工作量，不斷言秒數。用合成資料從公開讀寫接縫計數，例如觀察外部編輯後重新驗證、內容不變時重用已驗證的快照。不要替換被測私有函式。真正的延遲另用同一 harness、同資源設定背靠背比較；見 [Store 讀取效率的回歸與量測分工](../docs/discussions/2026-10-23-store-read-efficiency.md)。

### 暫存與冷跑

[Root conftest](conftest.py)替各次 pytest 配置獨立 basetemp，呼叫端傳 `--basetemp` 時沿用其路徑。GUI persistence 與 session discovery 使用進程私有 `ZCU_TOOLS_CACHE_DIR`，不是 basetemp。巢狀 pytest 結束也不還原；由 [cache bootstrap](_cache_environment.py)在進程退出時清理。

同一 worktree 的 workers 與多次 pytest 共用 `.pytest-tmp-numba-cache`，不使用呼叫端的 `NUMBA_CACHE_DIR`。日常保留；刻意冷編譯時，先確認該 worktree 沒有 pytest 使用 cache，只移除本 worktree 此目錄。這不重設 OS page cache 或 Python bytecode cache；磁碟命中也不是同進程暖 JIT。效能對照記錄初始 cache 狀態、選集、worker 數、順序與成本。Simulator 版本隔離見 [Numba machine-code cache](../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)。
