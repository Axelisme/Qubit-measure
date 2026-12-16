# `tests/` — test suite

**讀者：** framework-dev、agent。查閱測試的 owner、fixture、執行方式與搬遷驗收契約。

本頁說明 `tests/` 的案例歸屬、fixture 與搬遷方法。測試範圍和斷言的品質判準見 [程式碼品質](../docs/code-quality.md)，環境和驗證流程見 [AGENTS.md](../AGENTS.md)。後半保留 GUI／硬體測試的局部注意事項；不要把歷史案例當成新測試的範本。

## 放置新增測試

1. 先找同一個可觀察行為或契約的既有測試檔。新增 regression 優先放在該檔；同一 owner
   有不同且穩定的責任時，可以拆成另一個 `test_*.py`，不按 ticket、phase 或 part 切檔。
   `T1` 等名稱也可能是真實物理量，依情境判讀，不靠字面判為 ticket 名。
2. 目錄依 owning module，沿用 [AGENTS.md](../AGENTS.md) 的路徑對應：`tests/scripts/`、
   `tests/tools/`、`tests/apps/`、`tests/mcp_servers/` 與 `tests/migrations/` 對應 repo root 同名目錄，其餘框架測試對應 `lib/zcu_tools/` 下的模組。
   `contract`、`parity` 是既有保留段，該段以下豁免，但前綴仍須對應；不因新案例建立新的豁免目錄。
   跨模組契約放在擁有整合行為的模組目錄，不按每個參與模組複製案例。
   Notebook 專用且已抽離的 helper 仍在其模組路徑驗證介面，不必提升為通用工具。
3. 案例按情境與預期結果命名，從模組接縫或公開契約檢查可觀察結果。
   文件、靜態內容、設定值及腳本旗標直接審閱；既有白箱或靜態檢查案例不因本頁宣稱已搬遷。
   不新增頂層 unit／integration／e2e 目錄，亦不測 Notebook／腳本的主要內容。

框架測試用最小合成 workflow／adapter，不 import `zcu_lab`。Adapter、workflow 與 recipes 的個別實驗流程與預設值不寫測試；只因實驗定義改動而失敗的測試應刪除，不修成固定 lab 行為。宿主最高接縫是 caller 的註冊清單，再從 Window、RPC 或 MCP 驗證結果。Review 檢查 tests 沒有 import `zcu_lab`，必要時以 grep 輔助。不暫移目錄跑 pytest，也不新增 `ZCU_LAB` 環境變數或 import hook，見 [模組定位 ADR](../docs/adr/0072-module-boundaries.md#分層)。

## Fixture 與測試支援碼

Fixture 放在能覆蓋使用者的最小合理目錄：只供一個檔案用的留在檔內，跨檔共用時
放最近的 `conftest.py`。`conftest.py` 管理 pytest 注入及生命週期；一般 builder、fake 或
recording adapter 放明確可 import 的支援模組，不把 `conftest.py` 當 library，也不從另一個
`test_*.py` 匯入。Fixture 的可見範圍取決於所在目錄，`scope=` 則決定實例的生命週期；
不要為了少建幾次物件把 fixture 提升到更廣的可見範圍。Root fixture 必須具有全套件用途。
相似 setup 只有在代表相同語意時才共用；不同責任不為減少行數而塞入帶多個旗標的萬用 fixture。

框架測試的期望值不寫死 profile 數值，例如時脈、`ticks_per_us`、fabric、f_dds、channel 數與 PFB 間距。
期望值從測試自備的 YAML fixture 經 `build_soccfg` 與公開的時脈換算 API 推導，
或改用不依賴數值的性質斷言，例如兩個量化結果相等、單調或整除。
只有測 builder 的推導公式本身時，才用一份專門的小 YAML 搭配手算值。
改 bitfile 或 mock 參數後，測試照常通過，不必跟著改。

GUI 情境從 [`gui/_user_input/`](gui/_user_input/) 匯入 `ComponentDriver` 與鍵盤／滑鼠 helper，
既有 `tests.gui._user_input` import 路徑不變。`driver.py` 負責 selector 與操作 policy；
`selection.py` 共用可見性、modal 與唯一匹配規則。`input.py` 發送事件，`collections.py`
處理 table／tree viewport，`menus.py` 管理 menu／file dialog 的 nested-loop delivery，
`observing.py` 讀取可見快照與截圖。這些支援模組不宣告 fixture，視窗與 worker 生命週期仍由呼叫端擁有。

Root session fixture 將 `tempfile.tempdir` 指向 `tmp_path_factory` 建立的私有目錄，
結束時還原。每個 xdist worker 各有自己的目錄。專案根與測試資料優先明確傳入 `tmp_path`。
裸 `tempfile` 呼叫仍須負責清理。Session guard 檢查私有目錄中殘留的 `context-*`，
讓 session 失敗並列出首次觀察到它的 nodeid。Guard 不掃描全域 `/tmp`，避免其他 lane
同時跑測試造成誤報；顯式指定其他 `dir` 的呼叫與獨立 subprocess 不在此 guard 的範圍內。

## 決策

### 測試進程的 QApplication 所有權

需要 Qt application 的測試與 fixture 一律宣告 pytest-qt 的 `qapp` fixture 依賴。每個測試進程最多有一個 `QApplication`，按需取得，持有到進程結束。巢狀 in-process pytest session 沿用同一個 app。測試不自行建立、替換或析構 application，也不覆寫 `qapp`。

例如 measure MCP 測試需要 Qt 時，在 fixture 參數列宣告 `qapp`，不用 `QApplication([])`。這條規則適用於所有 pytest 測試目錄與 xdist worker。驗證 app 本身的建立、退出或析構時，把這些操作放在子進程；一般測試仍由各 owner 清理自己建立的視窗與 Qt 物件。

[Qt 進程守衛](_qt_process.py) 會接管觀察到的 `QApplication`，包括產品 runtime 先建立的 app。守衛持有它到進程結束，不把接管本身視為違規。Qt 載入後，守衛在每個測試 teardown 後檢查三件事：

- 原先觀察到的 app 沒有被析構或替換。
- 目前沒有非 `QApplication` 的 app，例如裸 `QCoreApplication`。
- C++ 擁有的 child 被刪除後，其 Python wrapper 仍會失效。沒有 app 時仍會用 QtCore 檢查。

進程已有非 `QApplication` 的 app 時，`qapp` 在 fixture setup 就失敗，避免測試用它建立 widget。守衛把違規寫進肇事測試的 teardown report，列出 nodeid、後果與修法。同一進程後續直接或間接宣告 `qapp` 依賴的測試在 fixture 執行前以 setup error 回報原肇事者；非 Qt 測試照常執行。這項阻擋不涵蓋 `request.getfixturevalue("qapp")` 的動態查找，請宣告 fixture 依賴。

測試 plugin 一載入就覆寫 `QT_QPA_PLATFORM=offscreen` 和 `QT_QPA_PLATFORMTHEME=generic`，不提供 opt-out。Linux 上也會在 Qt 載入前覆寫 `FONTCONFIG_FILE`。這份設定只掃描 Matplotlib 隨附的字型，將字型名稱解析成 DejaVu Sans，並固定使用 slight hinting。同一字型在不同 hinting 下也可能有不同的文字寬度；固定字型與 hinting 後，版面斷言不依賴機器的字型設定。每個測試進程使用自己的暫存目錄保存設定與字型快取，進程退出時清除。非 Linux 平台的字型設定不變。

pytest-qt 的例外捕獲預設開啟。Qt slot 或虛擬方法拋出未處理例外時，pytest-qt 以 traceback 回報測試失敗。

使用者於 2026-11-27 選擇所有權與例外捕獲方案：「好，我采用你的建议」。同日確認守衛行為、外部 app 接管與強制 headless：「都采用建议。」調查、比較與裁決見[測試進程的 QApplication 所有權與 Qt 進程守衛](../docs/discussions/2026-11-27-qt-app-owner.md)。

### pytest 中的 Matplotlib callback

在 pytest 載入 conftest 前，[Matplotlib 測試 plugin](_matplotlib_callbacks.py) 將新建 `CallbackRegistry` 省略的例外處理器設為 `None`。Callback 拋出的例外會帶著原 traceback 傳出，不再取決於進程是否已有 `QApplication`。明定的處理器照常執行，一般 stderr 輸出不會讓測試失敗。

巢狀 pytest 沿用外層設定。外層 pytest 結束後，新建的 registry 恢復 Matplotlib 預設行為。這項設定不改動已建好的 registry，也不改動產品執行期或 pytest-qt 的例外捕獲。

使用者於 2026-12-03 回覆「好，採用」。對照結果與取捨見[pytest 中的 Matplotlib callback 討論](../docs/discussions/2026-12-03-pytest-matplotlib-callbacks.md)。

### 實驗定義的快照比較

實驗定義的 Form、adapter 與預設值不寫進 pytest 的預期值。改動時用 [Entry 快照](../tools/README.md#entry-快照)在 base 與 candidate 各擷取一次並比較。實作者在 task scratch 逐條標記預期或非預期，land review 對 target branch 再比一次。快照與判讀都不入庫，所以改預設值不需要維護任何測試。

例如 CZ gate task 曾讓六個入口重新顯示原本隱藏的兩線載波欄位。只撤回那次修正再比較，compare 列出 12 條 `hidden` 差異，每個入口兩條。

這條規則涵蓋每個已註冊入口的 Form 欄位樹、preview 與 cfg。Run、存檔與分析仍依〈[實驗定義](#實驗定義)〉的 stage probe 驗收。編譯出的程式、包絡與寫回提案目前沒有快照。快照工具本身是框架程式，用合成 adapter 測試，不依賴 `zcu_lab`。

使用者於 2026-12-05 說明需求：「我只是不想要让频繁改动的实验被 Py test 给影响，不然我每次改实验改一些预设值，Py test 都会。报错很讨厌……」對分期提案回覆「好，那先是第一期，然后第二期可以考虑。」比較過的做法與裁決見[實驗定義的快照比較討論](../docs/discussions/2026-12-05-entry-snapshot.md)。

## UI 驗證

框架 UI 改動依下方元件情境驗收。`zcu_lab/` 實驗定義改動，包含 live plot 與分析圖的畫面改動，依下方離線 probe 驗收，不要求 ComponentDriver 走查。同時修改兩者時，分別完成兩種驗收。
依 [R7](../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)，只在固定幾何的 PNG 檢查圖面版面。
框架 UI 圖磚的驗收核對等比縮放、留白和無裁切，包含 Data 縮圖與 `View figure` 閱讀面。
互動畫布另核對縮放後的指標資料座標。

### 框架 UI

框架 UI 改動的驗收須包含元件驅動情境。情境使用
[`ComponentDriver`](gui/_user_input/)，依使用者可見文字或既有 objectName 找元件，
以真實鍵盤／滑鼠事件操作。Disabled、hidden 或完全被 scroll viewport 裁掉的元件不繞過。
可見性依 Qt visible region 判斷，不偵測 OS 層的其他視窗遮蔽。
啟動與 teardown 可用公開 fixture；情境本身只經 driver 操作與觀察。
直接呼叫 Controller／`MainWindow` 指令方法的 smoke 不算 UI 驗證，review 須標出這項缺口。

判定只讀 driver 的具名可見狀態快照，包括底部 status、元件 enabled／visible／tooltip、
可見對話框及其文字、欄位顯示值、圖例文字、圖上軸標與可見曲線數。
下拉選項的 tooltip 先用 driver 開啟選單，再用 `hover_option` 停在可見的選項上。此操作讀取 Qt 顯示的 tooltip，可另存其截圖，不選取項目。
圖磚驗收也可讀可見 Figure 的邏輯尺寸與渲染圖像的像素邊界。
曲線觀察只讀公開 Matplotlib artist 的可見狀態，仍須看 PNG 確認外觀，不拿結果資料當判定。
不讀 Controller、state store 或私有屬性。
背景工作依下方的 [Qt owner-loop 等待](#qt-owner-loop-等待)規則，用公開終局條件等待。

框架情境用合成 adapter，放在對應 owner 的 `tests/` 路徑。
每一步將視窗截圖存為 PNG 到呼叫端指定的 task scratch 或測試 `tmp_path`。
Agent 在 review-done 前須跑完情境並親自看過每步截圖，留下精確重跑命令、截圖路徑與判讀結論。
使用者走查只判斷外觀與操作手感，不承擔行為測試。

### 實驗定義

改動 lab 實驗定義（含畫面）時，在 task scratch 寫 Python probe 檔，import 受影響的 Experiment 與它自己的 Cfg／Result 型別。
以型別化物件填寫完整 cfg 與分析 options，不用 GUI Form 自動組 cfg，也不手寫 JSON cfg。
先對腳本跑 Pyright 與 Ruff，兩者通過後才執行。
命令與腳本片段見 [zcu_lab 驗收說明](../zcu_lab/README.md#實驗定義的離線驗收)，
API 契約見 [experiment probe](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)。
新增實驗另依[新實驗檢查清單](../zcu_lab/v2/experiment-authoring.md#寫新-experiment-時的檢查清單)開 GUI 給提出需求的人看過，才交付。

改動也觸及 Form、adapter 或預設值時，另依 [Entry 快照用法](../tools/README.md#entry-快照)在
base 跑 `capture --output "$scratch/before"`，在 candidate 跑 `capture --output "$scratch/after"`，
再跑 `compare "$scratch/before" "$scratch/after"`。在 task scratch 逐條標記差異為預期或非預期，交付時附上判讀。
差異也可能出現在未直接修改的 adapter。Land review 對 target branch 比較一次並核對這些標記。
快照與判讀不入庫，不把 lab 預設值加進 pytest 或 gate。

依改動選擇階段，不要求串成完整流程。Run 改動選 `run_stage`，保存映射改動選
`save_stage`，分析改動選 `analysis_stage`。同時影響多個階段時分別驗收。
API 的輸入、輸出、生成器與比較規則由上述 experiment probe 文件擁有。

Stage probe 驗 core 與資料存檔，不經 adapter 或 GUI lifecycle。
`analysis_stage` 直接呼叫 `Experiment.analyze`，不驗 GUI 的 [capability](../zcu_lab/v2/gui-contracts.md#capability-宣告與實作)，
也不驗 [lifecycle hooks](../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks) 如何建立 Analyze options 與發布摘要，且不建立 writeback draft。
階段通過不等於完成 [R0 讀者包](../zcu_lab/v2/figure-style.md#組讀者包)，也不能用不同 Run 的圖和摘要補齊要求同次 Run 的代表驗收。

若只改 adapter 的寫回初選或理由，在 scratch 依
[作者指南〈Readout 分析與 writeback〉](../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)
核對公開 proposal 的 `note` 和 `selected`。框架的寫回測試仍使用合成 adapter。

Agent 在 review-done 前完成下列檢查，將證據留在 task scratch，不新增個別實驗的 durable tests：

1. 保存 Python 腳本、靜態檢查及執行的精確命令與 exit status。
   腳本保留 cfg、Result、options、環境接線與 seed；執行紀錄保留選用階段、回傳結果與錯誤輸出。
2. 核對 run record 的 shape／dtype 與預期資料形狀。驗證存檔時通常確認 `roundtrip_equal is True`，
   並判讀 `cfg_issue`。若 Result 有已知不保存的 run-only 欄位，按
   [probe 保存比較範例](../lib/zcu_tools/experiment/README.md#offline-experiment-probe) 記錄原 record 的差異，再用副本驗其餘欄位。
   驗證分析時記錄實際 analysis 結果的判讀。
   階段會傳出原始例外，失敗時記錄階段與 traceback，不以殘留檔案當本次成功證據。
   若 fit 在畫出量測 trace 後才拋錯，按 [lab 的殘留圖檢查範例](../zcu_lab/README.md#準備-python-檔) 查看同一 `Plots`。
3. 將選用階段的每張 PNG 保存到 scratch，親自開啟並逐張記錄路徑、預期畫面與實際判讀。
   核對曲線或熱圖、軸標、單位、圖例及本次變更影響的外觀。
   只有檔案存在或數值結果通過不算看圖驗收。預期有圖卻未產生時，記錄為驗收缺口。

Analyze-only probe 的 Agg PNG 可驗收哪些改動，見 [R7〈在固定存檔幾何檢查版面〉](../zcu_lab/v2/figure-style.md#r7在固定存檔幾何檢查版面)。

環境建構與清理由 [probe API 契約](../lib/zcu_tools/experiment/README.md#offline-experiment-probe) 規範，腳本須覆蓋失敗路徑。
離線驗收不代表實機校準或物理模型已獲驗證。
框架的 stage 測試用最小合成實驗，兩個生成機制用合成模型與 population 測試。
測試不 import `zcu_lab`，不逐家族驗證 fitting 回復真值。

## 搬遷驗收

搬檔前列出舊檔到新檔的案例映射，確認每個情境、斷言與 marker 都有對應；搬檔後
比較 pytest collection 與 marker，核對 fixture lookup、覆寫與生命週期，並跑受影響選集及共同父目錄。
涉及共享狀態時，驗證不同執行順序與平行選集。先做純搬檔，再另外審查斷言改寫與重複案例刪除。
檔案移動可能改變 `conftest.py` 的 fixture lookup；案例總數相同不能取代上述核對。
本頁不代表現有測試已搬遷。

## 執行測試套件

受管理 worktree 的 Python 指令按 [AGENTS.md](../AGENTS.md) 使用 `uv run --directory <worktree> --no-sync --`。
同一 checkout 內並行的 pytest 呼叫各自使用 `.pytest-tmp/<pid>-<隨機字串>` basetemp，結束時只清理自己的目錄；明確指定 `--basetemp` 時沿用呼叫者的路徑。
選集與平行化由 pytest CLI 決定。開始前確認所用環境安裝 GUI/client 測試需要的 optional dependency。

pytest 全域 warning filter 只放第三方 noise（例如 `qick` / `scqubits` 在 Python 3.13
import 時的 invalid-escape `SyntaxWarning`）。本 repo 的 production warning 不應全域 suppress；
若 integration test 允許某個 fit fallback warning，使用 test-local `filterwarnings` marker
標註該測試的預期退化。

pytest 預設使用 `-m "not slow and not sim"`，排除慢測試與模擬測試。
ticket 內只跑受影響選集。只有變更觸及 `lib/zcu_tools/simulate/` 時，才用
`-m sim` 或包含 sim 的受影響選集跑模擬測試。`-m` 會取代預設過濾，
若仍要排除慢測試，明寫 `-m "sim and not slow"`。
CPU lane 明確加 `not requires_opencl`，例如 `-m "sim and not requires_opencl"`。
裝有 `gpu` extra 與 FP64 OpenCL GPU 的 lane 用 `-m requires_opencl` 執行 GPU 測試。
缺少依賴或裝置時，這個選集報錯而非跳過。

### Evolution 精度矩陣

新增 family 或改 guard 時，同一個 diff 補兩類案例：該 family 的代表輸入；有數值 guard 的 family 另加一個剛好在 guard 邊緣內側的案例。整體步驟見 [模擬器維護流程](../lib/zcu_tools/simulate/maintenance.md)。

凍結數值的讀寫與 reference cache miss 契約由 `tests/simulate/evolution/test_frozen.py` 和
`test_reference_cache.py` 在公開 `simulate.evolution` 接縫驗證。
`tests/simulate/evolution/contract/family_pareto_reference_producer.py` 讀凍結數值，呼叫既有獨立 solver，再經 codec 寫 NPZ。
它不 import tools。工具單元測試可 import 受測工具，並用工具的公開 `Scene` 建 fixture。
Guard edge、sweep、history 與 multisegment accuracy 案例仍由下面的精度矩陣擁有，不從工具 producer 反向取得。

準備參考解時，呼叫端明示每份 index 的 solver，並傳入顯式 `--scene-cache` 路徑。
兩份小清單只存名稱與三個 hash。共用特徵場景與優勢候選的數值進 Git；歷史數值仍留共用快取。
路徑見 [Frozen Engine scenes](../tools/data/family_pareto/README.md#owner-與用途)。
v3 reader 拒讀舊容器，使用 producer 重建。對沒有共同浴群組的模型，payload 身份、point order 與 reference key 不變。
量測與成對工具共用每筆 name、physical_sha256、oracle_sha256、metadata_sha256 身份，不用 manifest 路徑或檔案 SHA。
求解必須先取得成本授權，並套用當次 heavy runner 與鎖的規則。這不是量測 preflight，也不保證既有 cache 已涵蓋全部場景。

```bash
uv run --directory "$PWD" --no-sync -- python -m tests.simulate.evolution.contract.family_pareto_reference_producer \
  --converged tools/data/family_pareto/frozen-synthetic.index.json \
  --interaction tools/data/family_pareto/frozen-real.index.json \
  --scene-cache /absolute/scene-cache \
  --cache /path/to/approved/reference-cache
```

`--converged` 與 `--interaction` 可重複指定。Producer 只讀 record 的 name、physical，既有 key 命中就讀取，只有 missing key 才用指定 solver 求解。
兩個內建 solver 都支援 secular bath 的共同浴群組。模型帶群組且 cache miss 時，其他 solver 不得發布結果。
若內建 solver 遇到帶完整 collapse operators 的 cache miss，producer 也報錯。
它不讀 metadata、不維護場景名稱清單，也不在失敗後換 solver。

Interaction solver 適用於每個 shot 只有一個 schedule level 的靜態 schedule，各 point 的 level 可以不同。
它在明示的 schedule 段邊界、drive 起訖與 sampled envelope knots 分段積分，以上一段的終點 density 繼續下一段。
各段保留絕對 carrier phase 與 pulse-local envelope time，不在邊界重設載波或包絡。
它用完整 drive 與精確 H0 interaction transform，不做 RWA。
兩次求解沿用 `rtol/atol=2e-10/2e-12` 與 `2e-12/2e-14`，完整 density 的最大絕對差須不超過 `2e-6`。
Solver 拒絕 continuous flux waveform、shot 內 schedule level 改變與 segment shifts。
分段是 solver 的內部做法，不需要另一份清單、producer 入口或旗標。
Reference key 不含 solver 身份，分段不改 key，既有 cache 命中時仍直接讀取。

加 `--scenario NAME` 時，producer 先在所有明確提供的清單中選取恰好一筆同名列，再讀該列 payload。
零筆會列合法名稱，多筆會列來源，兩者都在讀 payload 或呼叫 solver 前失敗。
未選列不需要 payload，也不會求解。不帶 scenario 時維持整批處理。
公開 `prepare_references(index, cache, scene_cache=..., solver=..., scenario=NAME)` 對單份清單提供同樣選取。
例如只準備某個已凍結場景，沿用上方命令並加 `--scenario idle_coherence`，且仍須取得 solver 成本授權。
所有選定數值檔載入成功才可求解。場景缺檔會列名稱、hash 與 scene producer 指令並失敗，不補建或求解。
測試以公開 `write_frozen_index` 和 `write_scene_record` 在 tmp_path 建立最小 fixture，不填共用快取。
既有極小 solver 回歸也只寫 tmp_path。

從 worktree 執行下列指令。先建立 `<log-dir>`，把它換成此次執行的輸出目錄。

```bash
uv run --directory <worktree> --no-sync -- \
  python tools/run_heavy.py --log <log-dir>/accuracy.log 1800 -- \
  pytest --rootdir <worktree> -c <worktree>/pyproject.toml \
  tests/simulate/evolution/contract/test_accuracy_matrix.py \
  -n 4 --dist=worksteal -m 'sim and not requires_opencl' --durations=0 \
  > <log-dir>/accuracy-receipt.json
```

`accuracy.log` 的 terminal summary 列出 family、案例數、最大 density 誤差、
最大參考收斂誤差、density 誤差最差的案例與狀態。
`PASS` 表示最大誤差不超過 `2e-3`。`FAIL` 保留超標數字，即使案例標了 xfail。
`NOT EXERCISED` 表示此次選集沒有該 family 或 backend 的觀察值，誤差欄顯示 `-`，不填 `0`。
`dop853/opencl` 另計實際走 GPU 的案例。GPU lane 選 `-m requires_opencl` 時，
矩陣用 `telemetry=True` 核對 GPU row 與 tableau 數，並驗證交接密度的 trace 與 Hermiticity。
GPU DP5(4) 選集包含合成的 960-knot 雙 tone 案例、10 µs 邊緣與其他 sampled 案例。
`tight-budget` 用小於 `1e-3` 的 budget 驗證 GPU 保留 DOP853。
CPU DP5(4) 的三個節點是
`test_cpu_dp54_density[cpu_dp54_short_sampled]`、
`test_cpu_dp54_density[cpu_dp54_two_tone_960]` 與
`test_cpu_dp54_density[cpu_dp54_duration_edge]`。
它們固定 `backend="cpu"`，用 telemetry 確認 tableau，再用獨立的 interaction-frame
Lindblad solver 比對完整 density。960-knot 案例在測試內建構 24 能階、100 ns 的雙 tone，
每個 tone 使用同一時間網格上各自變化的取樣包絡。不讀凍結資料或共用參考解快取。
案例數計算 case/family 觀察值，不是 point 或 segment 數。
同一輸入的 pinned、空歷史與暖歷史分別計數。

矩陣用 `routing.evolve(engine, source, batches, families=(family,))` 固定可用 family，
再從 `paths.segments_by_kernel` 確認實際路徑。
16 個 family 都有 pinned density 案例，預期 family 沒有執行任何 segment 時獨立失敗。
`multitone_gate` 的 `test_multitone_gate_dual_phase_density` 驗 Gaussian、sampled、flat-top 與 DRAG。
每種包絡跑 1 次或 7 次，重複時涵蓋固定與獨立變化的雙相位，完整 density 對獨立參考解。
`test_multitone_gate_mixed_phase_keys_density` 在同次 evolve 驗不同波形的 key，包含 constant+sampled pair。
這些小模型案例不代表長序列已通過精度或速度驗收。
精度矩陣只量通過 guard 的路徑。即使 `routing.evolve` 能完成精度拒收的段，該結果不產生矩陣的誤差觀察值。
各案例包含完整 complex coherence、relaxation 與 dephasing。模型尺寸依案例族區分：

- 兩能階：`low_carrier`、`linear_shaped`、`linear_plateau`、`nearby_carriers`、`adiabatic_ramp` 與 `history_gate`。
- 三能階：`idle_coherence`、`weak_plateau`、`strong_plateau`、`shaped_complex`、`two_carriers`、`continuous_flux`、`cheap_sampled_*`、`multisegment/final` 與 `dual_phase/*`。
- 四能階：`joint_gate_inventory` 與 `joint_constant`。

| 案例 | 固定的 family | 輸入 |
| --- | --- | --- |
| `low_carrier` | `slow_envelope` | 8 ns、20 MHz constant tone |
| `linear_shaped` | `single_tone_gate`、`shaped_sambe`、`period_table` | 24 ns、600 MHz、實數 sampled envelope、X-only 非圓形 drive |
| `linear_plateau` | `single_tone_rwa` | 24 ns、600 MHz constant tone、X-only drive |
| `nearby_carriers` | `common_frame` | 6.5 ns、600 與 630 MHz 的同 port constant tones |
| `adiabatic_ramp` | `adiabatic_map` | 8 ns、無 tone、弱非對易 flux ramp |

`single_tone_sideband` 使用 committed 合成 fluxonium (4,1,1) GHz、flux=0.40、
native cutoff=30、retained=6、N=3 的 d=18 joint 模型。初態是 dressed |e,0⟩，
600 ns 方波驅動 |e,0⟩→|g,1⟩，g_sb=1 MHz，之後等待五個 cavity lifetimes。
κ/(2π)=5 MHz，intrinsic capacitive Q=1e6 的 T1 仍在模型內。
它宣告 plateau targets 為 `floquet_period` 與 `t6`，idle companion 為 `t4`。
各 target 以 `families=("t4", target)` 固定，實際執行的 family 集合須正好是兩者。
另以預設選路的空／暖歷史對雙容差 oracle 比完整 density，reference 在同一 pytest worker 內共用。
`t6` 是 plateau 的直接積分 family，不代表 `dop853` family 通過。

這個案例允許超過〈測試成本〉每個測試 30 s 的預算：首次計算 18 態、約 760 ns 的兩級容差 lab-frame reference 是成本主體。保留原長度的理由是 joint dressed 模型是約化參數空間中其他案例不涵蓋的一軸，縮短序列會改變驗收的內容。它只在包含 `sim` 的選集執行；`worksteal` 把它的三個測試分到不同 worker 時，每個 worker 各算一次 reference。這是矩陣唯一具名的成本例外。之後新增或修改的案例在 `-n 0` 下超過 30 s 時，先依本節末的順序加本機 hash 快取，不新增第二個具名例外。

每個案例也保留預設選路的空歷史與暖歷史驗收。
`joint_gate_inventory` 的 20 點 sampled inventory 分別 pin `multitone_rwa` 與 `dop853`。
`joint_constant` 用相同模型保護 distinct-port constant 路徑。
[`test_routing_boundaries.py`](simulate/evolution/contract/test_routing_boundaries.py)
驗證 19 與 20 次 inventory 都能通過 `multitone_rwa` guard，並用 telemetry 驗證同 key 的抽查只活在一次 evolve。
`cheap_sampled_nearby` 通過抽查；`cheap_sampled_separated` 有兩個不同相位群，
`sampled_multitone_phase_sequence` 有六個。這兩個案例逐群驗證抽查失敗後退回，對照獨立參考解。
[`test_sampled_rwa_groups.py`](simulate/evolution/contract/test_sampled_rwa_groups.py)
驗證振幅極值、樣本與切片的精確分群、共享前綴，以及拒收不影響不同相位的群。
`sampled_multitone_short_sweep_32` 是 25 ns 的雙 tone 頻掃，用 32 能階與
`interaction_reference` 驗證完整 density。

同檔也驗證單次 pinned gate 的完整 density，並保留 20 點共享輸入的預設
`common_frame` 空／暖 history 驗收。
同檔從 `inspect_dispatch` 驗證逐 key 冷價的兩側。價格勝出的 gate 回 `selected`，即使只有一條 timeline 使用該 key。價格輸的 gate 若列入候選，回 `untested_after_short_circuit`。
實際 evolve 用 telemetry 驗證短 inventory 走 DOP853 且不建 gate。前次執行同 key 不影響這次比價。長 inventory 的建構成本不能攤提到另一個罕用 key。
固定 `multitone_gate` 略過成本比較，仍檢查結構。
[共同選路測試](simulate/evolution/contract/test_shared_multitone_routing.py)
用公開 inspect 與 evolve 檢查重疊群比價、RWA 拒收、gate 數值失敗及跨相位群、prefix 和 worker 的實際建構次數。
舊的 RWA 群價格與 OpenCL lazy check 測試以多家白名單排除 gate。
多段案例量整條 timeline 的最終誤差。混合路徑的每個 family 列出同一個最終誤差，
不是各段的局部誤差。
歷史案例另外驗證八點 inventory 的結果，並比較兩點輸入在歷史改變前後的實際路徑。
每條結果都對獨立的 full-Hamiltonian Lindblad DOP853 參考解。
參考解用 `2e-10/2e-12` 與 `2e-12/2e-14` 各算一次，兩解最大 density 差須不超過 `2e-6`。

真實模型的多點工作負載，例如 21 能階、1 µs 的輸入，改用
`tests/simulate/evolution/contract/interaction_reference.py` 的 `interaction_reference`。
Lab-frame 參考解在這類輸入上一點 600 秒算不完。
它對靜態對角 H0 做精確的旋轉座標變換，不做 RWA、不丟項，bath 與 lab-frame 參考解相同。
同浴 recycling 先按模型整理躍遷線。每次 RHS 為每條線加上相位，再用 Numba 累加同群組內的所有有序線對。
這等於逐群組計算 `J ρ J†`，不跨群組相乘，也不截去小係數。
兩級容差的 density 差不超過 `2e-6` 才有效。
它只接受整個 shot 單一 schedule level 的 timeline。
帶 continuous flux waveform 或一個 shot 多個 level 的輸入會 raise。
兩個參考解在 DC 固定的精度案例上由 pytest 互相比對，差值不超過 `2e-6`。
OpenCL 與 CPU DP5(4) 案例用這個參考解。裝置選路、CPU fallback 和 OpenCL
資源釋放見 [`test_opencl_routing_boundaries.py`](simulate/evolution/contract/test_opencl_routing_boundaries.py)。
`dephasing_pump`、`raman_decay`、`raman_weak_legs` 也使用它。
這三個零載波 constant drive 案例在 pinned
`slow_envelope` 與預設空／暖歷史下，都驗證完整 density ≤2e-3。
前兩例的 bath rate 為 0.1/ns 與 0.02/ns，超過約 0.01/ns 的物理使用範圍。
弱腿 Λ 的 decay rate 為 0.0002/ns，在範圍內。
這是測試支援，不 import production 的 kernel、dispatch 或 Engine，也不進 production。

建構函式在 `tests/simulate/evolution/contract/accuracy_cases.py`，
誤差表支援函式在同目錄的 `accuracy.py`，一般 Python consumer 可以直接 import。

已知的數值超標以 strict xfail 保留實測誤差，terminal summary 仍列 FAIL，不表示達標。路徑未執行或參考解未收斂必須直接失敗。新發現的超標回報使用者，不放寬 `2e-3` 門檻。
精度比較始終使用同一個獨立物理參考解，省時間只改變參考解何時計算，不改成與目前實作輸出比較。
參考計算變慢時先讓同一案例在每個 pytest worker 的 session 內共用一次結果。仍不足時才加本機快取，以案例輸入與參考解程式碼的 hash 為 key，內容不進 repo。
只有首次計算也慢到不能接受時，才提議將參考結果入庫，先取得使用者同意，並用 hash 核對輸入與參考程式版本。
三個耗散 DC 案例使用 `.pytest_cache` 內的 `interaction-reference` 本機快取。
`cheap_sampled_nearby` 與 `cheap_sampled_separated` 的 lab-frame 參考解首次求解約 30 s，
存入同一目錄下的 `sampled-reference` 快取。Key 包含完整物理輸入、兩級容差、
參考解原始碼與 Python／NumPy／SciPy／Numba 版本。沒有快取時用原 solver 求解，
只在兩級容差收斂後寫入。刪除 `.pytest_cache` 就會重算。其餘案例只在 session 內共用。

### 怎麼跑比較快

先用改動的 owning module 找既有測試檔，再依受影響的公開契約補上 caller 或整合選集。
單一案例用完整 nodeid，檔內一組情境可用路徑搭配 `-k`。不要為了快而省掉受影響的契約。
少數 targeted tests 用 `-n 0`，避免啟動多個 worker 的 collection 成本。
跨多檔先用 `-n 4 --dist=worksteal`，不要直接按核心數選 `-n auto`。

```bash
# 少量案例，沿用預設 marker。
uv run --directory <worktree> --no-sync -- pytest <test-file>::<test-name> -n 0
# 跨檔受影響選集，沿用預設 marker。
uv run --directory <worktree> --no-sync -- \
  pytest <affected-paths> -n 4 --dist=worksteal --durations=25
# 需要驗證 slow 案例時，明確取代預設 marker。
uv run --directory <worktree> --no-sync -- \
  pytest <affected-paths> -n 4 --dist=worksteal -m "not sim" --durations=25
```

| 用途 | Marker expression | 是否含 slow |
| --- | --- | --- |
| 日常預設 | 不另傳 `-m`，即 `not slow and not sim` | 否 |
| 受影響模擬案例，CPU lane | `-m "sim and not requires_opencl"` | 是 |
| 受影響模擬案例，CPU lane 排除 slow | `-m "sim and not slow and not requires_opencl"` | 否 |
| OpenCL 案例，GPU lane | `-m requires_opencl` | 是 |
| 完整非模擬選集 | `-m "not sim"` | 是 |
| 全部案例，包含模擬 | `-m ""` | 是 |

完整效能對照用 `not sim` 與 `sim` 兩個互斥選集，不能把 `not sim` 與空 marker 的時間相加。
完整選集與 full Pyright 經 `tools/run_heavy.py` 執行，runner 在同一 repo 的 worktrees 間共用 2-slot queue，等到有空 slot 且 MemAvailable 至少 8 GB 才啟動命令。
Runner 固定 headless 與單執行緒環境，結束後將 JSON 收據印到 stdout，參數與 full Pyright 用法見 [tools/README.md](../tools/README.md#重計算執行器)。
不要為了量測另開未授權的 full 暖機。

4 workers 的建議依據見 [worker 數比較](../docs/reference/test-speed-comparisons.md#worker-數比較)。
保留 `worksteal`，不改 pytest 的預設 marker。

全樹驗證的時點依 task 適用流程安排。下列選集都包含 slow：

- 未改 `lib/zcu_tools/simulate/`，用 `-m "not sim"`。
- 改到 `lib/zcu_tools/simulate/`，CPU lane 用 `-m "not requires_opencl"`。
- 改到 `lib/zcu_tools/simulate/`，GPU lane 用 `-m ""`，包含所有測試。

先切換到 `<worktree>`，建立下方使用的 per-task 目錄，再執行命令，將測試輸出寫入 log，將收據另存為 JSON：

```bash
uv run --directory <worktree> --no-sync -- \
  python tools/run_heavy.py --log <per-task 目錄>/pytest.log 1800 -- \
  pytest --rootdir <worktree> -c <worktree>/pyproject.toml \
  -n 4 --dist=worksteal -m "not sim" --durations=25 \
  --failure-log <per-task 目錄>/pytest-failures.jsonl \
  > <per-task 目錄>/pytest-receipt.json
# 若改到 lib/zcu_tools/simulate/，改用上述 CPU lane 或 GPU lane 的 -m 選項。
```

`--rootdir` 與 `-c` 把 rootdir 與設定檔固定在 worktree。pytest 也從既存的選項值路徑推算 rootdir；未固定時，worktree 外既存的 `--failure-log` 檔會讓它選到主 checkout 並收集主 checkout 的測試。
執行後從 `pytest.log` 核對輸出標頭的 `rootdir:` 為 `<worktree>`。

Watchdog／timeout 中止 pytest 時不會印失敗摘要，junitxml／lastfailed 也只在 session 結束時寫出；此 JSONL 檔是中止後唯一能定位失敗節點的來源。
先建立 `.agent_state/` 下的 per-task 目錄，再傳入檔案路徑，遵循 [CLAUDE.md 的暫存檔生命週期](../CLAUDE.md#暫存檔生命週期)；未給 `--failure-log` 時不寫檔。

`tests/simulate/conftest.py` 在 collection 時為該目錄全部案例加上 `sim`，
避免新測試檔漏標。其他目錄以 coverage per-test context 判定，只標記實際驅動
`lib/zcu_tools/simulate/evolution/`、`adc/` 或 `ftf/` 模擬引擎函式本體的測試。
只 import 型別或常數、呼叫 predictor 或其他物理模型 helper 不算。
module 內超過半數案例符合門檻時用 `pytestmark`，否則逐 test function 標記。

`-m slow` 只驗證 slow 選集，不是整套驗證。`requires_loopback` 等能力 marker 只宣告資源需求，
不用來跳過慢測試。slow 門檻依整套實測決定，數據與理由記在 task receipt。
fixture 過重、重複計算或不必要的 sleep／輪詢要直接修，不用 slow 隱藏成本。
只為需要保留的昂貴驗證加 slow，不做全域逐 node skip。

### 測試成本

每個測試函數的計算只用單核心。每個測試在 `-n 0` 下少於 30 s。
Evolution 精度矩陣的 reference 成本依〈Evolution 精度矩陣〉的處理順序；目前唯一具名的成本例外是 `single_tone_sideband`。
測試不跑慢的模擬或擬合。行為改用小型合成模型（少數能階、短 timeline）、解析解、不變性或最小 case 對照 reference 來確定。
完整精度與效能量測放在 task 的量測腳本，不放進測試套件。新增測試時以 `--durations=0` 確認耗時。

執行緒數量是建議，用來避免單一測試在內部做平行運算，在 `-n 4` 下和其他 worker 搶 CPU，拖慢整個選集。一個測試自己啟動的 CPU 密集 worker、thread 或 process 建議不超過兩個。以等待或 I/O 為主的執行緒不計入，例如 RPC server、client writer、等待中的 Run worker。確實需要更多 CPU 密集執行緒時，在測試旁寫一行理由；review 不把它當成違規。

Store 效率以工作量測試保護，不斷言實測秒數。使用 synthetic 規模，從公開讀寫接縫操作，透過 I/O 或驗證協作者觀察讀取次數、parse 範圍與驗證次數，不直接呼叫或替換被測私有函式。例如先讀取 1000 筆 ledger，再 append 一筆並查詢，只應 parse 新增尾段；文件內容不變時連續讀取應重用已驗證快照，外部改檔後必須重新驗證。實際延遲另以同一 harness 在相同資源配置下背靠背比較 old／new，工作量斷言不取代量測。

[BLAS 啟動設定](_blas_environment.py) 在 xdist worker 中將尚未設定的
`OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 和 `MKL_NUM_THREADS` 預設為 `"1"`，避免 worker 與 BLAS 執行緒搶用 CPU。
Matplotlib 測試 plugin 在載入 Matplotlib（會匯入 NumPy）前套用設定。
未載入該 plugin 時，`tests/conftest.py` 也會套用設定。
呼叫端提供的值優先，serial 跑法不設定這些變數。
Qt GUI 子套件可選 `tests/gui tests/gui/app/fluxdep tests/gui/app/dispersive`。

### 歷史速度比較

2026-10-22 的等待／fixture 調整數據、量測方法與限制見
[參考紀錄](../docs/reference/test-speed-comparisons.md)。不要用當日選集數量或單次 wall time 推算目前效能。

### Numba cache 重用與冷跑

Root `tests/conftest.py` 在子目錄 conftest 與測試載入 Numba 前，把 `NUMBA_CACHE_DIR` 設為
`<worktree>/.pytest-tmp-numba-cache`。同一 worktree 的 xdist workers 與後續 pytest
呼叫共用這個持久目錄，process 結束與 pytest basetemp 清理都不會刪它。
它在既有 `.pytest-tmp*` ignore 規則內，不 commit `.nbc`／`.nbi`。
Root conftest 會覆寫外部傳入的 `NUMBA_CACHE_DIR`，不要用環境變數把測試導向其他 lane 的 cache。

Simulator 在這個 parent 下加 `zcu-simulate-<digest>` namespace，digest 包含 simulator
來源與 runtime 版本。來源或版本變動會選新 namespace；Numba 仍檢查 ABI 與 CPU key。
細節見 [Numba machine-code cache](../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)。
不要跨 worktree 複製 machine code，也不要刪使用者或其他 lane 的 cache。

日常重跑保留目錄即可。需要刻意冷編譯時，先確認該 worktree 沒有 pytest 正在使用 cache，
再只刪該 worktree 的 parent：

```bash
rm -rf -- <worktree>/.pytest-tmp-numba-cache
```

這只清 Numba disk cache，不會重設 OS page cache 或 Python bytecode cache。
效能比較須記錄首次執行前的目錄狀態、選集、worker 數、執行順序與觀測成本。
後一次執行可能讀到前一次的 machine code，但不等於同 process 的暖 JIT，
也不保證所有 signature 都已命中。單次 cold／warm 數字不要外推成穩定收益。

### GUI cache 隔離

`tests/conftest.py` 在子目錄 conftest 與測試讀取 GUI cache 根目錄前設定
`ZCU_TOOLS_CACHE_DIR`，指向 worktree 內獨立的暫存目錄。
GUI persistence 與 session discovery 在 Linux、Windows 和 macOS 都使用這個根目錄。
每個 xdist worker 各自建立目錄，不使用會被 pytest 清掉的 basetemp。
`tests/_cache_environment.py` 建立這些目錄，並用 `atexit` 在 process 結束時清理。
巢狀 `pytest.main()` session 的 teardown 不還原 `ZCU_TOOLS_CACHE_DIR`，後續 cleanup 仍使用隔離目錄。

### Background work — 測試 teardown 必要模式

Fixture 必須在 `deleteLater()` 或放 GC 前等待背景工作與 queued delivery。
持有 measure Controller 時呼叫 `close()`。直接持有 `BackgroundRunner` 時呼叫
`quiesce()`。

原因：worker 的 `on_done` 是跨執行緒 queued signal；如果 runner 在 delivery 進到 main-thread queue
之後就被 GC，下一次 `processEvents()` 會把訊號分發到已釋放的 C++ 物件 → segfault。

持有 measure `Controller` 的 fixture 呼叫公開 `close()`，不讀取內部 runner。
它先永久停止 admission，再等待 worker 與 queued owner deliveries。逾時會 raise
`TimeoutError`，teardown 不應吞掉例外或當作已完成。成功後可重複呼叫。
下例以 pytest-qt 的 `qapp` 處理已交付的事件，只清理 fixture 自己的 Controller 與 view，不清理 app。

```python
@pytest.fixture
def controller_view(qapp):
    ctrl, view = make_controller_view()
    yield ctrl, view
    ctrl.close()
    view.deleteLater()
    qapp.processEvents()
```

直接持有其他 runner 的 fixture 繼續呼叫該 runner 的公開 lifecycle API，不套用
Controller 的 terminal close。見 `tests/gui/session/services/test_device_manager.py`
的 `_quiesce_services` fixture。

### GUI 可見視窗的 teardown guard

`tests/gui/conftest.py` 在每個測試的 teardown report 產生時檢查可見 top-level 視窗。
此時 pytest 已拆除該測試的 fixtures，不會把等待 fixture 清理的正常視窗誤判成殘留。
殘留視窗讓該 nodeid 的 teardown 失敗，訊息列出類別、objectName 與標題，並保留原有 teardown 錯誤。
可見視窗 guard 直接取樣，不另交付 `DeferredDelete`、觸發 GC 或清空事件佇列。它不自動 close 或 hide 視窗。
pytest-qt 會在測試各階段處理事件。測試若已安排對話框自行刪除，fixture teardown 不得假設它仍存在。
這項 guard 只查視窗殘留；app 生命週期與 wrapper 失效由[Qt 進程守衛](#測試進程的-qapplication-所有權)檢查。
建立視窗的測試或 fixture 負責在 `deleteLater()` 前明確 `close()`。
Fixture 只關閉並釋放自己建立或明確登記的視窗，不以「測試期間新增的 top-level」推定擁有權；不屬於 fixture 的視窗留給 guard 報出。
Measure `MainWindow.close()` 會進非同步互動 shutdown；fixture 在完成 owner shutdown、drain 與其擁有的 callback／hardware cleanup 後使用公開 `dispose()`，不另追加 `deleteLater()`。
Hidden 視窗不觸發這項檢查，但仍須由 owner 釋放；QObject event filter 或 scheduler 不套用 QWidget 的 close。

### GUI plotting 狀態的 module guard

`tests/gui/conftest.py` 的 module-scope guard 在每個測試模組前後比對 plotting 的 shutting-down 旗標與 live container attachments 快照，
不一致時 assert 並列出 figure id 與 container object name。
Setup 先取快照。只有旗標為 shutdown 或仍有 attachment 時，才交付 `DeferredDelete` 並 `gc.collect()`，再取一次快照。
Teardown 先與 setup 快照比對。只有不同時才交付 `DeferredDelete` 並 collect，再比一次。
GC 與 `DeferredDelete` 只會移除 attachment，所以快照相等時省略回收不改變 guard 的判定。
只剩弱引用、等待 GC 的 figure 不算污染；仍 attached 到 live container 的 figure 才算。
建立 `FigureContainer` 的 fixture 先呼叫 wrapper 的 `clear_dynamic_canvases()`，再對 fixture 持有的 Qt stack 呼叫 `close()`／`deleteLater()`。
建立 pyplot Qt manager window 的 fixture 對該 window 呼叫 `close()`／`deleteLater()`，不留給後面的模組。2026-10-28 全樹 15 個 teardown error 與一個退出時的 SIGSEGV 都來自這類未清理的測試資源。

### 等待、時間與完成條件

先指出需要建立的先後關係，再用協作者的抵達訊號、受控 owner queue、明確 release 與
join 建立因果。從公開接縫驗證結果，不以正向短時限抵達、sleep 後斷言或實測耗時上界
判對錯。拉長 timeout、skip 或 retry 不能取代同步。呼叫開始前 set 的 attempted Event
只表示準備呼叫，不證明已入列、取得 admission 或進入鎖競爭。

等待必須由已安排且設計上必達的事件結束，例如已提交 RPC 的 responder 抵達、release 後的
worker 完成或 owner 終局交付。先建立這項因果，再加數十秒級 watchdog 防卡死，通常設為 30 秒。
在旁邊一行說明必達原因。Watchdog 不是效能門檻，也不能把「收到 cancel 請求」當作
「工作已停止」。失敗路徑仍須 finally release 全部 blocker、join worker、傳回 worker 例外，
再關閉 session 或釋放 Qt 物件。Background teardown 繼續使用上節的公開 close／quiesce。

驗證 timeout、debounce 或時鐘契約時，控制外部 timer／虛擬時鐘並明確交付到期事件，
保留 timeout 的返回值、副作用與後續可完成行為，不等待指定的真實 duration。
只有公開契約保證可觀察同一分支時才用零時限 poll；timeout 不代表 cancel，也不證明 worker
已抵達。物理 duration、production 計時與離線 benchmark 不因名稱含時間就改寫。

替身只控制協作者的外部效果，不替換被測邏輯。對外 RPC／transport 的公開方法可以加前置
delegating wrapper，但必須同時符合下列條件：

- 以相同參數呼叫原方法，原樣 return 或 raise，不偽造回覆。
- 只在呼叫之前暫停、記錄或 set Event。
- 不讀寫私有 lock、state 或 owner 內部 helper。
- 不跳過或替換 admission、序列化、cancel 或 save 實作。

這是邊界觀察，不是任意 monkeypatch 的許可。Mathtext 鎖測試對第三方
`matplotlib._mathtext.Parser.parse` 的委派觀察只限該外部協作者邊界；它不允許讀寫其餘
私有屬性、cache 或 lock，也不適用其他第三方私有模組。該測試從公開 parse 入口走真鎖，
保留 install／prewarm、fresh expression、patch 還原與 release／join；Matplotlib 升級時須
重新核對內部路徑，屬性消失應明確失敗，不 skip 或 fallback。

### 負向敏感窗與事件終止取樣

「一段時間沒發生」只在找不到公開抵達觀察點、且只驗證某事未發生時，才可保留為短負向
敏感窗。逐處寫明公開排隊抵達點的缺口。時間只影響抓錯機率，正確實作不會因負載而失敗。
不得宣稱競爭者已排隊，也不得把正向抵達等待列入此例外。不能只改成沒有同步的 is_set。

互斥案例由 responder／recording transport 記錄進出，競爭者在 holder 持有期間進入就直接失敗。
Release 後 join，檢查完整順序與最終結果。Queued-intent admission 案例仍保留 attempted 與
短負向窗，另以確定性順序和真實終局補強；不 patch 私有 lock、lock factory 或 pre-lock helper。
Blocking waiter 案例保留公開 pending poll、timeout 不取消、release 後的 owner 終局與 join；
pending poll 不能證明下一次 blocking await 已抵達。

Finish-boundary hammer 等取樣型也只限沒有公開抵達點的負向檢查。迴圈由 leader 完成、release
等事件結束，之後 join。短窗或取樣次數只影響偵測力，不以「N 次短 wait 內必須看到 X」判成功。
外圍 30 秒只防卡死，旁註必達原因。仍驗 close-once、空 registry、before／after 等確定性終局，
不宣稱取樣能命中所有錯誤交錯。需要新的 production 同步接口時，先交由任務決策者裁定，
不以移入 backlog 代替修復。

### Qt owner-loop 等待

需要真實 Qt signal／owner delivery 的測試使用共用 `qapp`。等待完成仍統一使用
`tests/gui/_qt_waits.py::qt_until(completed, *, label="completion")`，不改用 pytest-qt 的等待 API，
也不新增本地 duration helper 或另一套等待 framework。它以 0ms QTimer probe 在 owner-loop turn 取樣受控 Event 或公開終局
條件，條件成立才成功。獨立 single-shot 30 秒 timer 只作 watchdog。Probe 次數或經過時間都不是
成功條件，probe 也不證明 queue arrival。Helper 會把 predicate 例外傳回 caller，並停掉兩個 timer。
不要在 predicate 重入阻塞 RPC。非 Qt 契約可使用既有 manual owner scheduler。

Debounce 測試控制外部 QTimer 排程或虛擬時鐘，不用 `QTest.qWait`、固定 duration 的
`QEventLoop + singleShot` 或 stub suppression 解決。單次 `processEvents()` 可以 flush 已交付工作
或 layout，不能當背景工作完成證據；背景完成仍需上述因果條件與公開 teardown。

---

## 現有 owner 導覽

`tests/program/v2/` 擁有 QICK compile、IR、macro、module 與 simulator 行為；
`tests/experiment/v2/` 擁有通用 runtime 與工具，`tests/experiment/workflows/` 擁有泛型 Engine、effects 與共用匯出機制。
`tests/gui/app/measure/services/`、`tests/gui/app/measure/remote/` 與 `tests/mcp/measure/` 使用合成註冊清單驗證 workflow headless owner、RPC 與 MCP；`tests/gui/app/measure/adapter/` 擁有 adapter、黑箱 Form 輸出與 Run 框架契約，`tests/gui/form_adapter/` 擁有 core cfg 生成 Form 的契約。`tests/gui/` 與各 app GUI 目錄擁有 UI、service、remote
接縫；`tests/mcp/` 擁有 MCP bridge 與操作契約。`tests/resources/`、`tests/analysis/`、
`tests/notebook/`、`tests/datafile/` 與 `tests/utils/` 分別擁有其路徑對應模組的測試。`tests/migrations/` 擁有 root `migrations/` 的離線轉換與 legacy reader 測試。
例如 `tests/program/v2/modules/test_registry.py` 測 `PulseRegistry` 的 pulse 定義 SHA256 去重，
與同名的其他 registry 測試無關。需要定位檔案時以目前目錄及程式 owner 為準。

---

## 兩層 Fixture 策略

測試的 mock 或抽象基底型別過寬時，用 runtime assertion 收窄，例如
`assert isinstance(item, RegWriteInst)`，不要用 `cast()` 隱藏不相容介面。
替身使用型別相容的 fake 或既有 typed seam，不新增 suppression。
故意回傳錯誤型別的負向案例，使用窄 helper／protocol 或在邊界做明確 runtime assertion，
不為消除診斷把簽名放寬為 `Any`。

### QICK 編譯 fixture

`tests/program/_profiles.py` 讀取 `tests/program/profiles/` 的獨立 YAML，交給
公開 `program.build_soccfg`。`load_soccfg` 和 `load_mux_soccfg` 複製第一個
generator／readout 項目，依 caller 指定的數量產生逐 channel 項目。
Helper 明寫連號 DAC／ADC 名稱、generator wave port、接在 generators 之後的
readout control port，以及連號 readback input 和 trigger bit。
`load_mux_soccfg` 另按 caller 的 `ro_chs` 將 PFB readout 設為
`tproc_ctrl: null`，以 list 順序填 trigger bit，並保留 fixture 的 PFB `b_phase`。
時脈、型別及 QICK metadata 留在 YAML。
`profile_soccfg` 讀取具名模型的測試板子，不從模型 wiring 推導 channel 數。
這些支援函式不建立硬體、IQ source 或隱式白噪音。

`tests/program/v2/conftest.py` 提供 compile-only 的 `mock_soccfg` fixture。
`TimelineBuilder.build()` 與手寫 `TimelineProgramV2` 都跑真實 QICK ASM。
板子的輸入欄位與時脈推導見 [program README](../lib/zcu_tools/program/README.md#yaml-compile-profiles)。

### Module declaration fixture

`tests/program/v2/modules/conftest.py` 提供 typed `ProgramTrace` recording adapter，供 module 的 cfg parsing、
constructor overrides、declaration calls 與 emission 意圖驗證，不觸發真實 QICK 編譯。
它記錄 readout 宣告、trigger、pulse、loop、delay、register write 與 jump，不實作第二套 compiler 或 IR parser。
驗證 program emission 時不用鬆散 `MagicMock` program。`MagicMock` 留給非 program 協作者、
child-module spy hook 或刻意注入錯誤的案例。
需要編譯行為的案例使用前一節的 QICK fixture；需要真實 acquire 行為時使用
[offline acquisition transport](#offline-acquisition-transports)，`ProgramTrace` 不取代這項覆蓋。

### IR 結構測試（`tests/program/v2/ir/`）

`BasicBlockNode` / `BlockNode` / `IRLoop` 可建立不依賴 MockSoc 的輸入。
經由負責該行為的 IR pipeline 接縫檢查輸出結構或編譯結果；不要以私有
`_optimize_tree()` 的回傳物件身分判斷是否發生變更，因為它可能原地修改 `BlockNode`。

### SNR scorer helpers

`tests/experiment/v2/utils/test_snr.py` 用解析的 g/e 三階 IQ 總和驗證 `snr_as_signal`，另用中央矩 fixture 驗證 `calc_snr` 的計分。
兩個接縫都不使用隨機 samples 或 Monte Carlo 閾值。

### Experiment v2 Schedule runtime tests

`tests/experiment/v2/runtime/test_run_acquire.py` 覆蓋 integrated／decimated／summed acquire、live update、raw conversion、retry、data stop、外部取消與 `ScheduleOutcome`。Program 建構與 sweep 的公開接縫由 `tests/program/v2/test_timeline_builder.py` 覆蓋。
`test_schedule.py` 覆蓋 typed env、host scan／repeat；`test_schedule_buffers.py` 覆蓋 root buffer 註冊、child buffer 同步與 shape validation。`test_schedule_lifecycle.py` 擁有 context 與 stop token 生命週期，`test_signal_buffer_flush.py` 擁有 SignalBuffer 寫入通知、manual update 與 flush。
`test_result_tree.py` 覆蓋 executor-owned ResultTree 的 node set、direct node env event / missing-env fast-fail、child buffer、per-measurement subscription、root broadcast、flush 與 ordinary SignalBuffer regression。個別 experiment module 更接近資料編排，不新增 migration-specific tests；若要測 QICK compile 行為，放到 `tests/program/v2/` 或既有 sim integration 測試。

### Experiment device contracts

`tests/device/` 在 driver 與 Info 的公開接縫驗證單位、模式、安全限制、取消與錯誤傳播。實驗角色 helpers 由 zcu_lab 擁有，不由框架測試匯入。Cfg assembly tests 驗證角色到名稱的 mapping，且不讀硬體。用到 device 的合成 cfg 在自身宣告該欄位，不依賴 framework base 的 default。

GUI Guard tests 驗證 cached settings 缺失或無效時仍可 admission；Guard 沒有可觀測的 driver 接縫，不在這些案例加入硬體讀取計數。Run 與 Notebook owner tests 驗證 acquisition 前讀全部 connected drivers 一次、讀取失敗拒 Run，以及固定 metadata 經 Save 後的讀回。手動設定與 manager 的測試分別由 `tests/device/` 與下方的 Device manager tests 擁有。

### Device manager tests

`tests/device/test_manager_lock.py` 覆蓋 instance `DeviceManager` registry lock 只保護
registry dict、`get_info` 不被其它 device 的 setup ramp 阻塞、整批 name validation
fast-fail、以及 `setup_devices(..., cancel_signal=...)` 的顯式協作取消語意。取消測試使用真 `FakeDevice`，不註冊 MagicMock driver。

`tests/device/test_manager_close.py` 覆蓋 registry-owned disconnect：關閉權的並發排他、
成功後的 registry 清理、失敗與重試，以及 close 期間的 registry 變更。
兩個 owner 共用 `tests/device/conftest.py` 的 function-scope `manager` fixture，每案建立新 manager，不自動 close。

### Offline acquisition transports

Compile-only cases use caller-owned YAML with `program.build_soccfg`. Simulation acquisition
cases explicitly build `white_noise(soccfg, std_adc=..., seed=..., routes=...)` or a numeric `SimulationBinding` and use
public program acquire/get_raw. Normal unbound pipeline tests use the deterministic
transport in `tests/program/_acquisition_soc.py`. No fixture silently installs noise.
Synthetic registered experiments exercise Window/RPC Run, Stop, failure and native Save
in `tests/gui/app/measure/test_simulation_run.py`. All offline caches remain isolated.

### FTF numeric and acquisition tests

`tests/simulators/ftf/config/test_ftf.py` verifies named YAML validation and dotted field
errors. `tests/simulators/ftf/physics/` owns fixed-coordinate circuits and model sources.
Generic LC/Boltzmann/Gibbs references, CP dephasing and causal source tails stay in
`tests/simulate/test_joint_baths.py` and `test_source_lines.py`. Independent evolution/ADC behavior stays in
`tests/simulate/evolution/` and `test_adc.py`; model-event and multi-window
sampling tests live in the corresponding numeric owner directories.
`tests/simulators/ftf/environment/test_ftf.py` covers explicit unit conversion, common carrier phase
and public acquire/decimated composition. `test_ftf_templates.py` covers DC readout
and the template engine contract. `test_dynamic_dimension.py` uses public FTF
acquires, injected densities at the Engine boundary, ADC state counts and the
acquire summary to check dimension selection, round DC and basis handoff.
`tests/simulators/ftf/environment/test_projective_readout.py` covers public frontend mux heralding,
compact event marginals, shot-aligned raw and trace, identity-floor routing, partial ADC
observations and terminal-only density, point order, and sampling identity at the ADC
handoff. It uses injected non-evolving Engine answers for projective transitions.
`tests/simulators/test_capture.py` owns the shared acquire capture lifecycle across
FTF, single and six, using non-evolving Engine collaborators. Writer/codec
publication behavior lives in `tests/simulate/evolution/test_capture_writer.py`.
The eight single/six/FTF acquire, projection and routing-control test files replace
numeric propagation with Engine answers. Six keeps six independent model sources.
Engine density accuracy stays in `tests/simulate/evolution/contract/`, rather than
in program-to-acquire parity or fixed-I/Q numerical baselines. Cavity field continuation
stays in the same directory's `test_cavity_continuation.py`; acquisition-frozen losses stay in
`test_drift.py`. Repeated frontend readouts use fixed `builder.repeat(...)`. The
timeline compiler supplies the per-shot count; the compiled frontend checks it
against the number of triggers each shot actually executes.
The former TLS engine/frontend and tests serving only that implementation are
retired. Framework Window/RPC tests continue to use synthetic registered
experiments, not lab definitions or model-truth calibration oracles.

### Form 與持久 Spec 的測試 owner

`tests/gui/form/` 驗證共用 input、單層 describe、expression、options、defaults、state 與 preview。
`tests/gui/form_adapter/` 驗證 core cfg 生成、持久 Spec 投影、child key 保留與屏蔽欄位政策。
`tests/gui/widgets/form/` 從 FormEditor 觀察提交、解析錯誤、唯讀、群組與選項，也涵蓋共用 value-widget helpers。

Library entry 與範本的公開行為由 `tests/gui/session/test_library_entry.py` 驗證，
Inspect 與 Aliases 由 `tests/gui/session/ui/` 驗證。Measure 的 tab Form resource、
固定 capture 與 Run 在 `tests/gui/app/measure/services/`；writeback draft、Apply 與 widget
在 `tests/gui/app/measure/writeback/`；
Library／writeback 的 wire 行為由 `tests/gui/app/measure/remote/` 驗證。
Writeback 案例區分 Form batch、draft-local edits 與 target 提交，不把 selected Apply 當成跨檔原子交易。

Import ownership、來源依賴、靜態宣告與文件內容直接審閱，不以 AST、
absence assertions 或獨立程序匯入結果作測試。框架案例使用 synthetic adapter／Spec，
不 import zcu_lab，也不固定個別實驗的預設值。

### Adapter 與共用工具 tests

`tests/gui/app/measure/adapter/test_form_run.py` 驗證 Form 輸出原樣交給 adapter；
`services/test_tab_form_resource.py`、`test_tab_form_notifications.py` 與
`test_tab_cfg_application.py` 擁有固定 capture、Reset、busy／lifetime 與通知。
`tests/gui/form_adapter/` 擁有推導與持久範本契約。舊 builder、Seed wrapper 與角色表的專用測試退休。
Singleshot Rabi 數值由 `tests/analysis/fitting/test_singleshot_rabi.py` 驗證。
畫圖工具歸 lab，直接審閱其格式；框架測試不 import lab。
`tests/plotting/test_live_update.py` 驗證 `@plots.on_plot_thread` 的資料隔離、owner callback、
已呈現根圖的 refresh 及 finish／release 拒絕。Frontend 與 workflow 測試使用合成繪圖 callback，不固定 lab 格式。Notebook flux picker 使用 caller 提供的
`FluxPickInputs`，由 `tests/notebook/test_flux_dep.py` 驗證。

`tests/gui/app/measure/adapter/` 驗證 Adapter／Analysis／Interactive／PostAnalysis 值、options 生成、
canonical load 與 writeback framework 契約。Form input 與實際 cfg 的轉接由 adapter.run 擁有；
`services/test_input_record.py` 驗證 host 保留 adapter 回傳的 RunRecord。
`services/test_adapter_load.py` 涵蓋共享 Load 成功、不支援失敗原因與舊成果保留。
`tests/notebook/test_adapter.py` 與 `test_plotting.py` 使用共用 recording core，驗證
source retention、nullable options、失敗隔離與 widget lifecycle，不使用具體實驗數值。

### GUI remote/control tests

`tests/gui/remote/test_lazy_broadcast.py`以barrier鎖定two-phase recipient
selection：零matching recipient不build、多client只build一次、unsubscribe/disconnect送前重驗、
late subscribe不補收舊event，以及slow-client drop budget不阻塞healthy client或改變per-client order。
remote EventBus focused tests另鎖serializer/current-path/encode lazy cost與failure logging；
diagnostic測試確認fault channel仍不受subscription gate影響。

`tests/gui/app/measure/ui/test_main_window_events.py`鎖定closed tab facts到Qt reaction的
完整call sequence、zero-reaction local edits與lazy單次snapshot；service與真實UI測試覆蓋
run去重、analysis start-rejected/failure/cancel retained-figure restore、load stale-canvas clear、
same-class form hydrate/cache，以及ModuleLibrary變更透過attached cfg draft更新run gate。

`tests/gui/test_expected_error.py`鎖定closed category、legacy RuntimeError/ValueError ancestry與
explicit concrete opt-in/exclusion；`tests/gui/app/measure/remote/test_expected_error_wire_compat.py`
以exact `(code, message, reason, data)` tuple鎖定既有handler projection，並證
`ResultScopeError`分類不依賴reason prefix。

`test_expected_error_dispatch.py`走實際shared dispatch reply path，鎖定main/off-main category
mapping、direct structured `RemoteError` passthrough、generic `data=None`與translator failure
containment。`test_unexpected_handler_errors.py`以既有handler樣本確認ordinary RuntimeError、ProviderError、I/O與
invariant failure不被降級；unexpected dispatch測試另確認controller error log保留traceback。
新增 request handler 或修改分類時，直接審閱 catch 範圍與 method entry 的靜態宣告，
再用公開 request／reply 測試確認對外錯誤碼。

`tests/tools/test_check_script_awaits.py` 在公開 check_sources／main(argv) 接縫驗證 await guardrail，以合成 source 與 tmp_path fixture 測允許、拒絕、helper 檢查及 receipt。不 import lab、不掃 repo 靜態定義，也不啟動 Python 子程序測自家入口。

`tests/mcp/measure/`擁有measure MCP tool assembly、guard、operation、timeout、bundle、
view product及lifecycle／stdio行為。每個fixture建立自己的session／bridge／tool table，
透過recording Transport觀察RPC，不patch server globals或私有helpers。
`tests/gui/app/measure/remote/test_remote_mcp_toolchain.py`保留GUI project/device/save／guide
handler契約；同目錄的事件整合測試保留真socket，驗證EventBus→bridge→session的origin。
`tests/gui/app/measure/_app_launch.py`啟動真實 `MeasureGuiBehavior`（window、remote adapter、MCP client），`tests/gui/app/measure/test_entry_launch_flow.py`與`ui/test_named_dialog_screenshot.py`用它驗證 Entry 從還原、`after_show`、MCP screenshot、工具列聚焦到關閉重開，以及 project tool 變更後的預填。
Shared exposure policy 的可觀察行為屬於 `tests/gui/remote/`。Schema 文字、tool inventory 與
script flags 用直接 review，不納入 pytest。

`tests/gui/_control_fakes.py` 提供 control facet tests 的 typed recording fakes。新增 `test_*_control.py` contract 時，偏好 recording fake + 表驅動 public forwarding contract；只在需要 Qt signal / event bus behavior 時測 event disposer、signal rebind 或 state transition，不把 `MagicMock.assert_called_once_with` 當成主要測試內容。

GUI widget tests use `tests/gui/_dialog_fakes.py::RecordingDialogPresenter` for
information messages, warnings, critical errors, confirmations, and destructive
confirmations exposed through the shared `DialogPresenter` port. Prefer
injecting this adapter into the widget under test over monkeypatching
`QMessageBox`; keep QFileDialog, QInputDialog, QMenu, or method monkeypatches
only when the tested object has no dialog-presenter boundary for that
interaction.

### GUI device service tests

`DeviceManager` 是 instance registry，入口只接受 `BaseDevice` instance。GUI service unit tests 若用
`MagicMock` driver 驗證 call interaction，注入 `tests/gui/session/services/_device_fakes.py::FakeDeviceRegistry`。
Registry CRUD 使用真 `FakeDevice`。`services/test_device_registration.py` 經真 manager 與 session owner 驗證 runtime 註冊、失敗保留與逐台 close；`app/measure/test_device_lifecycle.py` 驗證 drain 保留資源，以及 app 關閉隔離 driver 錯誤並卸載 SoC。不靠 SoC change 通知補建資源。

`DeviceService.poll_device_info(name)` 測試應視為 best-effort off-main live-read contract：memory-only、
connect/disconnect 等非 setup mutation 會 skip；`SETTING_UP` 的 selected device 可 poll current driver
info 來刷新 cache/UI。`tests/gui/session/services/test_device_polling.py` 驗證交付時若已進入
非 setup mutation，或同名已換成另一個 driver，舊讀值不改 cache、版本或事件。

等待 async device connect 時同時觀察 success 與 `operation_failed`，以共用 `qt_until` 等到其中
一項已交付，再斷言結果。不要用只聽 success 的裸 `QEventLoop.exec()` 或 elapsed deadline 的
`processEvents()` loop；失敗必須回到 caller，不讓 pytest 掛住。

### Golden / characterization tests

大型 golden/snapshot equality 可以保留作 characterization，但旁邊應有 focused semantic invariant 說明 load-bearing contract，例如 role set ownership、live `EvalValue` link、或 schema 宣告的是 user knobs 而非 derived cfg fields。變更 golden payload 時，先用 invariant 說明語意，再更新 payload。

測試不重寫 production default/value table。若 characterization 必須比對 default 或派生值，expected 從 production schema、constant 或 helper 取得；測試本身只寫語意 invariant 或明確測試輸入。

---

## 整合測試注意事項

### 頻率值

測試檔案 `test_modules_integration.py` 使用：

```python
GEN_FREQ = 1000.0   # MHz，nqz=1，axis_signal_gen_v6 有效
RO_FREQ  = 100.0    # MHz，axis_readout_v2 有效
```

### PulseReadout / gen_ch

`PulseReadoutCfg` 使用平鋪的 `gen_ch`、`ro_ch` 與單一 `freq`。Runtime 先宣告 generator 與 ADC，再建立 readout configuration；caller 不另建 Pulse 或 DirectReadout 配置。

### Register-driven repeat 與 branch

以 `TimelineBuilder` 或 `TimelineProgramV2` 直接寫控制流程。
Count register 必須有合法 producer，例如以 `LoadValue` 從既有 sweep index 載入：

```python
builder.add_loop("scan", 3)
builder.emit(LoadValue("count", [0, 2, 1], idx_reg="scan", val_reg="n_count"))
with builder.repeat("r_cnt", "n_count", range_hint=(0, 2)):
    builder.emit(drive)
```

Branch 使用既有 sweep loop 的 zero-based index，case 內只累加局部 timeline：

```python
builder.add_loop("sel", 2)
with builder.branch(by="sel", align_timeline=True) as cases:
    with cases.case(1):
        builder.emit(drive)
```

Parallel body 用 fork／emit／join，經公開 compiled timing 檢查共同 origin 與逐點最大結尾。

### LoadValue 壓縮閾值

`auto_compress` 只在 `len(values) >= 30` 時啟動。  
測試中用 64 個元素驗證壓縮路徑，3 個元素驗證非壓縮路徑。
Lookup 回歸須涵蓋 [tProc shift-count 限制](../lib/zcu_tools/program/v2/README.md#打包的-data-memory-lookup)
下的 register／data-memory 指令效果，僅看物理模擬事件不足以驗證擷取。

### IR pass 測試

- `tests/program/v2/ir/test_ir_builder.py` 覆蓋 `__META__` parsing、branch case identity、loop section parsing，以及 jump label reference 不被誤判成 label definition。
- `tests/program/v2/ir/test_ir_passes_optimization.py` 擁有 pipeline 協作與預設 pipeline 整合；dataflow、loop 與 control-flow pass 契約各歸同目錄具名 pass 測試，`clone_renamed` 歸 node 測試。新增案例從公開 pass 或 pipeline 結果驗證 IR 行為。
- `PeepholePass` 應保留 `NOP`；驗證輸出時分辨 `NOP` 與可清除的 `IR_` internal annotations。
- `ConstantLoopUnrollPass` 測試使用顯式 `IRLoop.trip_count`，不要用 QICK 實際 loop asm shape 當作 unroll 偵測依據。

### estimate_* 函式測試注意事項

`estimate_body_scheduled_ticks` / `estimate_flat_size` / `estimate_body_cost` 的簽名接受 `list[IRNode]`，但 Python list 是 invariant：不能把 `list[BasicBlockNode]` 直接傳入，需要明確宣告型別 `nodes: list[IRNode] = [bb1, bb2]`。

### IR block 不變量

`BasicBlockNode.__post_init__` 拒絕在 `.insts` 中放 `JumpInst`。新增 pass 測試用有效的 block
經 pipeline 檢查可觀察結果；不為 unreachable 的非法 block 繞過建構器測私有方法。

### Dispatch 與最佳化 guard 驗收

Pass 行為由 [IR pass reference](../docs/reference/ir-pass-behavior.md) 擁有。
Register-driven unroll 案例要提供非空 body、可用 register 與足夠的時間／PMEM 預算。
例如 `NopInst` body、`pmem_budget=1024`、`cost_default=1`、`cost_jump_flush=40`、
`max_unroll_factor=32` 可覆蓋 jump-table 路徑。
經 pipeline 驗證 dispatch 時檢查 branch 目標，不依賴舊的 `BasicBlockNode` 回傳型別。
小 PMEM 案例明確傳 `PipeLineContext(config=PipeLineConfig(pmem_capacity=512))`。
`disable_opt` 案例以有效 `BasicBlockNode(..., disable_opt=True)` 作 pipeline 輸入，
比較產生的 IR，不直接斷言 `_process_block` 的呼叫或回傳。

---

## 新增測試的快速指南

### GUI analyze params 測試

`tests/gui/app/measure/adapter/test_analyze_params.py` 覆蓋 dataclass-based analyze params helper；`tests/gui/app/measure/ui/test_analyze_form.py` 覆蓋 `AnalyzeFormWidget` 的 dataclass round-trip、hydrate 不 emit、使用者編輯 emit instance。新增 GUI adapter 測試時，analysis 參數應直接使用 adapter 回傳的 params dataclass instance，不要組 raw dict 或假設 `get_analyze_params()` 可迭代。

### measure-gui canonical result load 測試

load-result feature 的 targeted tests 分散在對應 ownership：
`tests/gui/app/measure/adapter/test_base_load.py` 鎖 adapter default load contract；
`tests/gui/app/measure/services/test_load.py` 鎖 state invalidation / version bump；
`tests/gui/app/measure/ui/test_main_window_ui.py` 鎖 `Load Data...` button gate 與 file dialog；
`tests/gui/app/measure/remote/` 鎖 `tab.load_data` dispatch、tool generation 與 MCP guard deps。
`tests/mcp/measure/`覆蓋operation handle與RPC timeout policy：bounded
GUI handler timeout應回傳狀態，transport timeout應被視為連線異常。

Program v2 的 compile regression 先找 `test_modules_integration.py` 中同一契約，
以 `_make_prog(modules=[...])` 建構程式，檢查編譯結果及該情境需區分的語意。
`tests/program/v2/modules/` 的 cfg parsing 或 set_param 案例可用 `mock_prog` 隔離硬體；
從 module 接縫驗證結果，只有呼叫順序本身屬於契約時才斷言順序。

**新增 soccfg 欄位**：若 QICK 版本升級導致新的 `KeyError`，在  
`lib/zcu_tools/program/v2/mocksoc.py` 的 `_build_mock_cfg()`（內含 `_gen()` / `_readout()`）補入對應欄位即可。

---

## Cfg 解析測試的 import 注意事項

驗證持久 Spec 的解析與引用展開時，從 `zcu_tools.cfg_model` 匯入 `ModuleCfgFactory` 或 `WaveformCfgFactory`。
呼叫 `ModuleCfgFactory.from_raw(raw, context=...)` 將 Spec 解析為共用 cfg。`CfgValidationContext` 明示固定的 module resolver 與 asset capability；不需要這些依賴的 inline cfg 可省略 context。

驗證 native program cfg 與共用 cfg／Spec 的轉換時，從 `zcu_tools.program.v2.modules` 匯入 `ModuleCfgFactory`。

**測試一個非 `Literal` 的 cfg（負面測試）**：若要在測試裡定義 `class UnknownCfg(AbsReadoutCfg): type: str = "unknown"` 來驗證 factory 錯誤路徑，重點是它不在 `ModuleCfg` Union 裡，因此 `ModuleCfgFactory.from_raw()` 不會 dispatch 到它。
