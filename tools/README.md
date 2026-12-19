**讀者：** framework-dev、agent。選擇開發檢查、離線比較或模擬量測工具，並判讀輸出。

# 開發工具

在目標 worktree 根目錄執行。下表省略 `uv run --directory . --no-sync -- python`。用 `--help` 查命令選項；未顯示的預設值查工具入口。板端、GUI 啟動與資料工具另見 [Scripts](../scripts/README.md)。離線轉換先從[遷移索引](../migrations/README.md)選工具；要匯入舊 `result`／`Database` 或處理 pending、續跑與 component kind，先讀 [Storage migration 指南](../docs/storage-migration.md)。

| 要回答的問題 | 命令 | 判讀 |
| --- | --- | --- |
| 改動是否通過交付檢查？ | `tools/gate.py --base "$base"` | [Gate 怎麼跑](#怎麼跑) |
| 哪些品質計數上升？ | `tools/check_ratchet.py --base "$base"` | [Ratchet 比較與 exit code](#ratchet-比較與-exit-code) |
| 哪條匯入跨了 package 或實驗邊界？ | `uv run --directory . --no-sync -- lint-imports`（不加 Python 前綴） | [.importlinter 的契約](../.importlinter) |
| 目前的大小、測試結構、能力與抑制診斷是什麼？ | `tools/check_quality.py all` | [品質檢查](#品質檢查) |
| 品質債在哪裡？兩份快照可比嗎？ | `tools/quality_report.py snapshot` | [品質快照與熱點報表](#品質快照與熱點報表) |
| Pytest 換入口或改用多 worker 會少收哪些測試？ | `tools/check_pytest_collection.py` | [收集一致性](#收集一致性) |
| Lab async 程式有未允許的 await 嗎？ | `tools/check_script_awaits.py` | [Lab script await guardrail](#lab-script-await-guardrail) |
| Measure MCP 的 wire 說明有超額嗎？ | `tools/check_mcp_text_budget.py` | [Measure MCP text budget](#measure-mcp-text-budget) |
| Adapter key 與宣告目錄不一致嗎？ | `tools/check_registry_key_paths.py` | [Registry key paths](#registry-key-paths) |
| 改動影響哪些文件？連結有效嗎？ | `tools/doc_relations.py "$base"` 或 `tools/doc_relations.py --check` | [Document relations](#document-relations) |
| Markdown 的讀者宣告與 Python 範例有效嗎？ | `tools/check_doc_readers.py`、`tools/check_doc_examples.py` | [讀者宣告](#markdown-reader-declarations)、[Python 範例](#markdown-python-examples) |
| 如何排隊執行重計算、保留收據？ | `tools/run_heavy.py --log "$log" "$budget_s" -- python -V` | [重計算執行器](#重計算執行器) |
| 實驗表單或離線 probe 的輸出變了嗎？ | `tools/entry_snapshot.py compare "$before" "$after"`、`tools/probe_snapshot.py compare "$before" "$after"` | [Entry 快照](#entry-快照)、[Probe snapshots](#probe-snapshots) |
| 完整 Run 花多久？有多少時間是模擬核心？ | `-m tools.experiment_wall_time --output "$out"` | [實驗 Run 牆鐘](#實驗-run-牆鐘) |
| 記錄裡哪些 family 被用到？某次 evolve 怎麼選路？ | `tools/analyze_routing_telemetry.py "$telemetry"`、`tools/inspect_simulator_capture.py "$capture"` | [Routing telemetry analysis](#routing-telemetry-analysis)、[Simulator capture inspection](#simulator-capture-inspection) |
| 固定場景下，哪些 family 準確且快？ | `-m tools.family_pareto --scenario idle_coherence` | [Engine family Pareto table](#engine-family-pareto-table) |
| 同一場景，兩版本或 backend 的時間差多大？ | `-m tools.paired_benchmark run` | [Paired Engine benchmark](#paired-engine-benchmark) 的完整命令 |
| 如何重建或發布場景、補獨立解？ | `-m tools.family_pareto_scenarios --scenario idle_coherence` | [Freeze numeric scenes](#freeze-numeric-scenes) |
| Dispersive 讀出從哪個光子數開始失準？ | `-m tools.readout_fock_limits "$envs" "$env" "$cavity" --cutoff "$cutoff"` | [Fock 讀出校準](#fock-讀出校準) |

## 怎麼跑

將 `base` 設為交付的比較 ref，例如本次審查的目標分支。工具取它和 `HEAD` 的 merge-base，而不是把目標分支分岔後的改動算給候選。工作分支若已合入較新的目標分支，不沿用分岔時的舊 SHA。

```bash
uv run --directory . --no-sync -- python tools/gate.py --base "$base"
```

比較模式先在受影響的 Python 檔做 Ruff import 排序與格式化，再查 import contracts、lab await、MCP 預算、registry 路徑、文件與 ratchet。只想檢查不改檔時，加 `--no-fix`，仍檢查 import 排序及格式。省略 `--base` 只報現況，exit 0 不是交付驗收；`--with-pyright` 可在現況表加上 Pyright。

`WARN registry key paths` 不擋交付。`REVIEW` 列的是品質設定的前後差異，不能靠違規數沒增加就略過。`FAIL` 要看失敗步驟的診斷；ratchet 一行會列 detector、路徑、規則和前後計數。比較模式以 0 表示沒有失敗，1 表示有失敗，2 表示 base 無效。審查判準在[程式碼品質](../docs/code-quality.md#審查裁決)。Gate 不替代 [pytest 行為測試](../tests/README.md#執行測試套件)或[收集一致性檢查](#收集一致性)。

### 收集一致性

[`check_pytest_collection.py`](check_pytest_collection.py) 比對 `python -m pytest` 和 `pytest` 在單程序及 xdist 收集時的四組 node ID。它不執行案例。JSON 記選集；收集失敗或不一致時在 stderr 報問題並回傳 1。不要把收集相同當成測試通過。測試不穩定時，以相同選集調查；一次重跑成功不能解除前次失敗。

## Ratchet 比較與 exit code

用 `--detector` 縮小到要調查的一項。單獨呼叫 ratchet 省略 `--base` 時會對 `main` 比較，不是 gate 的現況模式。工具納入未提交及未追蹤的候選檔，用候選的規則量兩邊。一般診斷逐路徑與規則計數；Git 辨認為 rename 時沿用原檔，其餘新路徑從零算。拆檔仍要人工看診斷是否真是新增。

`PASS`／0 表示沒有計數上升，`FAIL`／1 表示有上升；工具不能比較時回傳 2。收據的 `configuration_changes` 須另外審閱。`file-size` 只計是否超限，Radon 只計超限的函式數。兩者都不把仍超限的一次增減當成跨門檻。`type-ignore` 和 `pyright-ignore` 另經 [`compare_ignores`](suppression_comparison.py) 配對位置與診斷範圍；增加位置或擴大豁免不能用別處刪除抵銷。這類 0 → 1 是 escape-site 變化，不是整個檔案的抑制總數。

預設 Pyright 只查受影響的檔案。要看未改 caller 的診斷，以[重計算執行器](#重計算執行器)執行 full 比較。`--full-pyright` 用同一候選設定與 runtime 量兩棵樹。`pyright_base` 表示 base 數字是 `cache` 或 `computed`；候選每次重算。Base 快取在 Git common dir 所在 checkout 的 `.agent_state/ratchet/cache/`，以 commit、候選設定、lockfile、Pyright 與 Python 版本識別。它不辨認同一 lock 下原地改過的依賴；這種情形清快取再量。

## 品質檢查

[`check_quality.py`](check_quality.py) 的單項是現況計數，不判定 regression。`all` 合併各子命令的 JSON，回傳其中最高的 exit code。測試目錄、命名及 fixture 的規則見 [Tests](../tests/README.md)。`test-structure` 的 blocking 和 advisory 分列；ratchet 只比 blocking，命名提醒交人工判讀。靜態 import 解析不追動態載入、re-export 或 `sys.path`，未報違規不是豁免。

`suppressions` 列出可辨識的註解、`cast` 和設定豁免，固定回傳 0；[現行保留條件](../docs/code-quality.md#既有容忍項先嘗試修除理由留在原地)與相對回歸要另查。`test-capabilities` 依 [`CAPABILITIES` 的靜態呼叫清單](check_quality.py)查 `uses_wall_clock`、`requires_loopback` 或 `requires_subprocess` 是否宣告；能力 marker 不用來分慢測，見[測試選集](../tests/README.md#執行測試套件)。

## 品質快照與熱點報表

在兩個要觀察的 worktree 各跑一次 `snapshot`，將 stdout 存到 scratch 的不同 JSON，再用 `tools/quality_report.py compare "$before" "$after"`。只想看複雜度分布時用 `snapshot --with-radon`；它列函式、方法與 closure 的 CC 計量，不是 Ruff C901，也不是 ratchet 超限數。`--with-pyright` 是選用項，全樹量測須走 runner。

[`quality_report.py`](quality_report.py) 保留掃描來源與方法的指紋。設定、工具、環境或 detector 選集不同，或 detector 自身失敗時，不比較，應以同一方法重跑兩側。報表按 detector、檔案與規則列前後數量；不配對搬檔，不比較函式的 CC 漲跌。Exit 0 表示產出成功，不是品質通過；不可比或工具錯誤回傳 2。

## Lab script await guardrail

[`check_script_awaits.py`](check_script_awaits.py) 靜態掃 `zcu_lab/` 的每個 `async def`，不執行 lab。它允許明列的 framework receiver 或解析到 lab 定義的呼叫。唯一允許直接 await 的 lib helper 是 `zcu_tools.experiment.run_core.run_core`。它也擋直接呼叫 asyncio 排程工具，即使沒有 await。判準是 AST 名稱與 import，不驗 runtime 型別，也不追 assignment alias 或動態分派。[ADR-0095 的腳本執行邊界](../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)說明框架怎樣交付工作與取消；此工具只檢查寫法，不是 sandbox。Gate 以絕對違規判定；stderr 列路徑、行與目標，stdout 列 JSON 收據。

## Measure MCP text budget

[`check_mcp_text_budget.py`](check_mcp_text_budget.py) 以 stdio 讀真實 server 的 instructions 與 `tools/list`，不連 GUI、不呼叫量測。計解碼後的字元，不計 UTF-8 bytes 或 JSON escape。Recipe 身分使用 lab assembly 的宣告名稱。

| Wire 文字 | 含等號的上限 |
| --- | ---: |
| Server instructions | 2,000 |
| Recipe tool description | 200 |
| 其他 tool description | 400 |
| Schema property description | 100 |

走訪巢狀 property 與 `$defs`，不重複展開 `$ref`，不計 schema 的 `default` 或 `examples` 資料。`overage_count` 與各項長度、路徑和上限在 JSON 收據。Gate 比較模式下，超額或收集失敗都擋交付。框架如何分配說明文字見 [Measure MCP](../lib/zcu_tools/mcp/measure/README.md)。

## Registry key paths

[`check_registry_key_paths.py`](check_registry_key_paths.py) 依 [ADR-0072 的來源交接](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)，以同次成功登錄的宣告模組比[作者命名慣例](../zcu_lab/v2/measure-authoring.md#目錄佈局)。它不靠 Run、guide 或 Native tag 猜來源。來源有缺漏、重複、多出或無效時，工具警告並略過整表。收據的 `checked_count` 是登錄數，不保證已逐筆比對；`violations` 列診斷。登錄成功時，即使有路徑警告仍回傳 0。

## Document relations

比較模式取 `$base` 和 `HEAD` 的 merge-base，包含候選尚未提交的改動。`related:` 來自 README chain 和 ADR 關係，`hit:` 來自 Python 名稱、路徑或補給的 `--term`。遇到 `too many:` 就換精確的詞。舊討論與退役 ADR 不進這份影響報表；討論索引仍列。每筆怎麼處置見[文件之間的關聯](../docs/documentation.md#文件之間的關聯)。

`--check` 是全樹連結檢查，不比 base。它也檢查舊討論與退役 ADR 的連結，但不查這兩類文件內的 `ADR-NNNN` 引用。其他文件的 `ADR-NNNN` 在程式碼圍欄內也照查；圍欄內的示例連結不查。相對連結要指向已追蹤的檔案或含已追蹤檔案的目錄，Markdown fragment 要有對應標題或顯式錨點，不釘 Python 行號。出錯列 `path:line: reason`。語法與掃描範圍見 [`doc_relations.py`](doc_relations.py)。

## Markdown reader declarations

[`check_doc_readers.py`](check_doc_readers.py) 對已追蹤的 Markdown 驗[讀者宣告](../docs/documentation.md#讀者宣告)，在 YAML frontmatter 之後的固定行數窗口查找。討論正文與 ADR 正文豁免，各自的索引仍檢查。

## Markdown Python examples

[`check_doc_examples.py`](check_doc_examples.py) 解析 `python` 圍欄，檢查 repo 內的絕對 import，不執行範例本身。被載入的模組不得操作硬體或啟動背景工作。不能獨立解析、假設有自備模組或只是偽碼的節錄，標 `python fragment`；非 Python 用實際語言。ADR、討論、模擬歷史嘗試與 `notebook_md/` 的 notebook 來源不在這項檢查內。兩支 Markdown checker 都以 JSON 收據列違規，並在 stderr 指出位置或原因。

## 重計算執行器

全樹 pytest、full Pyright 與效能量測走 Linux [`run_heavy.py`](run_heavy.py)，同 repo 的 worktree 共用 slot。先請指派工作的人核准本次命令與所需排他時間。範例的秒數和 `--exclusive` 不代表核准。若要用 Colab 或求獨立解，另外確認在哪裡跑、可用多久。全樹 pytest 的 payload 見[測試套件命令](../tests/README.md#執行測試套件)。Full Pyright 例如：

```bash
uv run --directory . --no-sync -- python tools/run_heavy.py --log "$log" "$budget_s" -- \
  python tools/check_ratchet.py --base "$base" --detector pyright --full-pyright > "$receipt"
```

在目標 worktree 執行，先建 log、收據的父目錄。Runner 把子程序 stdout 和 stderr 合寫到 `--log` 並覆寫舊檔；自己的 stdout 是一行 JSON 收據。排隊與執行期限分開。Runner 依空 slot 與可用記憶體准入，排他命令取全部 slot，不保證先到先執行。子程序使用分到的 CPU、offscreen Qt／Agg 與單原生執行緒。逾時或有殘留時清理 process group；仍持鎖的後代未結束就不釋出 slot。

只在命令已啟動後出收據。核對其中的 argv、cwd、HEAD／tree／dirty、CPU、環境、排他旗標、等待與實際期間。等不到 slot 或啟動前失敗，runner 回傳 75 或 2，不出收據。啟動後逾時或 runner 自身失敗時，回傳 124 或 70；命令自行結束時轉交其狀態。先看收據與 stderr，不能只靠數字區分 payload 和 runner 的錯誤。收據不證明輸入相同，資料輸入要另比指紋。

## Entry 快照

當 base 和 candidate 都支援同格式，在兩側各自的根目錄和 interpreter 擷取。舊工具不存在或格式不相容時，這對快照不能直接比較，不以工具讀取錯誤當差異。依[測試規則](../tests/README.md#實驗定義的快照比較)決定何時比較，不把快照當預期結果入庫。

```bash
QT_QPA_PLATFORM=offscreen uv run --directory . --no-sync -- \
  python tools/entry_snapshot.py capture --output "$out"
```

兩側各用不同且尚未存在的 scratch 路徑，再跑表中的 `compare`。可用 `--select` 縮到單一入口。工具透過 [Lab 組裝與註冊](../zcu_lab/README.md#lab-組裝與註冊)開表，共用[牆鐘 fixture](#實驗-run-牆鐘)，不套用計時覆寫、不編譯或 Run。JPA 的合成 `J1` 與 `$jpa` 只供開表，並不表示 FTF 支援 JPA；[當時驗收](../docs/discussions/2026-12-05-entry-snapshot.md)記有補 fixture 的理由及收據範圍。

有 `summary.json` 才是完整擷取。各入口 JSON 記欄位樹、preview、cfg 或錯誤。`[inline]` 指 Convert to inline 後才可見的引用子欄位。Compare 不比 commit／dirty；回傳 0 沒有表單差異，1 有差異，2 讀取、格式或用法錯誤。差異由實作者判明是否預期。

## Probe snapshots

在 base 與 candidate 分別用同一 probe 和各自的 interpreter，呼叫 [`probe_snapshot.write_snapshot`](probe_snapshot.py)。每個 label 寫新目錄，caller 提供陣列、PNG 及 cfg、seed 等 `inputs`。指紋只涵蓋 caller 交給 writer 的輸入，不含工作樹身分。工具不選實驗，也不跑 probe。

`compare` 逐 case 比陣列的 shape、dtype、值與圖的 RGBA 像素。`--rtol`／`--atol` 只放寬浮點／複數比較；`WITHIN TOL` 表示不完全相同。Exit 0 是輸出相同或在容差內且輸入相同，1 是輸出差異或缺漏，2 是用法、讀寫或格式錯誤，3 是輸出符合但輸入不同；若兩者都不同，1 優先。仍要按[離線 probe 接縫](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)判讀差異。

## 實驗 Run 牆鐘

用已安裝 Qt 與 QICK 的環境量維護者指定的完整 Run。[場景清單](data/experiment_wall_time/case-inputs.json)用唯一 `scene_id` 指定 adapter、工作量 `metric`、Form 覆寫和理由。`--select` 接精確 ID 或 adapter 家族，不掃 registry 補場景。新增場景時審閱 `basis` 與 `unpinned` 的輸入來源；CLI 不驗註記。`ftf_exclusion` 明列不派送的理由。要追首批派送驗收的十個 ID 與 `RunStarted`／admission token 條件，見[當時的場景驗收](../docs/discussions/2026-11-23-curated-wall-time-scenes.md#首批場景與派送驗收)，不要拿現行 manifest 當驗收收據。

工具自持 [FTF 設定](data/experiment_wall_time/ftf-settings.yaml)、[板型](data/experiment_wall_time/board-profile.yaml)與 [fixture](data/experiment_wall_time/fixture/)，無視窗、無遠端服務或實機。[Fixture 的環境組裝](_entry_fixture.py)停用模擬等待，不把 pacing 算成 Run 成本。每列複製工作點 `ftf-demo/initial`，先用現行 adapter 開表，再套用該列宣告的不重疊欄位路徑。覆寫不補 Open 缺少的來源；表單 Ready 才派送。合成 classifier、gate correction 和限定的掃描窗只供路徑計時，不用作校準。Lab 依賴界線見 [ADR-0072](../docs/adr/0072-module-boundaries.md#使用者空間的依賴原則)。

正式比較在乾淨且不再更動輸入的 checkout，用同一 manifest、環境與 worker 數。全表或排他比較用 runner 的 `--exclusive`；非排他子集可診斷，但秒數不代替排他比較。若要仿 GUI 的 worker 配置，按 runner 分到的 `cpus` 明填 `--workers`，策略見[當次比較的 worker 說明](../docs/discussions/2026-11-22-wall-time-worker-policy.md)。先指定不存在的 `$out` 與本次核准的 `$budget_s`。

```bash
uv run --directory . --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out.log" "$budget_s" -- \
  python -m tools.experiment_wall_time --select twotone/freq --output "$out" > "$out.receipt.json"
```

`wall_s` 從 Run dispatch 到 Controller 終態。`core_s` 是 `compile_s + evolve_s + readout_s + materialize_s`，含用 `acquire_id` 接回的延後 materialize，不含 `ShotReducer` 等 host 工作。此報表的 `remainder_s` 只扣 acquire 牆鐘**內**的核心分項，不扣延後 materialize。不要拿 Run 牆鐘當 [ADR-0096 的核心速度判定](../docs/adr/0096-simulation-validation.md#模擬器速度目標)。欄位來源見 [acquire telemetry](../lib/zcu_tools/simulators/README.md#acquire-telemetry)與 [Program 的 raw 計時](../lib/zcu_tools/program/v2/simulation/README.md#raw-materialization-timing)。若有 telemetry 寫入或保留上限警告，即使現有分項齊全也不能斷言達標。

- `scan` 從 Result 指定陣列的軸長取乘積。`shots` 不算每點。`evaluation` 以候選的 counts 或主 acquire 列計；同候選的多 seed 不重計，拒絕及未走到的分列。單 acquire 模式若 Result 的候選數對不上主紀錄，列 `workload_issue`，不猜分母。
- `report.json` 的 `core_judgement` 依未四捨五入數字判定。`core_s` 不完整時，只在有足夠下限及分母時證明超標，不判達標。`extrapolated_*` 與實測欄分開。例如外層 11 點、2 rounds 的完整實測換算成 31 點、8 rounds，總核心時間乘 `(31/11) × (8/2)`，每點只乘 `8/2`。覆寫與完整工作量要在同一場景記清，不從未跑完的前綴外推。
- `timeout` 先存 `timeout-stack.txt` 再取消，Run 精確秒數為 null，期限是 Run 下限。若在取消寬限內未同時觀察到終態及 idle，停止派送。取消寬限是 30 秒，不是 GUI Stop 的延遲上限。`run_failed` 在 `run-failure.json` 保留 Controller 診斷，摘要按相同診斷分組，不填 Run 或核心秒數。`missing_defaults`、`not_runnable` 不派送；`missing_adapter` 是註冊缺失，不是 selector 無效。
- `incomplete` 表示有 `start.json` 沒有結果；`not_run` 連 `start.json` 都沒有。兩者不填 Run 秒數或下限，不以 journal 起迄推算核心。工具錯誤不轉成場景結果。

`summary.md`／`report.json` 從 journal 產生。Exit 0 表示所選列均有結果，可以含 `timeout` 或 `run_failed`；3 表示有未判定列；1 是工具或環境錯誤，2 是用法或輸入不符。若程序被強制停止，可用原 commit 重建報表，不派送 Run：

```bash
uv run --directory . --no-sync -- python -m tools.experiment_wall_time --report-only --output "$out"
```

讀取或續跑時，舊 adapter-key 或 v2 journal 不相容，使用原 commit 的工具讀它。要補量，用 `--resume-from "$out"` 搭配新 `--output`。工具比對 commit、manifest 原始 bytes 與 fixture 等輸入，不比對 worker 數；按來源收據沿用 worker 和執行設定。只留用同 scene ID、同已註冊 adapter 的已判定列，標 `reused`。`missing_adapter` 會再查登錄，新程序首個 Run 仍是 `cold start`。要重跑已判定的 `timeout` 或 `run_failed`，選精確 ID 開新批次，不帶入包含該列的舊 journal。

## Routing telemetry analysis

給 [`analyze_routing_telemetry.py`](analyze_routing_telemetry.py) 一個或多個 JSONL 檔案或目錄。工具合併所有輸入，不按 commit、dirty、或路徑推定的 simulator 篩選。要分環境統計，從錄製時就用不同 `numerics.telemetry.directory`，再逐目錄執行。

報表列 family、邏輯 rows、cache hits、prepare/apply thread CPU 與估計偏差。`guard_failed_by_family` 與 `guard_unchecked_by_family` 分開彙整；null 不算已檢查，沒有任何可用列時總數也是 null。`wall_by_complete` 分正常返回、拋錯與未知。正常返回可含 Stop 的部分結果。只有總牆鐘、compile、evolve、readout 四欄都存在且為數字，才計入該組牆鐘。`remainder_s` 是總牆鐘扣這三段，不使用 materialize；附加的 materialize 列不算 acquire。壞列印檔名與行號後略過。

## Simulator capture inspection

給 [`inspect_simulator_capture.py`](inspect_simulator_capture.py) 一份 capture 或目錄，搭配 `--telemetry-directory "$telemetry"` 指出對應的紀錄目錄。省略 capture 時用 [Evolution 的 capture 目錄](../lib/zcu_tools/simulate/evolution/README.md#capture-persistence)；若是舊容器，看[格式相容範圍](../docs/storage-format-history/2026-12-19-simulator-physical-v4.md)。

JSON 分列 caller 和 worker 選路。`unchecked` 是略過檢查，不是通過；`停在deferred` 是已延後但沒有 worker 結果；prefix adopter 顯示沿用的 representative，不算另一次演化。Guard 計數是整次 evolve 的，會在該次各 batch 重複，不能加總 batch。以 `capture_file` basename 配對唯一 telemetry 列；沒有才報未配對，多列或配到缺少三段數值的 partial 列會失敗。這裡的 `remainder_s` 與 routing analyzer 一樣只扣三段。

下例只比指定條件和錄製條件。`condition_differences` 列出差異，`新條件下重新評估` 不是重跑。顯示的 guard 與實際路徑仍來自錄製；沒有獨立參考解，不提供精度誤差。

```bash
uv run --directory . --no-sync -- python tools/inspect_simulator_capture.py \
  "$capture" --telemetry-directory "$telemetry" --budget 1e-7 --families '["direct"]'
```

## Simulator benchmark

先決定要量單段、完整演化序列，還是[手選實驗的完整 Run](#實驗-run-牆鐘)。[ADR-0096 的量測層](../docs/adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)分開三類證據；[ADR-0086 的准入](../docs/adr/0086-simulator-charter.md#變更流程與先例)決定何時可改機制或支援格。維護時從[模擬維護流程](../lib/zcu_tools/simulate/maintenance.md)選驗收層，不把下面的 family 表當完整 Run 或機制准入證明。

### Shared simulator measurement

[共用計時介面](simulator_measurement.py)的 `SampleRunner` 接 caller 提供的 `Session` context。它量 prepared `invoke` 的 wall／process CPU；context 建立與釋放、暖機、history 清除、`inspect` 和 observer 不算。`Sample` 照錄零，不修補或丟樣本；零可能是時鐘沒跳。不能拿單筆樣本的值域判定 [ABBA 區塊比值](#paired-engine-benchmark)的有效性。三種 session 用法及呼叫者的釋放責任見 `Session`、`SampleRunner`、`measure_sample` 的 docstrings。

### Paired Engine benchmark

用相同場景、模式、worker 數及預算比較兩個已提交的 worktree，或同 worktree 的兩個 backend。手握兩側各自的環境與共用參考快取。Handshake 比協定、容器版本和有順序的場景身分；Git 與數值實作版本只是 provenance。缺場景或獨立解、握手不符、child 失敗都停止，不補算、不發布新報表。

```bash
uv run --directory "$a" --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out/controller.log" "$budget_s" -- \
  uv run --directory "$a" --no-sync -- python -m tools.paired_benchmark run \
    --baseline "$a" --candidate "$b" --scenario idle_coherence \
    --reference-cache "$ref" --mode warm_clear_history --workers 1 \
    --blocks 3 --exclusive --output "$out/report.json"
```

先建 `$out`。外層 runner 持鎖；內層 `--exclusive` 只記申報。比較 CPU 與自動 backend 時兩側都給同一路徑，指定 `--baseline-backend cpu --candidate-backend auto`。`warm_clear_history`、`warm_retain_history` 分清空與保留 history。`first` 先暖 Numba 磁碟快取，再量新 child 的首次 evolve；`cold` 才用空的 Numba cache。兩者不計 import，`cold` 不清 OpenCL driver cache。若要比較穩態 GPU，選 warm；冷建置另控 OpenCL 快取。

每個 ABBA 區塊分 wall 和 CPU 算 `(B1+B2)/(A1+A2)`，小於 1 表示候選較快。任一側總和不正就拒絕，不補 epsilon。校準每側自身 off/off 波動與 off/on 開銷；兩側的兩種時計都落在各自 IQR 才在正式配對開 telemetry，否則另做不入比值的診斷。公式、邊界與樣本見 [`summarize_blocks`、`choose_telemetry` 和 `BenchmarkReport`](paired_benchmark.py)。時間包括 Engine 排程，不是裸 kernel；完整 density 對參考解的誤差也不是 retained-level 收斂證明。額外診斷的 thread CPU／rows 不可當成無 telemetry 樣本的逐段拆解。

### Engine family Pareto table

從[資料 README 的選集](data/family_pareto/README.md#owner-與用途)挑一列，再做[參考預查](#整批參考解預查)。預設庫每格只固定一個 family；歷史場景有的帶 companion。讀 [`FamilyResult.status`](family_pareto_results.py) 時，先分下列狀態再看時間：

| 狀態 | 怎麼讀 |
| --- | --- |
| `qualified`、`over_limit` | 有完整序列末態及計時，以對獨立參考解的最大 density 差判定。`over_limit` 仍有數值和時間，不算合格。 |
| `guard_or_precondition`、`not_candidate` | `NoValidKernel` 時只保留首個失敗群的事實，以是否出現在 `attempted` 分類。首次 evolve 已返回但有 guard failed 時則記各 family 失敗列數，不推定首個群。兩種拒絕都不拿來計時。 |
| `companion_blocked` | 失敗指向 companion 而不是 target；不是 target 拒絕的證據。一類 target 同被 companion 卡住時，先決定新宣告，不在量測中換 fallback。 |
| `timeout` | 子程序超出單次 evolve 預算，父程序停掉該 policy 再量下一個。先前 journal 可診斷，不算這格的樣本或精度。 |

**規則。** 已放行且正常完成的結果若超限，照錄 `over_limit`。不為了跑表補 guard 而掩蓋失準；只有算出無效結果並報錯時才補檢查條件。兩種情況都不為了跑表調高預算。

**依據。** 使用者 2026-12-12 裁定此為 Pareto 量表的記錄與補檢查規則，不是其他 runtime guard 的變更規則。[B2c 的原誤差與遷移後核對](data/family_pareto/README.md#單音-b2c-的機制診斷)是保留超限數值供後續定位的例子。

表分開 `first_evolve`、`warm_clear_history`、`warm_retain_history`，各有 wall／process CPU、樣本數與中位數。`first_evolve` 換 source／Engine，不為每筆換 process 或清磁碟快取。一般各五筆、warm 有兩次暖機。首筆超過 60 秒時，只留首筆，在同 session 再量一筆 retain，clear 標為未量。Pareto 用 telemetry；policy callback 回讀 guard 計數的工夫也算入時間，density 比對在停鐘後。`prepare_cpu_s`／`apply_cpu_s` 是各 family 的 calling-thread CPU，包含 guard 準備，不是 process CPU 或 wall。帶 companion 的整段時間是 group 時間；不同 companion 的格不能直接比較單一 target。

逐 clock、逐模式的[支配比較](family_pareto_results.py)只用合格且有量的格，跳過直接保留的族。恰好快 10% 仍屬等效，不把 clocks 混成總分。不把單格、部分量測、跨次摘要差值或 profile 當成去留證據。Family 去留另按 [ADR-0096 的雙時計、同 VM A/A、長序列與使用者審核](../docs/adr/0096-simulation-validation.md#family-去留合格只比耗時)。

#### Recorded scenario summaries

##### Library baseline

[共用庫基線](data/family_pareto/summaries/library-baseline.md)附逐場景 JSON 和 Markdown 及量測身分。[優勢場景](data/family_pareto/README.md#family-優勢場景)還有另行補量的證據。JSON 是數字來源，Markdown 是閱讀版。不要跨場景或分次量測直接比較時間。

##### Historical tables

[歷史表入口](data/family_pareto/README.md#歷史場景)可找原十三張表、兩個隨機相位報表與另次重測的 A 列。它們不屬於現行預設場景集合，也不靠現行 CLI 重算歷史支配。

#### Single-scenario remeasurement

`--scenario NAME` 只選一個同名 index 列，包括非預設列；`--index` 可限制只找該檔。未知名列合法名，重名列來源；先檢查名稱，才載入 payload，不建模型補缺件。自備同版本 payload 若不在 Git，請指定它的 [scene cache](#freeze-numeric-scenes)。舊格式請依[資料 README 的索引與讀取規則](data/family_pareto/README.md#數值與容器契約)選 checkout。整批或單列都先走下節的相同預查。

```bash
uv run --directory . --no-sync -- python -m tools.family_pareto \
  --scenario idle_coherence --check-references --output "$out/reference-check.json"
uv run --directory . --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out/timing.log" "$budget_s" -- python -m tools.family_pareto \
  --scenario idle_coherence --exclusive --partial-output "$out/attempt.jsonl" \
  --output "$out/matrix.json" --summary "$out/summary.md" > "$out/receipt.json"
```

先建 `$out`，取得量測授權再跑第二條。用 `--families` 會留下部分 family 記錄，不改物理或 reference key。`--summary-output` 寫 JSON 和相鄰 Markdown；發布入庫摘要時審閱整次替換，不把不同次的 family 拼在一起。預設和入庫的同名 JSON 比指紋；指紋不同不可比，部分量測只報交集與缺少的 family。Baseline 缺失或無效不擋本次報表；工具不據時間差裁定跨次快慢。已有矩陣可用 [`render_saved_summary`](family_pareto_report.py) 另存閱讀版，區分 renderer 版本與原量測版本。

#### 整批參考解預查

`--check-references` 使用量測的同一個 cache-only loader；去掉 `--scenario` 就查[預設集合](data/family_pareto/README.md#owner-與用途)。也能給 `--index` 與 `--scene-cache` 查自備整份 index，須明填 `--output`，量測另給 `--summary`。預查 JSON 記場景身分、reference key、收斂誤差與讀取快取的耗時。缺解列全批缺少的名稱、key 與 producer 命令，缺場景則指向場景 producer。兩種缺件都不開始 policy 或 Engine。正式量測會再查一次，前一次預查成功不能跳過。Python 接縫見 [`prepare_pareto` 和 `run_pareto`](family_pareto.py)。

#### Partial attempts and failure handling

每次用新的 `--partial-output` 路徑，不與完整輸出共用。JSONL 的 run ID 對應該次輸入與 Git 身分，逐筆保留已完成樣本、略過模式與 policy。失敗或逾時看收據和最後一行完整 JSON；沒有 `run_complete` 就不是完整量表，不能用舊矩陣遮蓋本次未完成。不要未經授權自動重跑。

### Dedicated DOP853 segments

[`dop853_segment_input(Dop853Coordinates(...))`](dop853_segment.py) 建同 support 的兩 tone，無 readout、無 companion。用同一座標比較，一次只改 duration、levels、knots、repeats 或 points。Repetition 接續播放，重新起 pulse-local phase；不把 points 乘上 repeats。`profile_inputs(scenario=NAME)` 接完整座標名，如 `dop853_segment-gaussian-d20-l8-k9-r1-p64`，可查[曾量的 worker profile 及限制](../docs/discussions/2026-11-17-dop853-speed-route-summary.md#多-worker-的配對結果)。宣告本身不填 index 或 cache，也不改 Pareto 預設。先依下節凍結單列和準備同座標參考，再用 `routing.evolve` 固定 `dop853` 量整個 Engine。`apply_cpu_s / rows` 是每個邏輯 row 的攤提，不是一次 apply 或冷建置成本。

### Fixed scenarios, companions and reference cache

[`family_pareto_features.py`](family_pareto_features.py) 的 pulse 直接寫 port、能態對、單位 envelope 的共旋耦合（GHz）、失諧、shot 起點相位、ns support 和 pulse-local 包絡。從實驗取代表量時，用 gain 乘該 flux 的矩陣元求耦合，失諧取 tone 頻率與最近相關躍遷的差。固定場景的物理藉[場景範圍](data/family_pareto/README.md#場景範圍)選取；凍結 producer 的固定模型值在 [`family_pareto_settings.py`](family_pareto_settings.py)，不是 lab 校準值。

有多種 support 的歷史列可用 `Input.companions_by_target` 取代指定 target 的共同 companions；空 tuple 表示只准 target。宣告完整 policy 的每個 family 預期 rows 與累計 ns，量測檢查兩者。相同累計 ns 不能證明逐段歸屬。歷史 O1／O2 的編譯、phase 與 target 分工請查 [`overlapping_constant_tones_input`、`overlapping_shaped_tones_input`](family_pareto_scenarios.py)，不要從歷史 companion 推定現行選路。

### Freeze numeric scenes

先按 [ADR-0096 的 codec／producer 分工](../docs/adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)選工作。場景有入庫的 builder 才能進 index。要 cold-check 已釘單列，指定空的絕對目錄，不加 `--update-index`；pin 不符就停：

```bash
uv run --directory . --no-sync -- python -m tools.family_pareto_scenarios \
  --scenario idle_coherence --scene-cache "$scenes"
```

新列先宣告 builder，再用 `--update-index --scenario NAME` 發布該列；更新未選列不在這個命令的範圍。不指定 `--scenario` 時，只建兩份 index 列出的場景。完整重建在 snapshot 前核對每類的 exact name set，不從缺列推導刪除或搬類。指定 `--scene-cache` 為核准的輸出目錄，若是要入庫的共用庫列，指向[資料 README 所列目錄](data/family_pareto/README.md#數值與容器契約)，一起審查 gzip 與 index。預設 producer 的共用 cache 不在 tracked library，也不是 task scratch，不隨任務清除。以同樣 native-thread 和 `OPENBLAS_CORETYPE` 重建；覆核[保留舊 pin 的列](data/family_pareto/README.md#數值與容器契約)，勿以不同物理重寫舊證據。

補 reference 是另一次成本授權。下例用顯式 index 選獨立 solver，`$scenes` 指選中列的數值檔目錄，`$ref` 是 Git 外的 reference cache：

```bash
uv run --directory . --no-sync -- python -m tests.simulate.evolution.contract.family_pareto_reference_producer \
  --converged tools/data/family_pareto/frozen-synthetic.index.json \
  --interaction tools/data/family_pareto/frozen-real.index.json \
  --scene-cache "$scenes" --cache "$ref" --scenario idle_coherence
```

命名操作要求跨所給 index 恰有一列才讀 payload；省略場景則先讀齊整批。已存在的 key 不重求。從[獨立 solver 的支援範圍](../lib/zcu_tools/simulate/evolution/README.md#reference-solver-limits)確認 bath，不自動改 solver。若拆 interaction timeline 續算，粗細兩級各保存完整 DC-basis density 和絕對終點；以所保存狀態與 `start_ns` 繼續，不重置 carrier phase。只有在原 timeline 完成並通過收斂才可發布參考解，中途 checkpoint 不是 cache entry。

## Fock 讀出校準

[`readout_fock_limits.py`](readout_fock_limits.py) 比每個能態的 Poisson 加權 Fock 拉移和 dispersive 拉移。這是設計環境時用的工具，應該只收參數：設計者解析環境設定，再把參數交給它分析。使用者 2026-12-15 裁定工具本身不讀 `simulation_envs`，[ADR-0072 的依賴規則](../docs/adr/0072-module-boundaries.md#使用者空間的依賴原則)也不為它開例外。程式還沒照這個裁定改，現在仍從 caller 指名的 `$envs` 目錄讀該環境的 `default.yaml`；新工具不要仿照。需核准後在 Colab 跑校準。使用 [機制目錄的 `n_crit,k` 與 `c_k`](../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit) 判讀各能態，避免用其他能態的光子數替代。

自身拉移誤差超過腔 linewidth 的 5% 即失準。JSON 的 crossing 若沒有 `bracket_low_photons`，表示第一點已失準，只得到上限。掃到上限仍沒有 crossing 則檢查 `lower_bound` 與收斂；下界不是 crossing。兩個配置須各自夾住 crossing，或同達上限且峰值和兩配置差仍有裕度。看 N／2N 或 W／2W 證據；exit 0 不表示收斂。分段光子窗只驗該段，前段要另有證據；[掃描收據](_readout_fock_sweep.py)的 `window_cutoff_check` 和 `window_sampling` 可查 halo 與寬窗抽樣覆蓋。
