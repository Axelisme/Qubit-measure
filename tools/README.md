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
| 還沒動手，要搬的模組牽涉哪些文件？ | `tools/doc_relations.py --plan <路徑>...` | [Document relations](#document-relations) |
| Markdown 的讀者宣告與 Python 範例有效嗎？ | `tools/check_doc_readers.py`、`tools/check_doc_examples.py` | [讀者宣告](#markdown-reader-declarations)、[Python 範例](#markdown-python-examples) |
| 如何排隊執行重計算、保留收據？ | `tools/run_heavy.py --log "$log" "$budget_s" -- python -V` | [重計算執行器](#重計算執行器) |

## 專項工具

改表單或 probe 時，先依 [UI 驗證](../tests/gui-validation.md#ui-驗證)確認驗收範圍。模擬精度與取數看[模擬測試](../tests/simulation.md)，計時與補參考解先查[重計算授權](#重計算執行器)。下表沿用頁首的命令前綴。

| 要回答的問題 | 命令 | 判讀 |
| --- | --- | --- |
| 實驗表單或離線 probe 的輸出變了嗎？ | `tools/entry_snapshot.py compare "$before" "$after"`、`tools/probe_snapshot.py compare "$before" "$after"` | [Entry 快照](snapshots.md#entry-快照)、[Probe snapshots](snapshots.md#probe-snapshots) |
| 完整 Run 花多久？有多少時間是模擬核心？ | [完整 Run 的排他計時範例](simulation-run.md#實驗-run-牆鐘) | 區分牆鐘與模擬核心耗時 |
| 記錄裡哪些 family 被用到？某次 evolve 怎麼選路？ | `tools/analyze_routing_telemetry.py "$telemetry"`、`tools/inspect_simulator_capture.py "$capture"` | [Routing telemetry analysis](simulation-run.md#routing-telemetry-analysis)、[Simulator capture inspection](simulation-run.md#simulator-capture-inspection) |
| 固定場景下，哪些 family 準確且快？ | [先預查，再用 runner 計時](simulation-benchmark.md#single-scenario-remeasurement) | [Engine family Pareto table](simulation-benchmark.md#engine-family-pareto-table) |
| 同一場景，兩版本或 backend 的時間差多大？ | [用 runner 比較兩版本](simulation-benchmark.md#paired-engine-benchmark) | 成對區塊的時間比值 |
| 如何重建或發布場景、補獨立解？ | `-m tools.family_pareto_scenarios --scenario idle_coherence` | [Freeze numeric scenes](simulation-benchmark.md#freeze-numeric-scenes) |
| Dispersive 讀出從哪個光子數開始失準？ | `-m tools.readout_fock_limits "$envs" "$env" "$cavity" --cutoff "$cutoff"` | [Fock 讀出校準](readout-fock.md#fock-讀出校準) |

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

[`check_mcp_text_budget.py`](check_mcp_text_budget.py) 以 stdio 讀真實 server 的 instructions 與 `tools/list`，不連 GUI、不呼叫量測。計解碼後的字元，不計 UTF-8 bytes 或 JSON escape。

| Wire 文字 | 含等號的上限 |
| --- | ---: |
| Server instructions | 2,000 |
| Tool description | 400 |
| Schema property description | 100 |

走訪巢狀 property 與 `$defs`，不重複展開 `$ref`，不計 schema 的 `default` 或 `examples` 資料。`overage_count` 與各項長度、路徑和上限在 JSON 收據。Gate 比較模式下，超額或收集失敗都擋交付。框架如何分配說明文字見 [Measure MCP](../lib/zcu_tools/mcp/measure/README.md)。

## Registry key paths

[`check_registry_key_paths.py`](check_registry_key_paths.py) 依 [ADR-0072 的來源交接](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)，以同次成功登錄的宣告模組比[作者命名慣例](../zcu_lab/v2/measure-authoring.md#目錄佈局)。它不靠 Run、guide 或 Native tag 猜來源。來源有缺漏、重複、多出或無效時，工具警告並略過整表。收據的 `checked_count` 是登錄數，不保證已逐筆比對；`violations` 列診斷。登錄成功時，即使有路徑警告仍回傳 0。

## Document relations

比較模式取 `$base` 和 `HEAD` 的 merge-base，包含候選尚未提交的改動。`related:` 來自 README chain 和 ADR 關係，`hit:` 來自 Python 名稱、路徑或補給的 `--term`。遇到 `too many:` 就換精確的詞。舊討論與退役 ADR 不進這份影響報表；討論索引仍列。每筆怎麼處置見[文件之間的關聯](../docs/documentation.md#文件之間的關聯)。

`--plan <路徑>...` 不需要 diff，供規劃時使用。它把指定的檔案，或目錄下所有已追蹤的檔案，當成即將搬走，用同一格式列出 README chain、引用的 ADR，以及提到這些路徑和公開名稱的文件。常被連結的 README 容易變成一行 `too many:`，要看是哪些文件就調高 `--max-hits`。路徑相對於 repo root；底下沒有已追蹤檔案時回傳 2。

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
