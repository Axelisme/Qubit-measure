**讀者：** framework-dev、agent。選擇成對計時或固定場景比較，核對輸入和參考解。

# 模擬器效能比較

計時或補參考解前，先按[重計算執行器](README.md#重計算執行器)確認執行環境、時間與授權。

## Simulator benchmark

先決定要量單段、完整演化序列，還是[手選實驗的完整 Run](simulation-run.md#實驗-run-牆鐘)。[ADR-0096 的量測層](../docs/adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)分開三類證據；[ADR-0086 的准入](../docs/adr/0086-simulator-charter.md#變更流程與先例)決定何時可改機制或支援格。維護時從[模擬維護流程](../lib/zcu_tools/simulate/maintenance.md)選驗收層，不把下面的 family 表當完整 Run 或機制准入證明。

### Shared simulator measurement

[共用計時介面](simulator_measurement.py)的 `SampleRunner` 接 caller 提供的 `Session` context。它量 prepared `invoke` 的 wall／process CPU；context 建立與釋放、暖機、`inspect` 和 observer 不算。`Sample` 照錄零，不修補或丟樣本；零可能是時鐘沒跳。不能拿單筆樣本的值域判定 [ABBA 區塊比值](#paired-engine-benchmark)的有效性。首次、暖跑的 session 用法及呼叫者的釋放責任見 `Session`、`SampleRunner`、`measure_sample` 的 docstrings。

### Paired Engine benchmark

用相同場景、模式、worker 數及預算比較兩個已提交的 worktree，或同 worktree 的兩個 backend。手握兩側各自的環境與共用參考快取。Handshake 比協定、容器版本和有順序的場景身分；Git 與數值實作版本只是 provenance。缺場景或獨立解、握手不符、child 失敗都停止，不補算、不發布新報表。

Controller 和兩側 child 都要用協定 3。協定 2 的 child 不接受 `warm`，可能在握手前就拒絕啟動。比較跨越改名的版本時，先將兩側的量測工具對齊到相同協定。

```bash
uv run --directory "$a" --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out/controller.log" "$budget_s" -- \
  uv run --directory "$a" --no-sync -- python -m tools.paired_benchmark run \
    --baseline "$a" --candidate "$b" --scenario idle_coherence \
    --reference-cache "$ref" --mode warm --workers 1 \
    --blocks 3 --exclusive --output "$out/report.json"
```

先建 `$out`。外層 runner 持鎖；內層 `--exclusive` 只記申報。比較 CPU 與自動 backend 時兩側都給同一路徑，指定 `--baseline-backend cpu --candidate-backend auto`。預設的 `warm` 在同一個 session 暖機兩次，再連續取樣。每側保留一個 child，校準及正式計時群組分開建立 session。`first` 先暖 Numba 磁碟快取，再量新 child 的首次 evolve；`cold` 才用空的 Numba cache。兩者不計 import，`cold` 不清 OpenCL driver cache。若要比較穩態 GPU，選 warm；冷建置另控 OpenCL 快取。

每個 ABBA 區塊分 wall 和 CPU 算 `(B1+B2)/(A1+A2)`，小於 1 表示候選較快。任一側總和不正就拒絕，不補 epsilon。校準每側自身 off/off 波動與 off/on 開銷；兩側的兩種時計都落在各自 IQR 才在正式配對開 telemetry，否則在正式樣本之後，各側以同一模式另取一筆開 telemetry 的診斷，不納入比值。公式、邊界與樣本見 [`summarize_blocks`、`choose_telemetry` 和 `BenchmarkReport`](paired_benchmark.py)。時間包括 Engine 排程，不是裸 kernel；完整 density 對參考解的誤差也不是 retained-level 收斂證明。額外診斷的 thread CPU／rows 不可當成無 telemetry 樣本的逐段拆解。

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

表只列 `first_evolve` 和 `warm`。各模式分開報 wall、process CPU 的中位數及樣本數。一般各量五筆。`first_evolve` 每筆換 source 和 Engine，不換 process 或清磁碟快取。`warm` 另開一個 session，暖機兩次後在同一 session 取樣。首筆 wall 超過 60 秒時，保留首筆，直接在原 session 量一筆 `warm`，不另暖機。拒收或逾時的 policy 沒有有效樣本，摘要對兩種模式都記零筆和原因。Pareto 用 telemetry；policy callback 回讀 guard 計數的工夫也算入時間，density 比對在停鐘後。`prepare_cpu_s`／`apply_cpu_s` 是各 family 的 calling-thread CPU，包含 guard 準備，不是 process CPU 或 wall。帶 companion 的整段時間是 group 時間；不同 companion 的格不能直接比較單一 target。

完整矩陣用 `schema_version: 2`。舊矩陣須用原版工具重建報表，單場景摘要仍用版本 1，見[暖跑模式變更](../docs/storage-format-history/2026-12-24-benchmark-warm.md)。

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

先建 `$out`，取得量測授權再跑第二條。用 `--families` 會留下部分 family 記錄，不改物理或 reference key。`--summary-output` 寫 JSON 和相鄰 Markdown；發布入庫摘要時審閱整次替換，不把不同次的 family 拼在一起。預設和入庫的同名 JSON 比指紋；指紋不同不可比，部分量測只報交集與缺少的 family。Baseline 缺失或無效不擋本次報表；工具不據時間差裁定跨次快慢。保留舊摘要的模式名稱，只在名稱相同時比較時間欄。已有矩陣可用 [`render_saved_summary`](family_pareto_report.py) 另存閱讀版。三模式的舊矩陣用原版 renderer。

#### 整批參考解預查

`--check-references` 使用量測的同一個 cache-only loader；去掉 `--scenario` 就查[預設集合](data/family_pareto/README.md#owner-與用途)。也能給 `--index` 與 `--scene-cache` 查自備整份 index，須明填 `--output`，量測另給 `--summary`。預查 JSON 記場景身分、reference key、收斂誤差與讀取快取的耗時。缺解列全批缺少的名稱、key 與 producer 命令，缺場景則指向場景 producer。兩種缺件都不開始 policy 或 Engine。正式量測會再查一次，前一次預查成功不能跳過。Python 接縫見 [`prepare_pareto` 和 `run_pareto`](family_pareto.py)。

#### Partial attempts and failure handling

每次用新的 `--partial-output` 路徑，不與完整輸出共用。JSONL 的 run ID 對應該次輸入與 Git 身分，逐筆保留已完成樣本和 policy 進度。失敗或逾時看收據和最後一行完整 JSON；沒有 `run_complete` 就不是完整量表，不能用舊矩陣遮蓋本次未完成。不要未經授權自動重跑。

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

#### 補算參考解

執行 [Reference producer](../tests/simulate/evolution/contract/family_pareto_reference_producer.py) 前須另取成本授權，遵守[重計算執行器](README.md#重計算執行器)與當次鎖規則。參考容器與交接責任見 [ADR-0096](../docs/adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

`--converged` 與 `--interaction` 指定各 index 的獨立 solver，兩個選項都能重複指定。缺 payload 時先停下，不由 solver 補建。下例只補一列，`$scenes` 指選中列的數值檔目錄，`$ref` 是 Git 外的 reference cache：

```bash
uv run --directory . --no-sync -- python -m tests.simulate.evolution.contract.family_pareto_reference_producer \
  --converged tools/data/family_pareto/frozen-synthetic.index.json \
  --interaction tools/data/family_pareto/frozen-real.index.json \
  --scene-cache "$scenes" --cache "$ref" --scenario idle_coherence
```

命名操作要求跨所給 index 恰有一列才讀 payload；省略場景則先讀齊整批。已存在的 key 不重求。從[獨立 solver 的支援範圍](../lib/zcu_tools/simulate/evolution/README.md#reference-solver-limits)確認 bath，不自動改 solver。若拆 interaction timeline 續算，粗細兩級各保存完整 DC-basis density 和絕對終點；以所保存狀態與 `start_ns` 繼續，不重置 carrier phase。只有在原 timeline 完成並通過收斂才可發布參考解，中途 checkpoint 不是 cache entry。
