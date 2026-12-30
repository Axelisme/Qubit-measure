**讀者：** framework-dev、agent。比較模擬器的算法或版本，準備場景和參考解。

# 模擬器效能比較

計時或補參考解前，先按[重計算執行器](README.md#重計算執行器)確認執行環境、時間與授權。

## Simulator benchmark

先決定要量單段、完整演化序列，還是[手選實驗的完整 Run](simulation-run.md#實驗-run-牆鐘)。[ADR-0096 的量測層](../docs/adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)分開三類證據；[ADR-0086 的准入](../docs/adr/0086-simulator-charter.md#變更流程與先例)決定何時可改機制或支援格。維護時從[模擬維護流程](../lib/zcu_tools/simulate/maintenance.md)選驗收層，不把下面的比較表當完整 Run 或機制准入證明。

### 比較算法和版本

一個命令在選定的場景上，逐一量每個版本的每個算法，印出一張表：準不準、比最快的合格算法慢幾倍、和第一個版本差多少時間與數值。先查場景和參考解齊不齊，取得量測授權後再計時：

```bash
uv run --directory . --no-sync -- python -m tools.compare_algorithms \
  feature_single_plateau_long --check
uv run --directory . --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out/compare.log" "$budget_s" -- python -m tools.compare_algorithms \
  feature_single_plateau_long --version 現在="$a" --version 新版="$b" --out "$out/run.jsonl"
```

| 要做什麼 | 怎麼給 |
| --- | --- |
| 比同一版的各算法 | 省略 `--version`，只量目前的 checkout |
| 比 CPU 和 GPU | 同一目錄給兩次：`--version cpu="$a"@cpu --version auto="$a"@auto` |
| 只比幾個算法 | 重複 `--family`。`default` 表示讓模擬器自己選 |
| 量[預設集合](data/family_pareto/README.md#owner-與用途) | 不給場景名 |
| 量自備的場景 | `--index` 和 `--scenes`，兩者是同一批 |
| 重印表 | `--show "$out/run.jsonl"`，不計時 |

每個版本在自己的程序裡跑，用自己 checkout 的 `.venv` 和 `zcu_tools`。工具、場景和參考解都來自執行命令的 checkout，所以舊版不必有新場景。未提交的改動也能量，表頭會標明。各版本算出的場景識別碼不同時，工具停止。

缺場景或參考解時，計時前就停下，一次列出全部缺件和補件命令。用[凍結場景](#freeze-numeric-scenes)和[補算參考解](#補算參考解)補齊。

#### 怎麼取樣

每個算法在每個場景上，各版本都重開 source 和 Engine。先跑一次開選路統計的演化，再換新的 Engine 重跑一次，從後一次取判定、數值差和各算法的準備與演化 CPU。前一次在新的 checkout 上會包含 Numba 編譯，所以不用。兩次都不當計時樣本。接著暖機兩次，再量 `--rounds` 輪。比多個版本時，每輪照順序量一次，再倒序量一次，抵消機器的線性漂移。第一次演化超過 60 秒時不重跑也不暖機，只量一輪。計時的演化不開選路統計。這套規則只寫在 [`measure_family`](compare_algorithms.py)。

- 時間只計 `routing.evolve`，包含 Engine 排程，不是裸 kernel。暖跑 ms 是牆鐘中位數，CPU ms 是整個程序的 CPU 中位數。
- 「和第一版比」先算每輪的時間總和之比，再取各輪的中位數。小於 1 表示較快。
- 準備和演化 CPU 是單一執行緒的時間，來自開統計的那一次，不能拿來拆解計時樣本。
- 差別在 10% 以內時，先把同一版給兩次，看這台機器的波動多大。

#### 怎麼讀判定

| 判定 | 意思 |
| --- | --- |
| 合格、超過上限 | 跑完整個序列，以末態 density 對獨立參考解的最大差判定。超過上限仍列數值和時間，但不參與最快的排名。 |
| 精度檢查或前提不符 | 有區段適合這個算法，但它的精度檢查或前提拒絕。不計時。 |
| 不適用 | 沒有適合的區段，或這個版本還沒有這個算法。不計時。 |
| 逾時 | 單次演化超過 `--timeout`。工具停掉那個版本的程序，下一個算法換新程序。 |
| 未量 | 執行中途停止，還沒輪到。 |

**規則。** 已放行且正常完成的結果若超限，照錄 `over_limit`。不為了跑表補 guard 而掩蓋失準；只有算出無效結果並報錯時才補檢查條件。兩種情況都不為了跑表調高預算。

**依據。** 使用者 2026-12-12 裁定此為 Pareto 量表的記錄與補檢查規則，不是其他 runtime guard 的變更規則。[B2c 的原誤差與遷移後核對](data/family_pareto/README.md#單音-b2c-的機制診斷)是保留超限數值供後續定位的例子。

比多個場景時，另有兩張表：各場景最快的算法，以及各算法在哪些場景最快。不同場景的秒數不能直接相比。去留 family 另按 [ADR-0096 的雙時計、同 VM A/A、長序列與使用者審核](../docs/adr/0096-simulation-validation.md#family-去留合格只比耗時)，一張表不夠。

#### 中途停止

每量到一筆就寫進 `--out` 指定的檔，已存在的檔不覆寫。被中斷或強制終止後，用 `--show` 印出已量到的部分，表頭會標明未完成。未經授權不要自動重跑。舊工具的矩陣和報表怎麼讀，見[格式歷程](../docs/storage-format-history/2026-12-30-compare-algorithms.md)。

### 入庫的摘要

#### Library baseline

[共用庫基線](data/family_pareto/summaries/library-baseline.md)附逐場景 JSON 和 Markdown 及量測身分。[優勢場景](data/family_pareto/README.md#family-優勢場景)還有另行補量的證據。JSON 是數字來源，Markdown 是閱讀版。不要跨場景或分次量測直接比較時間。

#### Historical tables

[歷史表入口](data/family_pareto/README.md#歷史場景)可找原十三張表、兩個隨機相位報表與另次重測的 A 列。它們不屬於現行預設場景集合，也不靠現行 CLI 重算歷史支配。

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
