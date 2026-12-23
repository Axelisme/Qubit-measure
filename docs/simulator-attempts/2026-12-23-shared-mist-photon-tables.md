---
date: 2026-12-23
status: adopted
commit: 99c7a459bb13e8621909126db6c4a2ebfe6e0d34
modules:
  - lib/zcu_tools/simulate
  - lib/zcu_tools/simulators
discussion: none
superseded_by: null
---

# MIST 光子表跨 acquire 共用並按需延長

**讀者：** framework-dev、agent。查四個環境共用光子表後，首跑與重跑各省多少，還剩多少成本。

## 核心思路

[光子躍遷表](../../lib/zcu_tools/simulate/README.md#光子躍遷表)只由 DC 點的能階、腔、損耗與溫度決定，和脈衝、頻率、接收器校準無關。原本只有 FTF 跨 acquire 保留它。Single、Integer 和 Six 每次準備都重建，所以六腔掃 11 個頻率要建 66 張表。

現在四個環境用同一套快取，光子模型的全部輸入逐位元相同才共用一張表。每張表一開始是空的，讀出需要更多格點時才接著往上算。每筆讀出只用自己峰值需要的那一段，所以結果和照該峰值直接建表逐位元相同。表的位元組計入[環境的額度](../../lib/zcu_tools/simulators/README.md#preparation-cache)。

## 實測

在本機 Intel Core Ultra 7 258V 比較 `dd076b6b0` → `946c75dce`，排他執行，綁 CPU 0–3，單 worker，BLAS 單執行緒，關閉磁碟快取，`time_scale` 0，固定 seed。兩版各 3 個程序，交錯執行。每個程序先用另一個環境暖機，再量新環境的第一次完整 Run，接著量第二次。

FTF 用[速度量測的 fixture](../../tools/data/experiment_wall_time/case-inputs.json)，其他環境用各自的 `default.yaml` 與 `entry-template.yaml`，讀出頻率設為 580 MHz。

| 場景 | 規模 | 首跑核心秒 | 變化 | 第二次核心秒 | 變化 |
| --- | --- | ---: | ---: | ---: | ---: |
| Six `mux/onetone` | 六腔 × 11 個頻率，1,000 reps × 10 rounds | 3.73 → 1.54 | −59% | 3.81 → 0.73 | −82% |
| Single `onetone/flux_dep` | 5 個磁通 × 101 個頻率 | 3.35 → 3.35 | 0% | 3.27 → 2.29 | −29% |
| Integer `onetone/flux_dep` | 5 個磁通 × 101 個頻率 | 2.00 → 1.99 | −3% | 1.97 → 1.90 | −4% |
| FTF `onetone/flux_dep` | 11 個磁通 × 11 個頻率 | 0.92 → 0.86 | −7% | 0.38 → 0.39 | +2% |
| FTF `chain/ro_optimize/length` | 31 個長度，1,000 reps × 30 rounds | 19.69 → 20.75 | −1% | 未量 | — |

秒數是 3 次的中位數，變化是 3 對成對變化的中位數，兩者的方向不一定一致。Six 的第二次把頻率平移 0.5 MHz，其他場景原樣重跑。第二次在 Six、Single 和 Integer 都不再建表。FTF 原本就跨 acquire 保留表，所以差別很小。

30 次 Run 有 8 次被沒有排隊的程式占用超過一成 CPU，最高 62%。除了 Six，單對的首跑變化從 −35% 到 +28%，所以表中一成以內的差別不能當成變快或變慢。首跑的建表時間另外直接量過：Six 3.13 → 0.83 s，Single 1.00 → 1.01 s，Integer 都是 0.07 s，FTF 磁通掃描 0.50 → 0.46 s。

兩版 Result 逐位元相同。各態機率與轉移矩陣的最大差是 3.7e-20（`99c7a459b`）。峰值 RSS 在 Six 為 743 → 657 MiB，Single 906 → 844 MiB，其餘相差 10 MiB 以內。各場景的光子表共占 0.3–3.0 MB。

計時後，`2e274f617` 讓建表固定用一個 BLAS 執行緒。計時本來就是單執行緒，所以沒有重量。每次延長多約 0.2 ms 用來進出這個限制，延長最多次的 Single 首跑是 151 次，合計約 0.03 s。

## 為何採用

使用者 2026-12-23 裁定四個環境共用一套快取，並按需延長，見 [ADR-0078 的 MIST 例外](../adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。重跑不再建表，首跑沒有變慢，結果也不變。

另外兩種做法沒有採用：

- **固定分級**，每次建滿 4、16、64、256 或 1000 顆光子。未入庫的原型上，Integer 五個磁通點首跑要建 395 格，實際只需要 120 格。
- **建表時用多個 BLAS 執行緒**。把一張表建到 100 顆光子，FTF 約 52 ms、Single 約 90 ms、Integer 約 318 ms，1 個和 8 個執行緒相差不到 2%（`946c75dce`，非排他執行）。

## 留下的線索

- Six 首跑每格仍需 0.140 核心秒，高於[每格 0.1 秒的目標](../adr/0096-simulation-validation.md#模擬器速度目標)，其中 0.075 秒是建表。平移頻率後每格 0.066 秒。
- 六張表各用一個執行緒同時建，比一張接一張建快。用同一個 Single 模型建六張 100 顆光子的表，在 4 顆 CPU 上由 0.47 s 降到 0.18 s（`3a2126d15`，非排他執行，3 次取最快）。照這個比例外推，Six 首跑每格約可降到 0.09–0.10 核心秒。環境目前依序建表，還沒有實作。
