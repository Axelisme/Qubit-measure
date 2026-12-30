---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-17-dop853-profile-scenario-routing.md
  - 2026-11-14-sampled-multitone-interim.md
  - ../../tools/README.md
  - ../../lib/zcu_tools/simulate/evolution/README.md
basis:
  repo: f2df2414f6903243c0485c07e507570ef3f6b754
  external: none
---

# DOP853 加速路線的證據與未驗項

## 結論

2026-11-17 收尾時，只有多 worker 路線在指定 Gaussian 批次有合格精度及按輪配對的加速。取樣前導共享沒有實測收益；載波積分原型在 14 個座標都超過誤差門檻。使用者接受流程減重與五小時收尾的範圍凍結。GPU 的 14 組比較、discovery、環境和將共用 Session 量法與文件放寬到非 Engine 工作，全延下次。未量不等於 0、未達 2 倍或 GPU 無益。本次未選 production 路徑、改預設、加實作、補量測或加驗收入口。範圍凍結後不開新設計題或票券，也不等新的裁定。

## 用什麼輸入比較

取樣雙 tone 重疊列需要數值演化完整驅動。輸入自帶 single-fluxonium 模型，不讀實驗 YAML 或私有校準。每段有兩個同起同止的 tone，Gaussian 也以線性取樣包絡輸入；另一包絡不是 Gaussian。不是已校準的 STIRAP 轉移。下列 7 個座標各配兩種包絡，共 14 組。D 是單段時長，L 是保留能階，K 是每條包絡的 knots，N 是同一 timeline 串接同段的次數；每組一點，總長 D×N，每次只改一軸。

| 座標 | D ns | L | K | N |
| --- | ---: | ---: | ---: | ---: |
| 基準 | 20 | 8 | 9 | 1 |
| 時長 | 40 | 8 | 9 | 1 |
| 能階 | 20 | 20 | 9 | 1 |
| 取樣密度 | 20 | 8 | 17 | 1 |
| 重複 2 段 | 20 | 8 | 9 | 2 |
| 重複 20 段 | 20 | 8 | 9 | 20 |
| 重複 100 段 | 20 | 8 | 9 | 100 |

`2514d94be` 是 profile、worker 與代表 inspect 所用 repo 候選。原 14 組 DOP853 對獨立參考的完整 density 最大差 `5.70977479e-5`，低於 `2e-3`；兩 checkout 的 simulate 實作相同，是 A/A 控制。14 組 self-time 最高均為 `advance_endpoints`，Numba 內部未拆帳，不能用這份 profile 估算其中某一步的收益。計時包當時的公開入口 `Engine.evolve`，不是裸 kernel；不能用 profile 的 calling-thread CPU 或每 logical row 攤提拆正式 telemetry-off 樣本。同維參考一致也不證明 retained-level 截斷已收斂。

## 多 worker 的配對結果

另一批取 D=20 ns、L=8、K=9、N=1 的 Gaussian，64 個獨立點，Pump gain 0.8–1.2、Stokes 不變。同 checkout 固定 `families=("dop853",)`、budget `1e-3`，用共用 SampleRunner 的 `warm_clear_history`，CPU 0–7、native thread 數 1。各寬度熱機兩次，另有一筆開場不保留。以 [1,2,8,4]、[2,4,1,8]、[4,8,2,1]、[8,1,4,2] 四種順序各跑兩遍，共 8 輪、32 筆，telemetry off。正式計時後才另做每寬度一筆 telemetry-on 診斷，不進計時。

每輪先取 1-worker 時間除以同輪 N-worker 時間，再取 8 個比值的中位與 linear Q25／Q75。IQR 是分散範圍而非信賴區間，不是兩組中位數相除。

| Workers | Wall median s | Wall T1/TN median | Wall 比值 linear IQR | 效率 speedup/workers | Process median s | Process T1/TN median |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 1.304899 | 1.000000 | [1.000000, 1.000000] | 1.000000 | 1.300756 | 1.000000 |
| 2 | 0.709484 | 1.824922 | [1.803721, 1.870863] | 0.912461 | 1.366777 | 0.947553 |
| 4 | 0.409913 | 3.170395 | [3.106459, 3.265609] | 0.792599 | 1.515028 | 0.859121 |
| 8 | 0.329593 | 4.002307 | [3.911054, 4.071161] | 0.500288 | 1.966037 | 0.660299 |

各非基準組的 wall IQR 都高於 1；process clock 計全 process 的 CPU，增加 workers 反而花更多 CPU，8 workers 的 wall 效率約 0.50。32 筆 `64×8×8` 完整複數 density 與第一筆 W1 逐位相同；對同座標獨立參考最大差 `8.31179654e-6`，參考兩級收斂差 `2.06024087e-12`。不能只靠 workers 彼此相同判精度，或靠不同時段的控制計時算 speedup。其他取樣批次、實際序列和環境設定仍須各自配對，查成本及精度。

## 取樣前導共享：省零不是擴充上限

原 14 組各一點，64 點批次的 Pump 又從 t=0 起不同；重複段不會形成跨 timeline 前導。當時自動共享在無 caller 初態時，找 start>0、恰一個 active constant tone 的 probe；同起點須至少兩列，且之前完整物理歷史相同，才共享 probe 起點前的 density。前導本身可含取樣 drive。這是當時查到的行為：[prefix 的 `certify`](../../lib/zcu_tools/simulate/evolution/_prefix.py)做分組，[planning 的 `plan`](../../lib/zcu_tools/simulate/evolution/_planning.py)負責初態條件與分段，不是公開保證。

Drive-only Gaussian STIRAP 的 σ=0.07 µs、lead=0.105 µs，以及 GUI seed 的 σ=0.05 µs、lead=0.05 µs 都沒有可形成共享的合格 probe 分組。相同 Stokes detuning 可以有相同 Stokes-only 前導，卻不觸發自動條件，GUI 也未做 caller 接續，故依條件判斷省零，未做有無共享計時。其他有至少 10 ns 等值平段的 gauss、cosine、drag、arb 設定尚不能推論。

另一個八態合成 lead 掃描 `overlapping_shaped_tones`，預設選路、`first_evolve` 的 apply calling-thread CPU median：DOP853 19.6888043 秒、period_table 0.091967875 秒、shaped_sambe 0.085473192 秒。後兩者含單 tone 前導和尾段，合計約占已報 apply 的 0.9%。本文沒有記該比較的量測 commit。模型、包絡、路由、guard、prepare 都可能改變；這既不是共享收益上限，也不是預期倍率，不能為共享方案定價或從 cache hits、logical rows 倒推分組。

當時候選量法用同 checkout 的序列層 Gaussian STIRAP detuning 批次比較整批 `evolve`，與每個 Stokes detuning 算一個代表前導後用 [`TimelineBatch.start_ns`／`initial_densities`](../../lib/zcu_tools/simulate/evolution/README.md#public-entry-points)接續。把代表前導成本一起計，報序列 wall、process 與完整 density 差，不當作裸 kernel。當時未做這個對照，也未加開關或診斷。

## `multitone_rwa`：未到數值 guard

當時只准 fixed-flux、兩個 constant 包絡，取樣重疊先在 admission 被拒。等值平段若達至少 10 ns，會切為 constant 列，兩個平段仍可進 `two`，不在該拒收結論。重新放行不是調寬 guard，當時仍須依[過渡期拒收](2026-11-14-sampled-multitone-interim.md)另裁、驗完整序列精度並恢復 19／20 次成本邊界。後來的[取樣實測放行](2026-11-18-sampled-multitone-rwa-admission.md)是另案。

`dop853_segment-gaussian-d20-l8-k9-r1-p1` 和 `dop853_segment-sampled-d20-l8-k9-r1-p1` 各做預設、只允許 `multitone_rwa` 兩次 inspect，budget `1e-3`、1 worker，不演化 density。兩個預設都在 batch0／point0／segment0、start 0 ns、duration 20 ns 報 multitone_rwa rejected、dop853 accepted 且 selected。固定 family 則各報 `NoValidKernel`，domain=multiple、attempted=[multitone_rwa]、points=[0]、segments=[0]。研究共 15 場景，包括 14 個單點與一個 64 點批次；其餘 13 場景只依構造推論 `multitone_rwa` 拒收，未逐場 inspect，不能推論預設都選 DOP853。不能用 pinned 計時推定預設路由，也不能靠 inspect 證明內部沒誤走數值 guard，或把未列、deferred、untested_after_short_circuit 當數值拒收。`NoValidKernel` 只描述首個失敗 group。現行查詢限制見 [Dispatch inspection](../../lib/zcu_tools/simulate/evolution/README.md#dispatch-inspection)。

## 載波積分器的有限負結果

Scratch 原型的 repo HEAD 固定於 `e399448fa`。用 exact-moment interaction-picture Magnus1 加 secular Strang，每個線性包絡區間解析積分載波與 Bohr 頻率，不做 RWA。仍有時間排序、bath splitting 和長序列累積誤差。每 knot 區間 coarse 一步、fine 兩步，每次兩個網格都重算並計時，回 fine density；不依結果細化，也不用矩陣冪代替 N 段。

A 是單 worker、固定 `dop853` 的 Engine，telemetry on；B 是原型。每座標各臂暖機兩次、三組 ABBA，各臂留六筆；每組用 A 的兩筆時間和除以 B 的兩筆，再取中位與 linear IQR。下表是各臂八次呼叫的最大逐元複數 density 差，門檻 `2e-3`，非相同 production 接線的裸 kernel 比較。

| D ns | L | K | N | Gaussian A 誤差 | Gaussian B 誤差 | Sampled A 誤差 | Sampled B 誤差 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 8 | 9 | 1 | 7.25252e-6 | 0.00765016 | 9.55623e-6 | 0.00712557 |
| 40 | 8 | 9 | 1 | 5.97655e-6 | 0.00427262 | 7.72358e-6 | 0.0180551 |
| 20 | 20 | 9 | 1 | 1.51266e-5 | 0.00764988 | 9.28288e-6 | 0.00712541 |
| 20 | 8 | 17 | 1 | 9.14882e-6 | 0.00289556 | 3.24415e-6 | 0.00314243 |
| 20 | 8 | 9 | 2 | 4.61093e-6 | 0.00832746 | 2.01975e-6 | 0.00837381 |
| 20 | 8 | 9 | 20 | 1.17901e-5 | 0.109769 | 9.27604e-6 | 0.137686 |
| 20 | 8 | 9 | 100 | 5.70977e-5 | 0.205189 | 3.15888e-5 | 0.135100 |

獨立 full-Lindblad interaction reference 的兩級 rtol／atol 為 `2e-10/2e-12`、`2e-12/2e-14`，14 組最大收斂差 `1.53583590e-10`。A 全過、B 全不過。Gaussian 基準的 raw wall A/B 中位 2.94338，不能稱有效 2 倍。只否決這個固定兩網格原型；達標所需的網格及耗時仍未知。它只處理靜態 DC 與完整重啟初態，未驗 continuation、continuous flux、segment shifts 或 production routing。數值程式約 131 行，整合和 guard 另估 200–400 行，未實作，不能把原型直接移植。

原量測沒有 numeric process 的 native corroboration，也未觀察是否出現 transient children 或其資源。後續只讀核對了 224 份 archive、560 個 complex128 矩陣與原 metrics 相符，不能補出歷史 process 證據。這不是正式速度門檻或完整 CPU／process 規範的驗收。原始工作檔未入庫；commit 是 repo 狀態，不表示原型已入庫或此報告另做量測。

## GPU 當時未量

GPU 的全 14 組沒有速度或密度誤差結果，FP64 與批次成本也未驗。合成 CPU 準備不等於 GPU backend，也沒有完成非 Engine 的共同 Session 量法。後續[OpenCL 配對驗收](2026-11-18-ftf-gpu-dop853-backend.md)是另一個工作負載，不補成原 14 組測量。

[Profile 接線](2026-11-17-dop853-profile-scenario-routing.md)記名稱與 producer 責任；專用單段用法（`6374a1368` 時的 `tools/simulation-benchmark.md`〈Dedicated DOP853 segments〉，已刪除）的輸入宣告不證明已測。[ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)分開單段、inspect 與完整序列證據；若研究序列效果，須比多段 `TimelineBatch` 的最終 density 和總時間，不加 program→acquire E2E。共享、任意取樣的多 worker 收益、取樣准入與達標的載波算法都留待下次研究。報告 repo 基準為 `f2df2414f`。
