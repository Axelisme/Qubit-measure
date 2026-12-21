---
date: 2026-11-14
status: superseded
superseded_by: 2026-11-15-t6-channel-removal.md
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-10-18-direct-integration.md
  - docs/discussions/2026-10-18-planner-evidence-and-overhead.md
basis:
  - "repo base@84bdeed3d92375c3a0f0856129dff8a22b51950d"
  - "repo integration@5214e2275e2bb7694a70cf77710b945554ea85f2：落地候選的實作，後續 promotion 只增加本文與索引"
---

# t6 曾按整個 acquire 的重用量選 channel 或 direct

## 結論

2026-11-12，使用者同意以 `H0` 旋轉座標加速精確解，不增 family，也不做 RWA，並建議考慮用同一思路優化其他場景。隔天使用者選擇讓 direct 的局部容差跟段落 budget 走。Agent 隨後依代裁授權採用 direct／channel 雙路、由 dispatch helper 定價，首次 prepare 才盤點，當時留待使用者覆核。2026-11-15，使用者在覆核時選擇移除 channel 和價格分支，取代本文的雙路選擇；direct 容差與共用積分入口沒有改。[接替裁定](2026-11-15-t6-channel-removal.md)記為何當時受測的工作負載沒有選用 channel。

## 問題：單次 channel 建置不值得，高重用呢

初批真實工作負載中，`t6` 最慢。每組 flux、port、carrier、gain、長度先建一個 441×441 channel；每組要 56–65 秒，幾乎不隨長度變。掃長度時每 key 只用一次，無法攤提。原型改在旋轉座標積分一個 density，四個單點都比原 `t6` 準，耗時比從 20 ns 的 0.017 到 1000 ns 的 0.75。Direct 成本近似隨長度線性增加，且要逐輸入狀態重積，四個單點不足以支持移除高重用的 channel。本文沒有記該批量表和四個單點原型的確切量測 checkout。

當時的 `t6` 名稱、適用域、guard 與失敗就 raise 的契約都保留，仍是常數單 tone 的最後一道精確候選。Direct 每 row 在 `H0` 旋轉座標積分 density，用完整 secular bath；這不是改成近似模型。[先前 direct 研究](2026-10-18-direct-integration.md)記 interaction picture 與 budget 容差的校準，不能用它的場景取代本次驗收。

## 使用者選 budget 容差

2026-11-13，使用者選擇依每段 budget `B` 定 direct 的局部容差，而非固定 `rtol=2e-11`、`atol=2e-13`。固定緊容差的誤差約 `1e-11`，而 `dop853` 已量到約 `1e-6`，仍比 `2e-3` 門檻小約三個數量級。多留的精度不值得保留原成本。改完後，掃長度的耗時從約 48 秒降到約 6 秒；本文沒有記這組前後的確切量測 checkout。

Direct 與 `dop853` 取相同的 `rtol=min(1e-4, 0.03B)`、`atol=min(1e-6, 0.0003B)`，共用 [`dop853.advance_endpoints`](../../lib/zcu_tools/simulate/evolution/kernels/dop853.py) 而非再維護一套 integrator。Channel 的控制沒改。局部容差與單點誤差不是整條序列的保證，驗收仍比對最後完整 density。

## Agent 代裁讓 dispatch 依完整 acquire 選路

Agent 採依成本擇一，以讓低重用輸入不建 channel，又保留高重用路徑。每個 prepare key 在 `N×C_direct<C_channel` 時才選 direct，否則選 channel。`N` 是完整 acquire 中該 key 的 row 數，不是 worker 子集或 routing history。當時沿用 Evolution README 的價格式，以 `5214e2275` 的 `_t6_dispatch` 為實作依據，單位為秒：

- `C_direct = 0.0012*d*max(1, f/0.582)*(M/21)^3`。
- `C_channel = 31*(M/21)^5`。

`M` 是能階數，`d` 是長度（ns），`f` 是載頻絕對值（GHz）。Direct 的係數取自暖機的 21 能階 I／L 場景，channel 的 31 秒取自當時的 production 建置匯總；冪次和載頻因子沒有跨域校準。這些估值只供選路，不是驗收數字。Phase 與 start time 不進 prepare key，只在 apply 使用。舊 channel 播放用同一 key 的已建係數，按每列相位取值；相位不同不等於每列都重建 channel。

使用者 2026-10-18 已裁定決策分類端知道各算法，數值做法留在算法自身。當時依 [ADR-0078〈內部允許實質耦合，dispatch 擁有決策知識〉](../adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識) 和既有全 acquire inventory 的例子（`84bdeed3d` 的 `multitone_gate` 預設成本偏好需同 key 至少 20 次，固定 family 時不受這條成本門檻限制），讓 `_t6_dispatch` 負責盤點、價格和選擇，kernel 只建並使用選定的數值產品。初版曾把選擇放在 kernel，review 查出原本的 publishers 都在 dispatch，不能當作 kernel 定價的先例，也沒有理由為 `t6` 劃出例外。共用 `dop853` 積分則遵循同 ADR〈算法內聚，共用數值有單一 owner〉，不另為 `t6` 開例外。

比較過由 dispatch 預先發布、kernel 只讀，但要改 standalone 契約與大量測試，換來的只是觸發者不同。最後讓 `WorkPlan` 保留完整 table，由第一次 `t6.prepare` 觸發 helper 發布完整 inventory，prefixes 和 workers 共用，不重掃自己的子集。缺少已發布的 key 仍 fast fail；standalone 既沒有完整 geometry、也沒有已發布 inventory 時，仍須以完整 table 和對應 source 呼叫 `_t6_dispatch.publish_inventory` 或讓 prepare 觸發發佈。有 `work_plan.complete_table` 時用它；已發佈後則沿用該份 inventory，不因子集重建。在 `create_work_plan` 一律建 inventory 會讓不用 `t6` 的 plan 也掃候選。最初曾把 1–2 ms 變慢歸因於它，同 session 配對後撤回；跨時段漂移不是掃描成本，lazy 的理由只是避免不必要的掃描。

當時不採單走 channel，因為它解不了掃長度的建置瓶頸；不採單走 direct，因為還沒有高重用的足夠證據。只在建 channel 時改旋轉座標未有速度證據。把 `dop853` 加入 plateau 候選會增加同類輸入的路徑，當時還要求誤差不得變大。把 direct 的選擇交給 family 層、轉往 `dop853` 也不符不增 family 的邊界。只比單列 direct 和一次 channel 建置也沒有採用或判成不可行，先留後議。

## 耗時驗收

四個真實場景各有 21 能階、24 點。誤差是整條序列最後完整 density 對獨立參考的最大元素絕對差；wall 只列 `t6` 的 first-evolve，單位秒。

| 場景 | 最終誤差 | 新 wall | 舊 wall |
| --- | ---: | ---: | ---: |
| 掃長度 | `1.16e-4` | 6.3 | 736 |
| 固定 gate 掃 idle | `2.58e-5` | 1.15 | 31.4 |
| 掃 carrier | `5.95e-4` | 28.5 | 872 |
| 可變 gate 序列 | `6.08e-5` | 1.18 | 731 |

四案都過 `≤2e-3`。Benchmark 初次用跨時段基準比，有 30 格超過 10%；它們包含不同 baseline，不是 30 個獨立 workloads，失敗仍保留。但跨時段漂移不能單獨用來判斷策略成本。再與 base 做同 session ABBA，30 格成對比值的中位數在 0.960–1.033，均通過不慢超過 10% 的門檻。這支持當時的不退步結論，不證明先前變慢是建 inventory 造成。[早期 planner 配對](2026-10-18-planner-evidence-and-overhead.md)也曾發現規劃等固定成本足以吃掉數值部分的收益。

上述數字沿用最後一次 ownership 重構前的量測，本文沒有記每側確切 checkout。落地候選 `5214e2275` 沒重測耗時；先核對四場景的輸入、reference 身分和全部 52 個 key，結果選路相同，才沿用舊數字。

## 當時留下的問題

新價格讓已量的 52 個 key 全選 direct，舊價格有 3 個選 channel。若只比單列成本，inventory 可刪，但高重用 key 不再自動選 channel。價格的能階數冪次與載頻因子未跨域校準，direct 只有 21 能階、約 0.582 GHz 的資料，也沒估 prefix 到期後的 channel 重建成本。

一個 shot 中的 cavity drive、多次讀出、flux 脈衝與長序列沒有這次的證據。當次沒有把加速工作擴到 `dop853`／`flux_dop853`；共用積分入口也不表示兩者已驗收。

## 依據與接替

`84bdeed3d` 是 base，`5214e2275` 是最後重構後的實作候選，不是上表新舊雙方的量測收據。之後僅新增本文與索引。Spike 報告、原始決策討論與量測收據未入庫；舊 `_t6_dispatch` 與 kernel 分工可依 basis commit 查。[Family Pareto 工具](../../tools/family_pareto.py)與[計時模式說明](../../tools/simulation-benchmark.md#engine-family-pareto-table)，不能用來補這輪 ABBA 的命令或收據。

2026-11-15 的覆核不是追認雙路設計；使用者刪除 channel、價格、inventory 與相關播放，只留 direct。對刪除原因及尚可重評的高重用輸入，見 [t6 只保留 direct](2026-11-15-t6-channel-removal.md)；查後續局部契約見 [Evolution README〈t6 只保留 direct〉](../../lib/zcu_tools/simulate/evolution/README.md#t6-只保留-direct)。
