---
date: 2026-10-18
status: active
superseded_by: null
related:
  - docs/adr/retired/0077-numerical-plans-and-replay.md
  - docs/discussions/2026-10-18-dyson-input-reuse.md
  - docs/discussions/2026-10-18-two-tone-floquet.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@b5f8b8f23：span-aware planner 設計研究基線"
  - "repo@88215e1d6、16b1dde43：stage calibration 與 acquire validation 時的 main"
  - "repo@12f9e96a3、c9dd66071：最後兩輪重掃基線"
---

# Constant planner 精度通過，整次 acquire 的速度沒有過關

## 結論

當時的 constant planner 通過精度驗收，卻沒有任何 profile 通過正式效能放行。144 組完整 Engine call 的 acquire 配對中，候選有 100 組較慢。這個 gate 不含 Engine 以外的取數工作。短 acquire 的 planning、cover、guards 和 admission 固定成本，足以吃掉數值部分的收益。階段模型能解釋個別算法成本，不能代替完整 acquire 的驗收。後來 `46647a3a5` 移除未啟用的 planner 與 checked replay，隨 `06466e488` 併入。[退役 ADR-0077](../adr/retired/0077-numerical-plans-and-replay.md)保留 10 月 17 日的原裁定與 planner 放行規則，[Evolution 公開入口](../../lib/zcu_tools/simulate/evolution/README.md#public-entry-points)說明後續如何建立與執行演化請求。

## 為什麼先收集整個 acquire 的資訊

先照固定順序選 family，再建共用 preparation，無法比較整個 acquire 的建置、重用、套用和壽命。相同輸入的 Dyson、不同輸入的 plateau、長 ramp 和只用一次的 T6 都有不同成本，不適合只報一個逐 row family 價格。

以 `b5f8b8f23` 為基線，研究選 span-aware resource planner。候選可覆蓋完整 pulse 或 sequence，不先把每個 event interval 固定分派；一個 shared build 有自己的 consumers 與壽命。原型用已存資料計算排程，沒跑新 simulation，也沒有新的 wall 收益。

研究原建議 kernel 用通用 declarations 報能力。使用者在 2026-10-18 修正：「看起來planner與使用的算法是本質高偶合，那planner可以清楚的區分每個算法是合理的架構，不需要特別抽象化，然後我認為planner先彙整全部資訊再決定每段的演化算法是正確的思路」。分類有用的資訊都可讓 planner 知道，無須以通用 memory accounting 或成本 plugin 為先決條件。當時可有限估算 T6 大型 allocations；其他未知配置不能填零當成上界。

## 試交付了什麼，沒有放行什麼

| 非預設機制 | 當時能做的事與限制 |
| --- | --- |
| Declarations、family profiles | 記錄算法身分、階段工作量和資源估值，未讀這些資料的正式選路不會自行改善。 |
| Shadow plan、cover graph | 估整個 acquire 的 build、reuse 和 critical path；沒執行演化，不能證明 wall 有收益。 |
| Constant planner | 直接辨認 T4、Dyson、Hilbert period、T6、DOP853，有限且確定地搜尋 cover；保留完整 incumbent，不因估分較好就放行。 |
| Calibration、evidence profile | 用單核心係數、source closure 和 domain／resource 證書固定適用範圍；沒有取得正式放行的 dataset。 |
| Provider、legacy-plan adapter | 把候選或舊路轉成有 ownership 的執行計畫。計畫能算對，不等於值得付規劃成本。 |
| Cache reservation、consumer references | 表達共用 build 的容量與壽命，不能拿 cache bytes 當 RSS，也沒有建立一般的 process RAM 上界。 |

當時的 profile 遇 source、kernel、dependency、revision 或實際 domain／resources 不符，仍先走 legacy。細項見[退役 ADR-0077 的 profile 門檻](../adr/retired/0077-numerical-plans-and-replay.md#profile-與-kernel-revisions)；[Pinned replay](../adr/retired/0077-numerical-plans-and-replay.md#pinned-replay)記輸入檢查與如何重播既定 assignment，不重新選路。原數值 guards 照舊，prepare／apply 失敗不能被吞掉。

### 20 fit、16 held-out 與完整 acquire gate

Stage calibration 將 build、bind、apply 分開量，以獨立參考驗精度。20 個 fit 和 16 個 held-out 都是三能階的合成 secular 模型，不是 16 能階 FTF。能階為 `[0, 0.13, 0.26] GHz`，用固定 directional rates、dephasing、單一 Hermitian X/Y port、mixed diagonal 與 coherent 兩種 exact inputs。每次 acquire 四 rows 共一 key，duration 2 ns、budget `1e-3`。Carrier／gain 為 `0.3/0.0001`、`0.3/0.04`、`−0.02/0.002`、`1.2/0.001` 與 idle，另按 phase 分 fit 和 held-out。

實測一、兩個 workers，cache limit 1 MiB。六 workers 的邏輯單元例不是六核心性能驗證；沒有加入 FTF、其他 dimensions、baths、inputs、多 interval 或其他 cache 容量。計時包住完整 Engine call，含 admission、planning、guards、prepare、bind、apply，以及 pool 和 native-limit 的生命週期。不共用受測 RHS 的獨立 full Lindblad 參考在計時外，用 SciPy DOP853，`rtol=1e-10`、`atol=1e-12`、`max_step=0.05 ns`。

驗收時 main 是 `16b1dde43`，calibration lane 起於 `7687b69ca`；比對後沿用原 numeric source closure。第二個有限額的 run 做完 36 案，交錯 legacy 和 candidate，cold 各一次、warm 各三次取中位數。Cold 指 prepare cache，不是 JIT cold。Affinity 是 CPU 0／1、native threads=1；報告未把本表標成逐 pair 無干擾。兩 workers 的短 calls 有明顯波動，不能只挑最快一次。

| Workers | Prepare cache | Legacy，逐案數值加總 | Candidate，逐案數值加總 | Candidate 較慢 |
| ---: | --- | ---: | ---: | --- |
| 1 | Cold | 0.317760 秒 | 0.172818 秒 | 23／36 |
| 1 | Warm | 0.112650 秒 | 0.147269 秒 | 36／36，總和慢 30.73% |
| 2 | Cold | 1.074498 秒 | 0.968736 秒 | 18／36 |
| 2 | Warm | 0.572267 秒 | 0.597278 秒 | 23／36，總和慢 4.37% |

每格加總不是一次大型 acquire 的 wall。最慢配對的比值約 2.185。候選的 population 最大絕對差約 `1.48e-6`，完整三階 density 約 `4.15e-6`，均在 `1e-2` 內。放行要求各 workload 的 cold 和 warm 都不慢於 legacy。精度合格或 cold 加總較快，不能抵銷個案與 warm 回歸。最後修正 port binding 與 argument validation 後沒有重跑重型驗收；不能把表中 wall 當成最後 tree 的量測，也沒有發布已放行的 profile。本文沒有記實際跑配對的候選 checkout。

不以 stage 擬合或用合成 weak-coupling factors 得到的 kernel 提速代替整體驗收。合成弱耦合的 component timing 沒有驗證 guards 與 representation transitions 在正式 acquire 的影響；舊 kernel revision 的係數也不能直接套到新 closure。刪除較慢的 held-out、挑快案、擴大 domain 或填入舊 16 能階 wall 都會換掉原驗證問題。

## 重掃只用來找瓶頸

S9 的 throughput 與 qualitative 用不同控制，見[兩套 S9 場景](2026-10-18-two-tone-floquet.md#問題)。重掃記錄沒有逐輪列齊計時起訖，不與上面的完整 Engine 呼叫直接比秒數。

- **早期 profiling。** `ee701ee7c`、一 worker、小規模暖機，含目標特有 JIT。S3／S5 的 singleton T6 prepare 為 36.197／20.294 秒；S9 的 guard 與 prepare 重建相同 frame 約 10.3 秒。S4／S6 被 readout 拒絕，RWA 沒有命中。這不足以支持立刻另寫 coherent-input 算法，也不是穩態吞吐量。
- **同輪驗收。** `dcdc02353` 對 `ee701ee7c`，S1 classification 3.813 → 0.095 秒、acquire 16.762 → 6.889 秒。S3 201 點 7.268 秒、S9 五點 19.440 秒仍未達目標。S8 移出驗收，S9 shift 未解；報告、表和結論出自同一輪。`b5f8b8f23` 的後續全驗收，F9／F10 的 warm 仍是 3.589／5.175 秒，超過 3 秒。F15 全 grid 未解，F14 完整 strict 未完成，F1／F4／F8 的回退主要在 first process。主要驗收用兩 workers、native threads=1；S 完整目標暖機，L／F 仍小規模暖機，不能一律當穩態。截尾 runs 留在紀錄中，不算通過。
- **最後重掃。** R3 的 34 案供普通 period 零 routing 的停止判斷。R5 在 `12f9e96a3` 擴為 36 案，24 個 numeric targets 通過，L3／L4 只得有干擾的上界。Direct-first throughput 初篩約省 82%，當時還未量精度，不能先放行；含佔位的草稿不是另一輪。R6 在 `c9dd66071` 以兩 workers 完成 36 案，完整目標暖機後清 cache。L7strong、throughput、L8 的 wall 是 3.507、1.489、0.963 秒；34 案至少有一次無干擾，兩個極短場景仍有干擾。F15wide 的 guard 和 period prepare 占診斷 CPU 的 31.7%、28.5%，S9 qualitative guard 占 74%。

重掃分開 first-use、warm、加探針的診斷。R5 和 R6 不交錯，也不是同一組 instrumentation 或負載，不能跨輪相除宣稱因果收益或通過 2% 的不退步門檻。Workers 的 elapsed 加總也不是 acquire wall。

### 後續需要的證據

要再試 planner，得先降低固定規劃成本，再配對完整 acquire，對照重試當時的最新預設路徑。這些資料未證明跨 evolve workspace、prefix lifetime 或消除重算的收益，也沒有替未驗 representations 取得放行。

## 依據

原始工作檔未入庫。文中 S9 兩套控制需分開，見[雙 tone Floquet 的場景表](2026-10-18-two-tone-floquet.md#問題)；[常數週期的停止條件](2026-10-18-constant-period-builders.md#沒有再做的量測)記 34 案為何停止 adaptive-counts 研究。算法本身另有[相同輸入可否共用 Dyson 收縮](2026-10-18-dyson-input-reuse.md)、[長 ramp 的 guard 建表成本](2026-10-18-shaped-period-and-gates.md)、[縮短 direct 積分](2026-10-18-direct-integration.md)和 [Engine 計時之外的 ADC 離散和](2026-10-18-readout-discrete-sums.md)的證據。它們不是 planner 驗收，也不能把已做到的優化重算成預期收益。
