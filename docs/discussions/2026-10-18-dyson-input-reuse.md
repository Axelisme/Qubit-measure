---
date: 2026-10-18
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-17-ftf-dyson-guard-and-classification.md
  - docs/discussions/2026-10-18-constant-period-builders.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@30971bec7、c0a3077c0：早期診斷與正式驗收"
  - "repo@a5ffa6135、16b1dde43：共用表與 distinct-input 研究基線"
---

# Dyson 的解析分類、輸入共用與 sparse scan

## 結論

當時先用 `r`、`r₂` 與解析 B2 排除不適合二階 Dyson 的輸入，用共用表只收縮一次相同輸入的 paths，不共用輸入的短 plateau 則優先比較 Hilbert period。跳過零 coupling 的 sparse scan 沒採用：R37 的完整 acquire 只省 12.6%，未達 20% 的研究目標。這是截至 `f152eff67` 的取捨，不是現行適用域；現行[候選門檻](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)見 kernel 總表；[dispatch 的 `classify_plateau`](../../lib/zcu_tools/simulate/evolution/_dispatch.py)可查平台段的實際候選順序。

## 分類和事後檢查不是同一件事

早期單列診斷有 14,991,360 個二階候選，只需真正計算 20,800 個 divided differences。快取 scalar 函式不會消除枚舉、組係數和 density 收縮的成本。另一個問題是入口態：source 初態、共用前綴的輸出、各 ramp 演化後的輸出不能互代，否則 guard 和結果都會變。使用者在[前一天的分類討論](2026-10-17-ftf-dyson-guard-and-classification.md)要求先做輕量分類、不為檢查重算同一段。

當時 `r`、`r₂` 各限制一階、二階 drive ratio。B2 用 scalar transition bounds 估未剪枝二階 Dyson 相對 free evolution 的 population 變化，不枚舉 modal paths，也不先演化 density。門檻是 `r ≤ min(0.1, 0.25 × budget^(1/3))`、`r₂ ≤ 0.05` 及 `B2 + budget/8 ≤ min(0.02, (1.5 × budget)^(2/3))`。若 `budget=1e-3`，`r` 上限為 0.025，B2 加 0.000125 後約須低於 0.0131。係數由合成模型校準，不是任意多能階的誤差定理。

已知入口用轉基底後的完整 density，B2 取 population differences、pair coherence 大小和 off-diagonal trace norm，不先把小 coherence 清零。未知前綴只用任意輸入上界，不能讀 worker 正演化的 density 來選路。已認證的 no-drive prefix 保留 B2 豁免，driven prefix 須通過 actual-input B2。Apply 後再比較同一輸入的 free evolution，算輸出 population 的 `|Δp|`。超標只記錄和警告，不修補也不重算；它不是對 exact dynamics 的誤差。分類拒絕發生在 apply 前，與開始數值操作後的失敗不同。

<a id="相同輸入先收縮之後重用-paths"></a>

## 何時共用表划算

`30971bec7` 的單 flux × 2,001 freq、單 worker Engine 獨立原型，從 404.036 秒降到 7.933 秒，最大 density 差 `2.19e-19`。這不是完整 acquire 或正式驗收；原摘要沒有記交錯或 foreign fraction，不當成 clean pair。舊共用表仍花 Python 建表。相較於 `a5ffa6135` 的舊表，新共用表按非零 coupling／input 拓樸預配陣列，用整數 key 配共軛 paths，再用單執行緒 Numba 做 greedy discard，保留穩定排序、乘法與加總順序。

暖機後同 process 交錯三次，兩個 threading workers、12 chunks、native threads=1，S1 的 3 flux × 2,001 點完整 acquire 牆鐘中位數，舊表／無表／新表分別 5.617／4.312／1.503 秒。S3 的 201 點分別是 4.088／2.742／2.588 秒，收益較小。五組實際 model/input 的完整 candidate、retained arrays 和 discarded bound 逐位元相等；報告沒有逐 Run 的 foreign fraction，也不是獨立 process 的吞吐驗收。新表在小群也勝過無表，不用 row-count 門檻掩蓋舊建表成本。

前綴要完全相同且非空才演化一次代表，不能只比末態或終點的 flux level。身分包含時間、port、carrier、gain、phase、envelope 和連續 flux 的插值邊界。B2、input contraction、free baseline 及演化共用這份實算 density，只在當次 evolve 內存活。對有 coherence 的輸入，成對剪小 driven-path 上界的共軛 modes，最多用 `budget/16`，再從 path pruning 的 `budget/8` 扣掉已花額。Free evolution 不剪 modes；對角輸入不做這層剪枝。

Driven-prefix 實作 `979541911` 的單核、同 process 交錯、空 prepare cache 比較中，201 個 probe 共用 pre-pulse 的耗時 8.257 → 0.384 秒，低頻 π pulse 後掃 probe 為 3.219 → 0.522 秒。S7 echo 約 0.432 → 0.433 秒，沒有可辨收益。三者都不是包含 program planning 與 ADC 的完整 acquire。

<a id="不同輸入不要硬套-shared-contraction"></a>

## 入口態不共用時，先比 period

在 `16b1dde43`，R37 用兩個 1 µs Gaussian ramp 夾 50 ns plateau，以 201 個 carrier 掃共振附近；每個 ramp 留下不同 density，不能共用 plateau input table，201 個實際 plateau 輸入各有 256 個 modes，全非零，不能靠稀疏的 input modes 加速。F15wide 用 10 ns ramps、80 ns plateau，掃 50–7,000 MHz。改 period-first 後，兩 worker 的完整 acquire 各從 37.525 → 4.252 秒、29.013 → 3.204 秒。每格一次，獨立 process 交錯場景和版本，target 完整暖機後清 prepare cache，不是多次中位數。21 點共振附近 strict 對照的 population 誤差低於 `3.3e-11`，peak 不移格。

<a id="被否決的選項與理由"></a>

同基準的 R37 sparse scan 跳過零 coupling，二階候選降至 5,630,400 個，但含 input capture 的完整兩 worker acquire 只從 32.728 → 28.606 秒，每版一次、完整暖機後清 cache。Density 和 retained paths 逐 byte 相同，仍得逐列重建大量 paths，故沒有入庫。Period apply 的成本仍隨 duration 增加；約 15 µs 交叉是外推，後來 `≤10 µs` 的偏好不表示量到精確交叉點。[Constant period 的研究](2026-10-18-constant-period-builders.md)另外比較 builder，並非本篇 15 µs 外推的收據。成本交叉只驗到所測短 plateau，不能據此刪掉所有未知輸入、任意 duration 或模型的 ordinary Dyson。

## 正式驗收與研究不能互代

`c0a3077c0` 的早期正式驗收九組 accuracy 都通過 `1e-2`；8 workers 下，301 × 2,001 和 301 × 4,002 的 acquire 牆鐘為 1,023.359 和 1,598.832 秒，Python self CPU 比為 1.2581。不能用它除以後來兩 worker 的研究數字算加速，也不能代替新模型的功能驗收。原始診斷、正式驗收和各原型的報告未入庫，本篇沒有重跑。
