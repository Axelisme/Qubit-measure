---
date: 2026-10-30
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-29-heralding-post-selection.md
  - docs/discussions/2026-11-02-herald-transfer-matrix.md
basis:
  - "repo@97cc8b441"
  - "取數 processor 的巢狀軸設計是 2026-10-30 的使用者裁決，記在未入庫的工作檔；本文需要的內容寫在「取數機制」一節"
  - "沒有外部來源；推導只用兩態高斯混合模型"
---

# Readout 優化：用兩次讀出分開估 SNR、QND 與 π 失效

## 結論

2026-10-30 的設計將單 qubit 讀出優化拆成分離度、狀態保持和中間 π 的失效等指標。分析只用雙讀出的 IQ 矩，不用 classifier。每組讀出設定都量八個分支；使用者不採用預設關閉中間 π 與 R1 關閉分支的做法，因為量測誘發的高能階 leakage 是 QND 評估的重要線索。先畫分離保真度與 QND 的 Pareto 前緣，由人選設定。

## 為什麼不直接看相關係數

使用者想知道沒有分類參數時，兩次讀出的 IQ 交叉項能否用來優化讀出。只看相關係數 ρ 不能分辨三件事：團分得不清、量測改變了態，或 qubit 幾乎都在 g。兩態模型中，若兩次讀出沿分離方向的總變異相近，有 ρ ≈ S·v/(v + σ²)，其中 S 是 R1 和等待後還剩的對比比例，v 隨兩態的混合比例變化，σ 是單團每軸的標準差。即使 S 很好，熱激發布居接近零時 v 還是很小。

## 八個分支的用處

每發依序製備 I 或 π、安排第一次讀出 R1、等待 τ、施加中間 I 或 π、再讀 R2。製備、中間 pulse、R1 開關各有兩種，固定全量。選擇讓 R1 和 R2 用同組參數一起掃，不把 R2 固定成參考讀出。固定 R2 會需要兩組不同的 Mux 設定，[當時的 Mux 不支援](2026-10-29-heralding-post-selection.md#未量的成本與物理限制)；共用參數也讓兩次讀出在模型中使用同一組中心和寬度。

## 取數機制

2026-10-30 的使用者裁定將取數 processor 改為巢狀讀出軸。八分支功率掃描要等新框架完成後再做。下文的 81 格是本文為了取得同次讀出的二次矩而提出的配置。舊的 `acquire_processed` 每個 ADC 各有 processor，回傳逐 shot 值，由框架對 reps 取平均。新案用一個 processor 同看所有 ADC，逐點累加各 shot 的特徵外積。框架只跨 rounds 加總，原樣存 Result。分類向量用 one-hot，不分類原先用 (1, I, Q)。兩個一階向量給 3×3 個數，缺 I₁²、I₁Q₁、Q₂² 等同一次讀出的二次矩，因此不能算變異數與 ρ。這個 81 格提案把兩個讀出各列兩次，得到 3⁴ = 81 個總和；四軸皆取常數項的位置是 shot 數，恰有兩軸不取常數項的位置就是二次矩。

## 怎麼從矩取出指標

模型假設 g/e 各是一團等寬、等向的高斯，製備 π 完美。p 是製備前的 e 布居，Δ 是兩團中心距離。以下由平均差的長度反解 p 時取 p < ½ 的分支；否則必須另辨認哪個中心屬於 g。x 表示 IQ 投影到分離軸後的值，μ_g 是 g 中心在該軸上的位置。

| 要量的東西 | 用哪些資料 |
| --- | --- |
| 分離度與熱布居 | R1 的平均 IQ 從 I 製備指向 π 製備，定出分離軸 û；p = ½ 時兩均值重合，不能用來定軸。當 p < ½ 時，差的長度 m₁ = Δ(1−2p)。垂直 û 的變異數是 σ²；沿 û 的變異數扣掉 σ² 得 v = Δ²p(1−p)。交換 p 和 1−p 不改變 v，兩種製備的 v 相同。所以 Δ² = m₁² + 4v，p = (1−m₁/Δ)/2。 |
| SNR 與分離上限保真度 | SNR = Δ/σ；在兩團中點分類時，每態的誤判率都是 ½ erfc(SNR/(2√2))，故 F_sep = 1−½ erfc(SNR/(2√2))。不含製備錯誤或讀出窗內衰減。 |
| 狀態保持與 QND | 用 R1 開、中間 I 的分支。R2 的兩製備平均差投影到 û 得 m₂；S = m₂/m₁ = 1−ε↑−ε↓，Q = (1+S)/2。ε↑ 是 g→e，ε↓ 是 e→g。令 P₂ = (x̄₂−μ_g)/Δ，μ_g = x̄₁(I)−Δp，則 ε↑−ε↓ = P₂(I) + P₂(π)−1。 |
| 模型檢查 | 同一製備內，R1／R2 在 û 上的共變異除以 v 也應等於 S。兩法不合會提示窗內衰減造成的非高斯分布或 leakage，不能由差值反推修正。 |
| 隔開等待中的 T1 | T1 衰減涵蓋 R1 窗口加 τ。R1 關的分支在同樣長度內只量 T1 的影響，S_off = m₂(R1 關)/m₁(R1 開)。S_on 是 R1 開時的 S；S_on/S_off 近似量測本身的作用，前提是量測翻轉與 T1 衰減可乘開。現行的 R1 計時見 [Power guide 的 Post-delay](../../zcu_lab/v2/twotone/ro_optimize/power/guide.md#sequence-and-key-settings)。 |
| 中間 π 的失效 | 兩態完美 π 只讓對比和跨讀出共變異反號，不給新的翻轉率。若比例 f 的 shot 不翻轉，則中間 π 的保持 S_mid = −(1−2f)S，故 f = (S+S_mid)/(2S)。以 f(R1 開) − f(R1 關) 估量測額外造成的失效。 |

若 R1 讓布居漏到 f 或更高能階，ge π 動不了那部分。失效比例 f 也可能來自殘留光子造成 AC Stark shift，使 ge π 打不準。掃 τ 可以看 f 何時到平台，據此選讀出後再打 pulse 的等待，包括 herald 後的等待。當時未驗證衰減部分是否來自光子、平台是否來自 leakage，也未定 τ 固定或掃描。

先不設定 Q 門檻再最大化 F_sep，也不乘成 F_sep × Q。是否自動選點等看過實際的 Pareto 前緣再談。若相位雜訊或放大器壓縮使雜訊不等向，σ 的估法失效。窗內衰減使團形非高斯時，Δ、σ 只能看作等效值。若 leakage 另成一團，兩態的 Δ² 公式也不成立。三類分類、三成分模型、Mux 版和雙 qubit 串擾指標都還沒討論。

## 後記（2026-11-01）

`twotone/ro_optimize/power` 實作了八分支 gain sweep，分析呼叫 `zcu_tools.analysis.readout_metrics.readout_metrics`。按[當日的 81 格 native 格式](../storage-format-history/2026-11-01-readout-power-qnd.md)存 paired moments，Pareto 圖比較 F_sep 與 QND-on，不自動選 gain。當日也改用同 qubit cfg 的零增益 pulse 實作製備 I 與中間 I，兩種 π 則使用 cfg 的增益，讓原生編譯器決定時槽，不用 `nominal_duration` 手算等待。八個分支的 reset、製備、R1、等待、中間 pulse 與 R2 的位置逐一對齊。R1 off 仍有零增益 generator 時槽與 ADC trigger，R2 用共用的掃描 gain。2026-11-03 的 `90b7c640a` 把 Power 改為每分支 6×6 格。[後續裁定的二階特徵](2026-11-02-herald-transfer-matrix.md#從早晚讀出反解操作)解釋如何去掉重複分量；[現行 `readout_metrics` 的指標入口](../../lib/zcu_tools/analysis/README.md#readout-qnd-指標)用新版形狀。11-01 的格式歷程只記當日的檔案，不能用來判定 81 格檔能否由新版載入。[Power guide](../../zcu_lab/v2/twotone/ro_optimize/power/guide.md)可查現行設定與判讀方式。這是當日實作紀錄，不是已合併或已上機的證明。

## 依據

取數提案以 repo@97cc8b441 的 `acquire_processed` 與同 commit 的 `lib/zcu_tools/program/herald.py` 為起點。後者只讀單 ADC 一次，且只保留判為 g 的 shot，該路徑已移除。[前一天的後選討論](2026-10-29-heralding-post-selection.md)記錄為何用 host 處理 shot 而不限於平均。QICK 0.2.436 的 `qick_asm.py` 在 host 用 float64 對逐發 int64 積分取 round 平均，再平均各輪，提案的跨輪加總誤差與之同量級。指標推導只用本文的兩態高斯模型。
