---
date: 2026-11-24
status: active
superseded_by: null
related:
  - 2026-11-22-adc-raw-plan-acquire-owner.md
  - 2026-11-22-simulator-speed-first-verification.md
basis:
  repo: 4a1d3228d0d875f70999254d87fc674a5d227ecd
  external: null
---

# ADC raw 停線只放行一次 flat 跳轉試驗

## 結論

2026-11-24，使用者夜間授權 designer 代裁方向、自行決定落地、直接做有利的優化，不必等覆核。Designer 據此放行一次試驗：ADC 以超過兩個狀態生成 integrated raw 時，若不回傳 trace、所有載波都是 flat，且實際發生狀態跳轉，就只算來源與目的兩態的基線場。公式、載波疊加順序及腔記憶更新不變。放行時仍待覆核，這次試驗本身不重開其他 raw kernel 或統計量直算。試驗通過後，使用者同日追認，另撤回一般停線。

## 為什麼只試兩態

11-22，designer 暫停 raw 內優化；使用者選擇在當批驗證直接取統計量。後來精確四階矩超過核准的成本而停。[速度優先與驗證成本](2026-11-22-simulator-speed-first-verification.md)是一般取捨，不是這兩項停線的原裁定。`chain_freq` 與 `chain_power` 的 telemetry 顯示 raw materialize 仍是最大分項。兩場的 profile 定位到跳轉時的 baseline 求值：各次跳轉會解所有狀態，腔記憶更新卻只讀兩態。調查沒有找到 ADC 以外能去掉同一重工的地方。

維持停線不用改程式，但不減少等待。窄範圍試驗沿用原公式，不複製公式、不加快取。相比之下，先算 CDF 再選門檻可能省逐 shot 累積，卻會碰到 raw 與 trace 共用的狀態取樣，需另驗 draw 順序與稀疏列的準備成本；這次不做第二輪。同日另外採用的 [projective chain CDF 重用](../simulator-attempts/2026-11-24-adc-chain-cdf-reuse.md)不是這條 raw 基線捷徑。讓只要 sums 的 caller 直接取統計量會改 Program 與環境交接，而仍需支援讀取單發 IQ 的 caller，當時也沒有更快的精確算法。只保留逐事件邊際的 compact 不能代替逐發配對。

## 採用門檻與結果

先對同一 sampling identity 逐值驗證 raw int64，再比較兩場完整 Run。每一場都須 core 至少快 5%、materialize 同向下降、shot count 不變、Result 與 shot moments 的最大絕對差不超過 `1e-2`。任一場不等價、不可比或省時不足就捨棄，不留旗標或備選 kernel。5% 只用於這次裁決。

[完整 Run 分項耗時與 ADC 接縫驗證摘要](../simulator-attempts/2026-11-24-adc-flat-jump-baselines.md)記錄了 `addd6c8fb` → `5e43af2c7`：同離線 fixture、seed 123、同 CPU slot、單 worker、各冷快取，每場每側一次完整 11 格 Run。`chain_freq` 與 `chain_power` 的 core 各減少 18.36% 與 18.39%，Result 和 shot moments 最大絕對差為零。用同一對改前、改後版本比較合成的多態雙載波跳轉。同一 sampling identity 的 256 個 int64 逐值相同。兩場仍以 materialize 為主，core 約 5 s／格，高於 0.1 s／格的目標；沒有量其他 caller。

## 裁決範圍

[ADR-0078〈ADC raw plan 的 owner 與壽命〉](../adr/0078-evolution-module-boundary.md)與 [raw plan 接入討論](2026-11-22-adc-raw-plan-acquire-owner.md)的 plan 壽命、RNG、Stop 和發佈不變。[ADC 的 projected prefix 重用](../../lib/zcu_tools/simulate/adc/README.md#integrated-raw-shots)是保留物理模型的技術先例，省的是 ADC 採樣點間的傳播，並未授權越過停線。審查要求寫全 raw 條件，在公開接縫核對 trace 和逐窗取樣仍走原路，因為兩者同樣依賴跳時腔記憶。

## 後記

使用者在 2026-11-24 說明，只有可維護性與執行效率是要求；當時的暫停不拘束後續優化。同日撤回原停線，raw 內優化與統計量直算都回到一般優化流程，依量到的收益決定是否採用。原調查與計時工作檔未入庫。
