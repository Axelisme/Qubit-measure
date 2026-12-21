---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-21-simulator-core-time.md
  - 2026-11-22-simulator-speed-first-verification.md
  - 2026-11-23-curated-wall-time-scenes.md
  - 2026-11-23-scan-defaults-min-31-odd.md
  - ../../tools/README.md
basis:
  repo_commit: 975404359819728b68c6d01185dbd0f10c3d7b59
  external_sources: none
---

# 模擬器速度改按每格點

## 結論

2026-11-23，使用者把有掃描軸和逐次評估型實驗的速度目標改為平均每點不超過 0.1 秒。只取 shots 而沒有掃描軸的實驗仍以整次核心耗時不超過 180 秒為目標。使用者也接受為省量測時間縮減場景，再把實測和外推分開報。[ADR-0096〈模擬器速度目標〉](../adr/0096-simulation-validation.md#模擬器速度目標)說明現行判定與外推條件。

## 為什麼改分母

[定下核心四項計時的前次裁定](2026-11-21-simulator-core-time.md)從完整 Run 讀模擬核心耗時，用整次 180 秒判定。加密掃描或加大兩個軸會增加工作量，使用者指出不能用同一個總秒數衡量速度。使用者同意以 Result 各掃描軸長的乘積作格點數，不乘 rounds；逐次評估每次算一點。Designer 在量表把後一項落為只計有 acquire 的評估，例如 `cz_optimize` 因峰值檢查拒幅或還未走到的候選另報，不算已執行的點。使用者要求用每軸至少 31 點攤平固定成本；這裡沿用[等距掃描初值裁定](2026-11-23-scan-defaults-min-31-odd.md)，沒有替離散掃描強加 31 點。

只改文件、由讀者自行找軸長和除算也可省工具改動。但工具已持有各次 acquire 的核心耗時，使用者接受讓報表一起列點數、平均與判定。沒有格點可除的 shots 仍保留原單位。

## 縮減場景能證明什麼

全量 Run 可直接量到固定成本與逐點成本；線性外推也會把縮減 Run 裡的固定成本按比例放大。使用者仍接受先固定縮減輸入以節省時間。在[維護者手選場景的做法](2026-11-23-curated-wall-time-scenes.md)之上，designer 另要求計畫外推時在 manifest 明列縮減的 Form path 和完整軸長或 rounds；工具不從現行 Form 推導完整輸入。報表分開寫已跑完的縮減實測與按外層軸長或 rounds 比例估出的完整場景值。缺完整核心就不外推。逾時前綴不是事前選定的縮減輸入，仍只提供下限。本文沒有記外推偏差門檻，也沒有記兩欄判定不同時的驗收規則，或 0.1 秒和 31 點的數值校準結果。

當時沒有重跑正式全表，不能把舊 180 秒表換成新門檻的驗收結果。核心仍從完整 Run 的四項計時取得，[時間優先與精度底線](2026-11-22-simulator-speed-first-verification.md)和[成對 kernel 計時](../../tools/simulation-benchmark.md#paired-engine-benchmark)沒有改動。如何選景、計點、讀實測與估值，見[牆鐘工具〈實驗 Run 牆鐘〉的分母說明和外推範例](../../tools/simulation-run.md#實驗-run-牆鐘)。原始對話未入庫。
