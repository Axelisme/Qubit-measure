---
date: 2026-10-17
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-18-dyson-input-reuse.md
  - docs/discussions/2026-10-18-shaped-period-and-gates.md
  - docs/discussions/2026-10-18-two-tone-floquet.md
  - docs/discussions/2026-10-16-ftf-simulation-speedup.md
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo@11f28b048：FTF 分段引擎落地（含 Dyson 門檻）"
  - "repo@f8193252c：模擬加速的設計決策寫入 ADR draft 與 README"
  - "repo@6848f3217：撰寫時的 main HEAD"
---

# FTF 的 Dyson 分類成本與事後檢查

## 結論

2026-10-17，使用者要求分類保持輕量，不先跑 kernel 的主要數值工作，因為分類完才能開始批次運算；同一段不該演化兩次。使用者選擇 Dyson apply 後若偏差超標，只記錄與警告，不重算。分類先用便宜指標避開可能超標的段，也可評估別的算法。當時事後檢查與分類指標的完整規格尚在交使用者確認。隔日[解析 B2 與共用輸入](2026-10-18-dyson-input-reuse.md)接替原先只用 `r`、`r₂` 的分類提案，並非改為超標重試。

## 為什麼原有門檻不夠

落地審查的共振反例，gain 0.04、τ = 1 ns，三個固定 Dyson 門檻都過，但一段 coherence 誤差 `1.32e-3` 超過每段 `1e-3` 預算。嚴格餘項上界 `exp(a)·a³/6` 不看 detuning：遠離共振的一點實際差 `9.7e-6`，它卻報 `2.9e6`，把所有 twotone 點推到 T6，慢 119 倍。單把 `|Δp|` 壓到 `min(0.02, (1.5·budget)^(2/3))`，twotone 幾乎不受影響（+0.45%），但 3,456 列還有 51 列超預算，最高 `4.5e-3`。Population 轉移小，不表示 coherence 準確；直接容許這些固定誤差也不能跟著預算收緊。

當時在 `11f28b048` 落地的門檻再加 `r ≤ min(0.1, 0.25·budget^(1/3))`。依合成掃描，誤差與 `r³` 成正比，係數取 0.25 而非貼線的 0.3，有約 1.7 倍餘裕；試過的三條路徑在預算內，twotone 一個 flux 慢 9.9%。式中的 1.5 與 0.25 由合成模型掃描校準，不是對任意多能階的嚴格證明。原始掃描未入庫；本文沒有記每輪 prototype 的 commit 或完整輸入。

## 為什麼把 `|Δp|` 移到 apply 後

301 flux × 2,001 freq 的完整 acquire 在早期 `c0a3077c0` 驗收約 1,023 秒，其中分類約 371 秒，由 caller thread 單執行緒執行。樣本中約 94% 在 Dyson guard 的 Numba `_evaluate_batch`、約 2.2% 持有 GIL。四 thread 分類快 2.49 倍且結果逐位元相同，完整 acquire 約快 1.28 倍；即使拿掉全部 Python 也估只快 1.06 倍，故不重寫成 Rust。Pool 每次起約 10 µs，外推 301 次僅約 3 ms；使用者接受每次 evolve 開關，不跨 acquire 保留，免了另外管理關閉。

一開始估重用 Dyson 指數整體只多約 3% 收益而否決，卻只算到 guard。使用者指出重複後重新評估，guard 和 apply 呼叫同一個函式，對同批 Dyson 段重做同一個 path 評估。將 `|Δp|` 改為由演化後 density 計算的 prototype，分類只剩 `r`、`r₂`，分類快 21 倍，一個 flux 的完整 acquire 快 1.55 倍。這是不同範圍的診斷，不是全表重測，也不是精度保證。

當場改 RWA／T6 重算需 chunk 內 fallback、lazy prepare 與跨 chunk 去重；完全刪掉 `|Δp|` 又失去觀察。因此超標仍採原結果，留下 diagnostics 並在該 acquire 發一次警告。分類指標拒絕則尚未做該段的 Dyson apply，原案先走 RWA → T6。若產生大量新 T6 key，下一個候選是共振小 block 在 rotating frame 的精確解，再加微擾。分類指標的保守度及拒絕量原待試作，前面已有 flux 段時需用任意輸入上界。剪 path、重用指數、蒙地卡羅評估則是當時另查的 apply 優化。

## 隔日接替和限制

[Dyson 輸入共用](2026-10-18-dyson-input-reuse.md)記下不演化 density 的 B2、實際共用前綴的輸出與 contracted paths，並對入口態不共用的短 plateau 比較 Dyson 與 period 的成本。上述 371 秒、待確認規格及 RWA → T6 只是前一天的狀態，不可當 `f152eff67` 或現行路由。當時打算讓 Evolution README 的 Dispatch、Accuracy 對應事後檢查；查現行 [Dyson 門檻](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)與[警告契約](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)，分別看何時選用和執行後怎麼報。

輕量分類不表示各 family 都不准把已建的中間數值資料交給 apply。[Shaped preparation](2026-10-18-shaped-period-and-gates.md)和 [two-tone Floquet](2026-10-18-two-tone-floquet.md)說明各自 guard 需要什麼、為何重用 payload，且依自己的校準與限制，不借 Dyson 門檻聲稱更強的保證。

## 依據

分類成本取自當時的驗收與分類試作。精度反例和門檻比較取自審查掃描。這些原始報告未入庫。
