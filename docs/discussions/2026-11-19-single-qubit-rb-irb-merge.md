---
date: 2026-11-19
status: active
superseded_by: null
related:
  - 2026-11-15-two-qubit-rb-simultaneous-gates.md
basis:
  repo:
    main: 8f754f26619957c2ecf8fdf5a49757d4c4d30caf
---

# 單 qubit RB 與 IRB 合併成 twotone/rb

## 結論

使用者 2026-11-19 選定以 IRB 為基礎合併單 qubit RB。當時 `twotone/rb` 的 `target_gate=None` 只跑 reference；指定 gate 則以同一組 seeds 跑 reference 和 interleaved。舊 key `twotone/irb` 移除，不留 alias；舊檔原樣保留，不讀入或轉換。

翌日的[取數歸約裁定](2026-11-20-rb-round-reduction-and-fit-quality.md)取代下文的 round 軸和輪流先跑的 arm：取數端平均已完成 rounds，結果只留 `(seed, arm, depth)`，當時也不接納舊的帶 round 軸檔案。IRB 的 fitting 和 bootstrap 併進 [`analysis.fitting.rb`](../../lib/zcu_tools/analysis/fitting/rb.py)，package 匯出名稱不變。

## 為什麼不固定跑兩臂

原來 RB 與 IRB 共用序列產生器。RB 每 seed 編一支，在硬體掃 depth 和 reps、程式內平均 rounds；IRB 在 host 逐 pass 跑配對兩臂，用 `signals(round, seed, arm, depth)`，另提供 seed bootstrap CI。維持兩個實驗會留兩份大致重複的實作；照 `two_qubit/rb` 永遠跑兩臂又會讓單量 reference 時間加倍。因此用一個可為空的 gate，實作沿用 IRB 原欄名 `target_gate`，型別改成 `TargetGate | None`，不是沿用草案名稱 `interleave`。

當時保存的 `signals` 用 `(round, seed, arm, depth)`。Arm 座標沿用 `two_qubit/rb`：0 為 reference，1 為 interleaved；只量 reference 時 arm 長度為 1。每個 seed、arm 編譯並快取一支程式，depth 與 reps 在硬體掃，兩臂時 host 每輪交替先跑者以平衡漂移。依當時的強型別規則，reference-only 回具名 `RBAnalysis`，含 reference 衰減、每 Clifford error 與 seed bootstrap CI，不以 NaN 或預設值填 IRB 欄位；兩臂仍回原 `IRBAnalysis`。

使用者同日已裁定實驗改名不留舊 key alias、舊 Run 只留原檔。舊 `twotone/ge/rb` 是 `signals2D(seed, depth)`，另有 `twotone/ge/irb` 舊檔。單臂舊格式沒有 round、arm 軸；加轉換就是相容邏輯，因此連兩個離線遷移宣告也移除。

## 當時未決與依據

使用者也希望 two-qubit RB 用硬體掃 depth；第 k 個 CZ 的任意角 local-Z 修正會累積不同相位，需執行期讀相位的機制，當時方案尚待裁定。使用者管理的量測知識庫仍引用 `twotone/irb`，是否更新由使用者決定。合併程式見 `8f754f266`，合併前的 `twotone/rb`、`twotone/irb` core 可查 `f5e742a26`；命名工作檔未入庫。
