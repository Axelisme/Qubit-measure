---
date: 2026-11-23
status: active
superseded_by: null
related:
  - 2026-11-22-ge-diagnostic-layout.md
  - 2026-11-22-ge-post-preparation-majority.md
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../adr/0072-module-boundaries.md
  - ../../zcu_lab/v2/figure-style.md
basis:
  repo_commit: 3ab0bd596a885fc335eacee5f887ad6a3630c87c
  external_sources: none
---

# Mux GE Fit 用準備色，圖例標出 probe 來源

## 結論

2026-11-23，designer 依 11-21 的授權代裁讓 Mux Analyze Fit 與 Diagnostic 一樣按擬合用的準備順序上色，並在 Fit 圖例標出兩組的 probe 來源。使用者同日覆核 Analyze 用準備色，另定 [Post 用分類色](2026-11-23-ge-post-classified-color.md)。Live 仍用量測列的顏色。

## 為什麼圖例要同時寫準備與 probe

Live 只知道存下來的列是 probe off 或 on，分別畫藍、紅。Analyze 才讀 **Initial State** 並將原始列對應到 g／e 準備。選 `excited` 時，probe off 算 e 準備，舊 Fit 卻沿用 Live 的藍，Diagnostic 與[當時分格、只用準備色的 Post](2026-11-22-ge-post-preparation-majority.md#後記2026-11-23)都按 e 準備畫紅。顏色身分變了，IQ 座標和資料沒變。沿用 off／on 色雖好從 Live 追 Fit，同一組點在後面的分析圖卻會換色。

只標 g prep／e prep 可統一分析色義，仍得回設定或 guide 追原始列。Fit 已取得對應，直接寫在兩個色項：`excited` 時是 `g prep (probe on)`、`e prep (probe off)`，`ground` 時對應反過來。準備標籤描述整批如何準備，不是各發的真實態或分類。先前改 Post 時保留舊 Fit，不構成 Fit 必須用取數色的先例。

## 分工與驗收

Fit 沿用[診斷圖的 γ=6 銳化混色](2026-11-22-ge-diagnostic-layout.md#後記2026-11-23)。成功圖仍標 threshold 和中心，有密度底圖的失敗圖仍說明原因。Mux core 組圖例，不把實驗語彙塞進共用 renderer；不改擬合、座標、圖名、持久化或寫回。見 [ADR-0072 的接線分工](../adr/0072-module-boundaries.md#實驗計算與-gui-接線)和 [ADR-0092 的呈現規範](../adr/0092-experiment-figure-presentation.md#呈現規範)。

較長圖例要在 12×9 in 存檔圖驗證不蓋資料；窄磚驗等比嵌入，不能代驗原生字級。當時未走查桌面。原始調查、挑戰與裁決未入庫，現行操作見 [Mux GE 的 Fit 和 Live 讀法](../../zcu_lab/v2/mux/singleshot_ge/guide.md#read-the-figures)。
