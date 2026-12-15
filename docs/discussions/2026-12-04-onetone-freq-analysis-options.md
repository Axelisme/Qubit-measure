---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/onetone/README.md
  - ../adr/0069-experiment-core-and-frontends.md
basis:
  repo_commit: 74e641e267570c923fc0b39eebc099a1c1af3674
  external_sources: none
---

# One-tone 頻譜擁有自己的分析選項

## 結論

2026-12-04，使用者裁定 `onetone/freq` 的 Python 入口只接受實驗自己的 `FreqExp.Options`，不再繼承或接受共用擬合器的 `ResonanceOptions`。共用的 One pole 擬合沒有改。

## 為什麼不兼收兩種型別

在只有 One pole 時，實驗與擬合器恰好需要同一組模型、背景和 delay 設定，呼叫者可把擬合器的選項直接交給實驗。[加入 Two poles](2026-12-04-onetone-two-pole-analysis.md)後，pole 數是這個實驗自己的分析選擇；`ResonanceOptions` 無法表示它。若延續原先直接傳共用型別的寫法，呼叫只能走 One pole。

兼收兩種型別能讓舊 notebook 不必修改，卻會留下只為舊寫法服務的分流。使用者認為最初共用只是需求恰好相同，需求分開後就該拆開。選定的寫法由實驗接收自己的選項，需要 One pole 時，再把擬合設定交給原來的數值工具。這沿用 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#核心與前端)〈核心與前端〉的實驗選項分工。

## 依據

這次裁定只收窄 `onetone/freq` 的 Python 輸入，不改共用型別、GUI 或寫回，也沒有留下待議的相容路徑。原始問答未入庫。[One-tone Python 分析選項](../../zcu_lab/v2/onetone/README.md#freq-的-python-分析選項)列出了可用的呼叫並指向型別驗證的契約。
