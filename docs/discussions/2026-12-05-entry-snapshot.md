---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../../tests/gui-validation.md#實驗定義的快照比較
  - ../../tests/gui-validation.md#實驗定義
  - ../../tools/snapshots.md#entry-快照
  - ../../tools/entry_snapshot.py
  - 2026-11-16-probe-snapshots.md
  - 2026-11-23-curated-wall-time-scenes.md
basis:
  repo_commit: 93048acfd4a393abdddf05f8c1e5e8bdbc7023cc
  external_sources: none
---

# 實驗定義的快照比較

## 結論

2026-12-05，使用者選擇只比較 base 和 candidate 的表單快照，不在 pytest 寫死實驗的預期值，也不把快照當成標準答案入庫。第一期看各入口的 Form 欄位樹、preview 和 cfg，不進 gate。實作者逐條判斷差異是否預期，land review 對目標分支再比一次。現行驗收範圍見 [實驗定義的快照比較](../../tests/gui-validation.md#實驗定義的快照比較)，操作見 [Entry 快照](../../tools/snapshots.md#entry-快照)。

使用者當時只同意先做第一期。第二期的編譯程式與包絡可以再議，未排程；第三期的模擬 Run、寫回提案與分析摘要也未排。

使用者 2026-12-24 裁定不做脈衝比較工具，也就是上述第二期，因為改共用程式的人不該需要懂個別實驗。

## 為什麼比較兩次輸出

使用者不想每改一個實驗預設值就得改測試，但實作者需要看得出改壞了什麼。當時離線 probe 驗 Run、存檔和分析，沒有共用工具驗表單。CZ gate task 落地於 main `53feb4a23`，四條 lane 各自寫表單檢查，只驗到作者想到的部分。六個入口把原本隱藏的兩線載波欄位重新顯示，直到 land review 讀碼才發現。全量快照也會列出沒直接改到的入口。工具只列差異，好壞仍由人判讀。

只補文件與腳本範例，各 lane 還是要重寫。改成由作者手選 form、writeback 或 compile 階段，同樣會漏掉沒想到的入口，且表單、寫回階段的模組定位當時未定。把快照入庫當答案，每改預設值就得重拍；改成 pytest 的獨立標記也會寫死預期，平時不跑還會過時。

## 怎麼拍到引用欄位和 JPA

帶 library 引用的 module 欄位沒有可由 `describe()` 直接取得的子欄位。若只拍預設表單，就會漏掉載波欄位這類回歸。實作者增加引用展開的快照，見 [Entry 快照](../../tools/snapshots.md#entry-快照)的 `[inline]` 標記。

快照沿用牆鐘工具自持的 FTF fixture、工作點和開表流程。第一次全量擷取有六個 JPA 入口因缺 `$jpa` 開不了表。[實驗 Run 牆鐘](../../tools/simulation-run.md#實驗-run-牆鐘)只為手選的計時場景備料，不量 JPA；FTF 也沒有 JPA 模型。使用者選擇在共用 fixture 補合成 JPA 元件和 `$jpa`，只為了能開表，不改牆鐘場景。另持一套 fixture 得維護兩份資料，也破壞共用開表流程；不補則只能人工查 JPA 表單。能開表不代表日後可以拍編譯或 Run 快照。

## 當時怎麼驗證

- 在 `b060b060f` 全量擷取兩次，每輪約 37.7 s，互比無差異。116 個 adapter 有 110 個開表，其中 34 個回傳 FormErrors；未開表的全是 JPA。用同版對照只撤回 `01e01aae3` 的隱藏載波修正，compare 只報 12 條 `hidden` 差異，恰為六個入口各兩條。
- 在 `2ffb7c7cb` 補 JPA 後，全量擷取兩次，整條 `uv run` 每輪約 39 s，互比無差異。116 個皆開表，仍有 34 個回傳 FormErrors。和補之前的 fixture 比，只有六個 JPA 入口由開表失敗變成開表。

原始擷取輸出、比較結果與收據留在未入庫的 task 工作檔。落地版本見 `93048acfd`。
