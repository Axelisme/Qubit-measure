---
date: 2026-12-05
status: active
superseded_by: null
related:
  - ../../tests/README.md#實驗定義的快照比較
  - ../../tests/README.md#實驗定義
  - ../../tools/README.md#entry-快照
  - ../../tools/entry_snapshot.py
  - 2026-11-16-probe-snapshots.md
  - 2026-11-23-curated-wall-time-scenes.md
basis:
  repo_commit: 93048acfd4a393abdddf05f8c1e5e8bdbc7023cc
  external_sources: none
---

# 實驗定義的快照比較

## 結論

2026-12-05，使用者採用「只跟 base 比」。實驗定義改動不寫 pytest 預期值。`tools/entry_snapshot.py` 在 base 與 candidate 各擷取每個已註冊入口的 Form 欄位樹、preview 與 cfg，再逐欄位比較。實作者逐條標記預期或非預期，land review 對 target branch 再比一次。快照不入庫，也不進 `tools/gate.py`。

第一期只做表單。第二期（編譯出的程式與包絡）待議，第三期（模擬 Run、寫回提案、分析摘要）未排。規則見 [tests README](../../tests/README.md#實驗定義的快照比較)，用法見 [tools README](../../tools/README.md#entry-快照)。

## 問題

`zcu_lab/` 的實驗定義常改，使用者不讓它們進常駐 pytest：「我只是不想要让频繁改动的实验被 Py test 给影响，不然我每次改实验改一些预设值，Py test 都会。报错很讨厌……那代价就是实作者很难知道他实做的东西好不好。」

當時的離線 probe 只涵蓋 run、save、analysis 三個階段，沒有工具檢查表單呈現。CZ gate task（落地於 main `53feb4a23`）的四條 lane 各自手寫表單檢查腳本，每份只驗作者想到的項目。六個入口重新顯示原本隱藏的兩線載波欄位，直到 land review 讀碼才發現。

## 考慮過的選項與比較

- **跟 base 比（採用）。** 比較對象是同一工具在改動前後兩次執行的輸出。Git 不存預期值，改預設值不必改測試。每次擷取全部入口，沒想到會受影響的入口也會出現。代價是每條差異要人判讀。使用者回覆「好，那先是第一期，然后第二期可以考虑。」
- **欄位涵蓋。** 持有 library 引用的 module 欄位在 `describe()` 沒有子欄位，只記預設表單看不到載波欄位這類回歸。實作時改為記完預設表單後，經公開 Form 路徑把引用逐層轉成 inline，另記展開出的子樹。比較輸出以 `[inline]` 標出這些行。
- **Fixture。** 沿用牆鐘工具自持的 FTF fixture 與工作點，兩個工具共用開表流程。第一次全量擷取時，6 個 JPA 入口因 fixture 沒有 `$jpa` 無法開表。牆鐘 fixture 只為[手選的 Run 計時場景](2026-11-23-curated-wall-time-scenes.md)準備，FTF 也沒有 JPA 模型。比較三個做法後，使用者回覆「A」：在共用 fixture 加一個合成 JPA 元件與 `$jpa` 別名。牆鐘的場景清單不變，仍不量 JPA。

## 被否決的選項與理由

- 依改動選 probe 階段（form、writeback、compile stage）：覆蓋由作者決定，抓不到沒想到的入口；表單與寫回階段的模組定位也未定。
- 只補文件與範例腳本：各 lane 仍各寫一份。
- 把快照存進 git 當標準答案：每改一次預設值就要重新生成。
- 實驗測試放進 pytest 的獨立標記：仍寫死預期值，平時不跑就會過時。
- 快照工具另持一份含 JPA 的 fixture：兩份資料分開維護，也違背共用開表流程。
- 不補 JPA：JPA 表單的改動只能靠人工檢查。

## 留下的問題

- 第二期的編譯程式與包絡快照尚未排程，第三期未排。
- FTF 沒有 JPA 模型。JPA 入口能拍到表單，後續的編譯或 Run 快照不一定適用。
- 工具只列出差異，不判斷好壞。判讀品質取決於實作者與 reviewer 的標記。

## 依據

- 本 repo `93048acfd`（落地）。
- 在 `b060b060f` 上兩次全量擷取比較無差異，每輪約 37.7 s。116 個 adapter 中 110 個開表，其中 34 個回傳 FormErrors，6 個 JPA 入口無法開表。以同一版為基準，在臨時 worktree 只撤回 `01e01aae3` 中隱藏載波的段落，compare 報出 12 條 `hidden` 差異（6 個入口各兩個載波欄位），沒有其他差異。
- 在 `2ffb7c7cb` 補上 JPA 後，兩次全量擷取比較無差異，整條 `uv run` 命令各約 39 s。116 個 adapter 全部開表，其中 34 個回傳 FormErrors。與補之前的 fixture 比較只有 6 條差異，都是 JPA 入口由開表失敗變為開表。
- 原始擷取輸出、比較結果與收據存在未入庫的 task 工作檔；結論與數字已寫在本文。
