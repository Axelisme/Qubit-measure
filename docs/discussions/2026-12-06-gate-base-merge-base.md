---
date: 2026-12-06
status: active
superseded_by: null
related:
  - ../../tools/README.md
basis:
  repo:
    main: 93048acfd4a393abdddf05f8c1e5e8bdbc7023cc
    candidate: 87b1dbafe9cdccf1b09fe2586fe8b1fbe659f6e3
    replay_lane: b3c8c8b9250909ac5729b2a8093712d250606e61
    replay_moved_base: b9476b3f839662cab200df8226dde21141109fc4
  external_sources: none
---

# 品質工具的 base 以 merge-base 判定

## 結論

2026-12-06，使用者選擇同時改工具和派工方式。工具先找明填的 ref 與 `HEAD` 的共同基點，再和工作目錄比較，不把 base 分支在分岔後的改動算給候選。派工的 gate 命令在每次執行時才求值 `$(git merge-base HEAD <integration>)`，手算的改動清單也用這個基點。

派工原文未入庫。現行工具的 ref 與基點用法見 [Gate 怎麼跑](../../tools/README.md#怎麼跑)、[Ratchet 比較與 exit code](../../tools/README.md#ratchet-比較與-exit-code)和 [Document relations](../../tools/README.md#document-relations)。`doc_relations.py` 原先只看 `git diff`，這次改得與 ratchet 一樣，也納入未追蹤檔案；候選未提交的改動照算。三支工具遇到沒有共同祖先的 ref，當時都在入口列出該 ref 並以 2 結束。

## 為什麼不能直接拿分支名比較

2026-12-05 的 CZ gate task 把 integration 分支名當作 base。另一張票合入 integration 後，`git diff <分支頂端>` 算出的清單包含 lane 根本沒有的檔案。當時 gate 會略過不存在的檔案而通過，派工中拿清單直接跑的 Pyright 卻以 4 結束，實作者因而停下來詢問。

12 月 6 日用 `93048acfd` 的工具重播真實歷史，各情境各跑一次。Lane `b3c8c8b92` 從 `4d8607bda` 分出後，integration 移到 `b9476b3f8`；三支工具從 lane commit 到重播版本都沒有改動。用分支頂端比較得到 38 個改動檔，其中 20 個屬於另一張票。用 merge-base 只得到 lane 自己的 18 個。文件命中也從 43 筆降到 5 筆；多出的 38 筆是另一張票的 34 筆 `make_form` 改名與 4 筆路徑命中。

## 為什麼工具和派工都改

- 只改派工，手動執行 `--base main` 或不經派工的 agent 仍會把 main 的新改動算給候選。
- 只改工具，派工手算的清單仍會引發同一次 Pyright 失敗。
- 派工時固定用分岔 SHA 也不行。Lane 合入較新的 integration 後，以 `a65e0c4b3` 重播，分支頂端和 merge-base 都得 18 個改動檔；硬釘舊 SHA `4d8607bda` 卻得 38 個，因為合入的檔案又被算給 lane。

遇到 criss-cross merge 時，`git merge-base` 只取一個基點。當時的流程不產生這種歷史，所以沒有特別處理。

## 依據

程式修改見 `87b1dbafe`。當時的派工規則寫在未入庫的 agent 工作流程 skill，派工原文與 lane 證據也留在未入庫的工作檔。
