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

`tools/gate.py --base <ref>`、`tools/check_ratchet.py --base <ref>` 與 `tools/doc_relations.py <ref>` 先把明填的 ref 解析成它與 `HEAD` 的 merge-base，再和工作目錄比較。Base 分支在候選分岔後新增的改動，不再算成候選的改動。候選的未提交改動照樣算入。`doc_relations.py` 原本只看 `git diff` 的結果，現在也納入未追蹤檔案，與 ratchet 一致。Ref 與 `HEAD` 沒有共同祖先時，三個工具在入口列出該 ref 並回傳 2。用法見 [tools/README.md](../../tools/README.md)。

Agent 的派工流程同時改為：gate 的 base 寫成每次執行時才求值的 `$(git merge-base HEAD <integration>)`，手算的改動檔案清單也用同一個 base。這條規則寫在未入庫的 agent 工作流程 skill 裡，這裡只記結論。

## 問題

多條 lane 並行時，integration 分支會陸續收進其他 lane。2026-12-05 的 CZ gate task 派工時，把 gate 的 base 寫成 integration 的分支名。一條 lane 執行期間，integration 收進了另一張票。工具用 `git diff <分支頂端>` 算改動，把另一張票新增的檔案也算成這條 lane 的改動。派工裡另有一條 `pyright <changed files>`，清單同樣從分支名算出。Lane 裡沒有那些檔案，所以 Pyright 結束碼為 4，實作者停下來詢問。

## 考慮過的選項與比較

以真實歷史重播。Lane commit `b3c8c8b92` 從 integration `4d8607bda` 分出，integration 之後移到 `b9476b3f8`。重播用的是 `93048acfd` 的工具；這三支工具在 `b3c8c8b92` 到 `93048acfd` 之間沒有改動。下表數字是 2026-12-06 各跑一次的實測值。

| 情境 | 分支頂端（舊） | merge-base（新） |
|---|---|---|
| Lane 對移動後的 integration：改動檔數 | 38，其中 20 個屬於另一張票 | 18，正好是 lane 自己的改動 |
| 同上：`doc_relations.py` 命中數 | 43，其中 38 筆來自另一張票：34 筆 `make_form` 改名命中、4 筆路徑命中 | 5 |
| Lane 合入新 integration 後（`a65e0c4b3`）：改動檔數 | 18 | 18 |
| 同上，改用派工當下固定的 SHA `4d8607bda`：改動檔數 | 38 | — |

舊行為下 `gate.py` 本身仍然通過，因為它先略過 lane 裡不存在的檔案。失敗來自派工裡手算的檔案清單。

比較過三種做法：

- **A（採用）**：工具和派工流程都改。工具改用 merge-base，保護手動執行的人和不走派工流程的 agent；派工流程讓手算的清單也用同一個 base。
- **B**：只改派工流程，不動程式。手動執行 `--base main` 時，main 前進後仍會把 main 的新改動算給候選。
- **C**：只改工具。手算的改動清單沒被涵蓋，這次的 Pyright 失敗仍會發生。

2026-12-06，使用者：「1A」。

## 被否決的選項與理由

- **派工時把 base 固定為建立 lane 當下的 SHA。** Lane 合入新的 integration 後，固定的 SHA 就過時了，合入的檔案又被算成 lane 的改動。上表中這個做法得到 38 個檔，merge-base 得到 18 個。
- **B、C。** 理由見上一節。

## 留下的問題

- 歷史有多個 merge-base（criss-cross merge）時，`git merge-base` 只取其中一個。目前的分支流程不會產生這種歷史，所以沒有另外處理。

## 依據

- 重播用的 commit 見 frontmatter 的 `basis`；實作在 `87b1dbafe`。
- 當時的派工內容與 lane 證據在未入庫的 agent 工作檔裡，這裡只寫結論與必要事實。
