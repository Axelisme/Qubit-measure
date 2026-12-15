---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - 2026-11-15-simulator-closed-submodule.md
basis:
  repo_commit: c927e635e8a35a4b30081539793bcc6f2061d5a6
  historical_repo_commit: f13505159ed2b5280032cdacff04f8b7710f0f8b
  external_sources: none
---

# 封閉 simulate 的搬遷順序

## 結論

這次搬遷先改呼叫端，最後才搬定義。第一票在新位置 `simulate/boundary.py` 暫時轉出舊定義，走當時允許的 `simulate → core`；兩批 importer 改完，最後一票移入定義、刪舊檔、啟用 `simulate-closed`。19 行 stub 只在 integration 存在，main 沒留下 re-export。[封閉子模塊討論](2026-11-15-simulator-closed-submodule.md)交代為什麼要搬，[ADR-0072 的封閉邊界](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)記錄終點的依賴方向。

## 原順序會在哪裡卡住

原計畫先把定義放到新位置，再從舊位置轉出；這會讓 `core → simulate`，違反 [`.importlinter`](../../.importlinter) 的 C19（`core` 不得依賴 `simulate`）。C8 用冒號把兩者列在可互相 import 的同層，但不能因此略過 C19。`ignore_imports` 只減不增。沿原順序，從第一票到刪舊檔之前，`lint-imports` 都無法達到每票綠燈的要求。

2026-11-16 使用者核可分批搬遷；核可時盤點 99 個 importer（37 lib、62 tests）。在 frontmatter 的 main `f13505159` 重數是 105 檔、118 條 import：lib 的 experiment 2、program 9、simulate 8、simulators 18，另有 tests 65 和 `zcu_lab` 3。兩個測試用 `from zcu_tools.core import simulation` 測模組本身。舊邊界有 19 個公開名、沒有私有名；`simulate/__init__.py` 只 import numpy，repo 沒用模組路徑持久化這些型別。本文沒有記兩次盤點差異的成因；重數沒有改變分批決定。

## 為什麼轉出方向反過來

照先擴充、分批改 importer、最後切斷舊路徑的做法，擴充也要服從當時的 import contract。封閉是終點要求，不是每一個中間 commit 的要求。

先把快取根目錄的解析放到 `simulate._numba_cache`，並改 simulate 內 8 個 importer，同票只允許暫時的 `boundary.py → core.simulation` 對外依賴。其後 32 個非測試檔和 65 個測試檔分兩票，可並行。最後以原來 836 行的定義取代 stub，再補 contract 與文件、驗完整封閉。這樣出錯時可核對單批，不必重看整次搬遷。共 4 個收票單位、依賴深度 3，和原計畫相同。前 3 票跑受影響的 gate，最後跑全庫 pytest 與全樹 Pyright ratchet。

| 未採方案 | 當時的代價 |
| --- | --- |
| 保留舊位置轉出 | C19 會讓中間每票 gate 失敗。 |
| 一票切換 | 用 `git mv` 和腳本改 118 條 import，文件、contract 與驗收同票處理，一次跑全庫 pytest 和全樹 Pyright ratchet。不用 stub，但偏離核可的分批計畫，約 110 檔要同票審；未實測單一 lane 是否容得下，腳本只能降低一部分負荷。 |
| 先收 cache 再一票切換 | Cache 票已有綠燈證據，不驗封閉。第二票接手全部邊界搬遷驗收、文件、contract 與全庫 gate，仍偏離使用者核可的分批計畫；約 110 檔需同票審，未實測單一 lane 容量。 |
| 把 importer 按 package 再切五票 | 深度仍是 3，總票數變 7，但沒有讓審查變小。 |
| 放寬 C19 或加 ignore | 會推翻拘束性的依賴規則，只有使用者能決定。 |
| 新舊各留一份 dataclass | 混用兩處 import 時，物件身分與 `isinstance` 會分裂。 |

以前有一次切換 136 檔（sim-framework `4847bd319`）、31 檔（`WaveformSamples`，`cf662fcd4`），也有中性 metadata 一次搬、放不下才分批的做法。這些沒有使用者核可的分批計畫，前兩件也沒有阻擋舊位置轉出的 contract。使用者先前確認「caller 直接改用新 owner，舊路徑不留 re-export」，約束的是 main 上的長期入口；這次 stub 在新路徑，只是 integration 的過渡。當時找不到反向轉出的直接先例。

## 後記（2026-11-17）

在 `c927e635e` 核對，定義與當時 main 的 `b5501ec48` 原檔逐 byte 相同；reconcile main 時也帶進舊 `core/simulation.py` 的 docstring 更新，boundary 最後是 839 行。查核時該 commit 尚未合入 main；同日主線合併 commit `7ed258a37` 收的是已移除 stub 的版本。方案比較時沒查 Git 是否會把搬遷判為 rename；這不影響驗收，Git 的歷史版面不是行為契約。原始調查、提案與審查工作檔未入庫。
