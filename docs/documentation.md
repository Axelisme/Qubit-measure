**讀者：** framework-dev、lab-author、agent。查核文件的語言、讀者、連結及決策紀錄規則。

# 文件規範

使用者面向的文件（README、guide、教學、docstring）每句寫操作會發生什麼或會產生什麼狀態，不用品質形容詞代替輸入、動作與結果。

開發工作依 CLAUDE.md 的 DEVELOPMENT 指標讀本頁的對應規則。例如，修改 tracked docstring 前先讀本頁。MEASUREMENT 不載入這些開發規則。

使用者 2026-12-06 裁定：文件規範從 `CLAUDE.md` 搬到 `docs/documentation.md`，`CLAUDE.md` 只保留觸發指標。原始討論未入庫。

## 文件語言

operator 與 agent 讀的 guide 用英文，包括 adapter guide、家族 guide、recipe guide、設計指南與它們共用的 operator 流程。其他文件用中文。程式碼與識別名保留英文。

例如，[操作員共用流程](../zcu_lab/v2/operator-workflow.md)用英文，[實驗撰寫教學](../zcu_lab/tutorial/README.md)用中文。

這條規則適用於新寫或重寫的文件。既有英文開發文件等下次重寫才轉中文。工具產生的報表不受此規則約束。

使用者 2026-12-06 裁定：operator 與 agent 讀的 guide 用英文，開發文件用中文。這次文件審查只轉換 19 份中文文件。原始討論未入庫。

使用者 2026-12-07 裁定：既有英文開發文件等下次重寫才轉中文，工具產生的報表不受文件語言規則約束。原始討論未入庫。

## 讀者宣告

每份 tracked markdown 文件第一段的第一行宣告讀者與用途，格式固定：`**讀者：** <讀者>。<一句用途>`，英文文件用 `**Readers:** <readers>. <purpose>`。讀者取 operator（在 GUI／MCP 做量測的人）、lab-author（擴充 `zcu_lab/` 的人）、framework-dev（維護 `lib/`、`tests/`、`tools/` 的人）、agent（coding 或 measurement agent）之一或組合。ADR 與討論快照不逐篇宣告，由 `docs/adr/README.md` 與 `docs/discussions/INDEX.md` 各宣告一次。

套用例：
- `zcu_lab/v2/mux/twotone_spectrum/guide.md` 第一行：`**Readers:** operator, agent. How to run the mux qubit frequency sweep from the GUI or MCP and read its results.`
- module README：`**讀者：** framework-dev。session 層的 owner、接縫與重要決策速查。`（放在 `**Last updated:**` 行之後）
- `zcu_lab/tutorial/01-components.md`：`**讀者：** lab-author。三步新增自己的 component。`

`tools/check_doc_readers.py` 判定：非 ADR、非討論的 markdown 第一段含 `**讀者：**` 或 `**Readers:**` 且讀者詞在四個之內。

## Module README

Module `README.md` 專指 `lib/` 與 `tests/` 子目錄中的高層 cheat-sheet。只在取得新的高層知識時更新；發現 note 過時則告知使用者並更新。內容限於高層概念、架構與重要決策，實作細節留在程式碼或其他文件。使用現在式，並刷新 `**Last updated:** YYYY-MM-DD`；日期可附主題或 Phase，不寫 commit hash。

## 文件之間的關聯

文件與程式碼的關聯由下層指向上層，全部可以用搜尋查到：

- Module README 列出管轄它的 ADR，以 `ADR-NNNN` 引用；沒有 ADR 管轄時寫明沒有。程式碼受某篇 ADR 約束的位置，以註解引用 `ADR-NNNN`。
- 文件指向程式碼時連到檔案或寫出名稱，不釘行號：`#L123` 會隨編輯錯位。
- 改動 tracked 程式碼後、交付前，執行 `tools/doc_relations.py <base>`。它列出相關文件（改動路徑上的 README、這些 README 與改動程式引用的 ADR、引用同一批 ADR 的其他文件），以及提到被刪除、改名或改動的名稱與檔案路徑的文件行。文件對被改對象另有稱呼時，用 `--term` 補上。每一筆給一個處置：無關、已一致、已更新。用法見 [tools/README.md](../tools/README.md#document-relations)。
- `tools/doc_relations.py --check` 檢查相對連結的目標和 `ADR-NNNN` 是否存在，也檢查 Markdown 連結的錨點，包括同頁連結。
- Gate 執行 [`tools/check_doc_examples.py`](../tools/README.md#markdown-python-examples) 檢查 Python 範例；無法對現行程式檢查的程式碼區塊標為 `python fragment`。

## 文檔組織與搜尋

讓不熟 repo 的人或 agent 花最少時間與力氣找到所需粒度的資訊。

- **粒度分層。** 依〈讀者宣告〉選入口：operator、lab-author、framework-dev 或 agent 從各自會讀的文件找操作、契約與決策。實作細節由程式碼交代，維護理由留在相關程式的註解。各層分工，說法一致，跨層用連結代替重抄。例如，skopt `n_jobs=1` 的理由留在 [auto-optimize 的 `core.py`](../zcu_lab/v2/twotone/ro_optimize/auto/core.py) 註解；operator guide 只說操作與結果。
- **判斷依據。** 讓讀者從文件找到會影響判斷的事實：是什麼、由誰負責、為何如此。要追到實作時，連到程式碼或寫明可 grep 的名稱。例如，lab-author 從 [`experiment-authoring.md` 的存檔軸段](../zcu_lab/v2/experiment-authoring.md#存檔軸用關鍵字固定座標不塞進-result)找結果格式；需要判斷舊檔的 cfg 相容性時，入口指向 [ADR-0069〈Cfg 欄位改名與 schema 版本〉](adr/0069-experiment-core-and-frontends.md#cfg-欄位改名與-schema-版本)。
- **橫向互指。** 一個模組的契約依賴另一個模組的定義時，從雙方的契約段落互連到對應段落。例如，FTF environment、ADC 與 Program simulation 在各自說明 integrated statistics 的段落互指，讓讀者直接對照環境產出的統計、ADC 的邊際計數與 Program 消費的統計格式。
- **限定語。** 同一詞在不同模組代表不同資料時，每個模組在自己的文件寫明限定語或固定搜尋詞。例如，`joint` 可以指 FTF 的 herald history × terminal state 聯合分布，也可以指 `two_qubit/joint_readout` 的雙 qubit IQ 聯合分類；ADC 的 per-event marginals 則是各讀取事件的邊際計數。
- **實測數字。** 文件與 agent 工作檔（dossier、決策、spec、dispatch、報告）引用實測的耗時、誤差、計數或 telemetry 值時，在數字旁標明量測 commit、輸入或設定，以及範圍：單輪或總和、實測或外推。一般常數照常引用。數字要驅動派工、裁決或驗收前，先執行 `git log <commit>..HEAD -- <被測路徑>`；有改動就先重量，或寫明改動為何不影響這個數字。`complete=false` 的 telemetry 列中，未走到的階段可能記為 0 或空值，不代表耗時為零。引用過去裁決或驗收的狀態前，先搜尋其編號，確認沒有被後續決策取代。例如，引用 chain_freq 的 materialize 時寫「325 s（`4a2dea8`，11 點、187 輪總和）」；`git log 4a2dea8..HEAD -- lib/zcu_tools/simulate/adc` 列出 `b6bdb8024`，就先重量再派優化。
- **Grep 橋接。** 動態組出的持久名稱若能列舉，就在組字串的程式旁以註解列出完整名稱。含 hash 等無法列出全名的名稱，則寫明可 grep 的固定前綴。例如，[cz_optimize 的 `_result.py`](../zcu_lab/v2/two_qubit/cz_optimize/_result.py) 用 `i_coeff_{i}` 組出 `i_coeff_1`～`i_coeff_3`，組字串處的註解列出這三個名稱；[data_sync 的 `cli.py`](../lib/zcu_tools/utils/data_sync/cli.py) 的 filter 檔名含 hash，註解寫出可 grep 的 `bisync-filters-` 前綴。
- **調查筆記。** 調查或裁決時，在 map 內照該 map 的 Standing order 記筆記。在 map 外，只用現有的 `candidate-backlog` 登記範圍外的文檔組織發現，將 `area` 設為 `doc-organization`。記下觀察、可重現的證據（如檔案路徑或搜尋詞）、對查找的影響與想取得的結果。沒有該 skill 時，在回報中附上這些欄位與 `area`，交由 backlog owner 登記。例如，FTF 的 integrated statistics 只連到 ADC README 開頭時，記下兩邊的段落與 ADC 的 `ProjectionChain` 搜尋詞，說明讀者無法直接對照契約，希望連結直達對應段落。
- **重構時機。** 在 map 內照該 map 的 Standing order 彙整。在 map 外，從上次彙整起計算 `doc-organization` 候選項，依既有的 task 納入紀錄排除已彙整的項目。累積 5 筆候選項，或同一類缺陷出現 2 次時，交由負責排程的人彙整成一個文檔重構 task。一起修具體文件與這類查找的規範或搜尋詞。驗收時重走觸發筆記的查找路徑，確認能從 README 連結、ADR 索引或寫明的 grep 詞找到所需事實。例如，integrated statistics 有兩處缺契約互指，就一起補；從 ADC 的契約段落應能直達 FTF 與 Program 的對應段落。

## 編碼與 agent 工作檔

中文文件使用 UTF-8。Windows 或 PowerShell 顯示 mojibake 時，先將 terminal 切換為 UTF-8，例如 `chcp 65001` 或設定 `$OutputEncoding`，不改寫檔案編碼。

Agent plans 與 worktree 工作檔放在 gitignored `.agent_state/`。

## 只依賴 git 內的內容

Tracked 檔案（程式碼、註解、測試、repo 文件、skills）要讀者讀取、執行或依賴的文件、腳本、工具、資料與證據，都放在 git 裡，或是外部公開來源。需要的工具或腳本加進 repo；依據來自未入庫的工作檔時，把結論與必要事實寫進正文。Tracked 檔案可以寫出 git 外的位置，供程式或 agent 存放新產生的檔案與快取，例如 `.agent_state/` 下的計畫、暫存檔與 ratchet 快取；建立與使用該位置的程式或流程在 git 裡，位置不存在時由它們重建。檢查：清空所有 gitignored 內容後，照 tracked 文件操作仍走得通。

## 使用者決策的引用

`.agent_state/` 的決策編號（`Dnn`、`decisions/NNNN`）只在該 task 內有效，各 task 各自編號。Tracked 檔案（程式碼、註解、測試、repo 文件）直接寫出理由；屬於架構規則的引用 `ADR-NNNN`。涉及跨模組的元件定位、職責或邊界裁決寫進 ADR 的決策段。

取捨原則依影響範圍放置，判準類似 Python 的 PEP：內部但架構重大的改變也寫（例如 PEP 659），小改進不寫。符合任一條的寫進該領域 ADR 的決策段：約束或可能約束多個底層模組；決定一個子系統內所有部件共同遵守的架構；難以反悔或需要留下被否決方案的理由。其餘只有擁有者自己用、可在一個 task 內反悔的取捨，寫進擁有它的 README 的決策段。個別元件的閾值與校準常數寫在模組 README 或程式旁。

每條決策寫規則、一個例子、適用邊界和依據。依據寫 `使用者 YYYY-MM-DD 裁定：<採用的選項全文>`，並附討論紀錄連結。原始討論未入庫時註明。只有使用者的話含規則正文以外的限制或理由時才引原文，一句為限，不看對話也要讀得懂。選項字母、「好」「可以」「同意」「採用建議」之類的回答不引。既有引語等下次改到該段時再更新。

- 改寫前：`2026-12-06，使用者同意搬家。`
- 改寫後：`使用者 2026-12-06 裁定：文件規範從 CLAUDE.md 搬到 docs/documentation.md，CLAUDE.md 只保留觸發指標。原始討論未入庫。`

已核准但尚未落實的方向寫進 `docs/adr/draft/`。`docs/adr/README.md` 只列 ADR 原則的摘要與指標。

使用者 2026-11-23 裁定：符合任一條件的取捨寫進 ADR：約束或可能約束多個底層模組、決定子系統的共同架構、難以反悔或需要留下被否決方案的理由。例如，Evolution 與其 kernel 共用的架構規則寫進 ADR。只有擁有者自己用、可在一個 task 內反悔的取捨寫在擁有者的 README。個別元件的閾值與校準常數寫在模組 README 或程式旁。見[哪些取捨要寫進 ADR](discussions/2026-11-23-adr-inclusion-criteria.md)。

使用者 2026-12-07 裁定：依據寫 `使用者 YYYY-MM-DD 裁定：<採用的選項全文>`。只有原話含規則正文以外的限制或理由時才引一句，且不看對話也要讀得懂。選項字母和只表示同意的回答不引。既有引語等下次改到該段時再更新。原始討論未入庫。

## 先例

做設計決策前，先查同類問題過去怎麼裁、repo 現在怎麼解：ADR、`docs/discussions/INDEX.md`，以及程式碼中已解決同類問題的寫法。

| 強度 | 來源 |
| --- | --- |
| 有拘束力 | 使用者親自裁定的決策、ADR、原則 |
| 僅供參考 | 既有程式碼的寫法、使用者尚未覆核的代裁 |
| 不得援引 | 已標記為債務的寫法 |

對每個先例表態：遵循；區別，並寫出事實上哪裡不同；或建議推翻，並寫出理由。有拘束力的先例只能由使用者推翻。推翻後，依舊先例寫的程式碼在同一個 task 一起修改，或登記為債務；同一類問題不並存兩種沒有紀錄的寫法。同類裁決多次一致時，提議歸納成一條原則。

## 討論紀錄

`docs/discussions/` 保存值得留下的討論快照：外部方案評估、選項比較、被否決的方案與理由，以及推導過程。它同時是先例的彙編。討論產生上述內容時，agent 提議記錄，使用者同意後才寫；使用者明確要求時直接寫。

新增或刪除一個概念、改變公開介面或行為的意義、改變資料格式、跨越模組邊界、或難以反悔的決策，在落地時一律寫一篇。內容取自決策前的調查：問題、成因、比較過的選項、查到的先例與對每個先例的立場、裁決。

改動影響長期保存的資料時（library、point 參數與 aliases、records、predictor、存檔的 HDF5／NPZ、實驗 cfg schema major），同一個 task 在 [存檔格式變更歷程](storage-format-history/INDEX.md) 加一列：日期、引入變更的 commit、資料中可 grep 的格式識別、一句說明、舊資料處理，並連到詳細條目。

- 每個討論濃縮成一篇 `YYYY-MM-DD-slug.md`，並在 `INDEX.md` 依主題加一行：日期、標題連結、問題類型、一句結論。問題類型是一個短詞（例如「刪除或收窄」「資料入庫」），讓同類決策可以被搜尋到。
- 快照不擁有決策。決策寫進 ADR，討論只連結；討論中的事實由程式碼、ADR 或 README 擁有時，附路徑而不複製。
- 快照必須 self-contained：只連結 tracked 檔案或外部公開來源，不引用 `.agent_state/` 或其他 gitignored、本機路徑。當時依據未入庫的工作檔時，把結論與必要事實寫進正文，並註明原始工作檔未入庫。
- Frontmatter 記 `date`、`status`（`active`／`superseded`）、`superseded_by`、`related`，以及 `basis`：當時依據的本 repo commit 與外部來源版本。
- 正文依序寫結論、問題、考慮過的選項與比較、被否決的選項與理由、留下的問題、依據。保留使用者的判斷與修正；省略工具輸出、對話往返與可從程式碼讀到的事實。
- 寫完後不改寫成現在式。發現錯誤時在文末加「後記」；被新討論或 ADR 取代時改 `status` 並填 `superseded_by`。移除本機路徑、補成 self-contained 不算改寫。
- 修正快照的連結目標也不算改寫。只改連結與必要的段落標示，保留原文的結論與裁決。
  - 內容仍在現行文件中時，改連到新位置的錨點。例如，「使用者決策的引用」搬家後，改連到[本頁的對應段落](#使用者決策的引用)。
  - 內容已不在現行文件中時，移除 `#錨點`，保留檔案連結。把段落名稱寫成純文字，註明是 basis commit 當時的段落。例如，僅連到檔案，在連結旁寫「〈舊設定〉（basis commit 當時的段落）」。
  - 使用者 2026-12-06 裁定：修正快照的連結目標不算改寫。內容搬到另一個標題時，改連到新錨點。內容已不在現行文件中時，移除錨點並註明是 basis commit 當時的段落。原始討論未入庫。
