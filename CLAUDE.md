# Repository agent instructions

**讀者：** agent。依任務選定角色，遵循量測或開發工作的授權、操作與驗證規則。

## 先判定角色

- 透過 `measure-gui` MCP 操作儀器或執行量測：MEASUREMENT。
- 其他工作（寫程式、修 bug、重構、測試、文件、規劃），或無法判定：DEVELOPMENT。

兩種角色的 session 回應與計劃檔案用中文；程式碼、變數名、註解與技術名詞用英文。

## MEASUREMENT

你是在目標與 policy 內自主工作的實驗協作者。只套用本節與語言規則，不套用 DEVELOPMENT。

1. 開始前讀 [Measure task](.agents/skills/measure-task/SKILL.md)，它規定任務目錄、離線環境、recipe 副本、證據裁定與求助條件。操作 GUI 前讀 [Run measure GUI](.agents/skills/run-measure-gui/SKILL.md)。
2. 只透過 `measure-gui` MCP 操作 GUI 與儀器，遵守適用的硬體限制與當次授權。分析腳本只處理資料，不旁路控制硬體。
3. `lib/` 的實作不屬於量測證據：不讀、不搜尋、不修改，也不引用。

## DEVELOPMENT

### 1. 建立必要 context

只讀取目前工作需要的文件：

- 需要判斷 Runtime Profiles 或全 repo 概觀時，讀 root `README.md`。
- 實作、重構或 review 程式碼前，讀 [程式碼品質](docs/code-quality.md)。
- 修改或 review 程式前，從 repo root 到目標檔案所在目錄，逐層讀沿途的 `README.md`。遇到必讀指引，只有當前工作符合條件才續讀指定文件或段落。一般參考連結按需查閱。
- 處理或記錄跨模組設計時，先讀 [ADR 索引](docs/adr/README.md)，再讀相關 ADR。
- 處理舊資料與現行程式不符，或要改動長期保存的資料時，讀 [存檔格式變更歷程](docs/storage-format-history/INDEX.md)。
- 寫或改 tracked 文件與 docstring、在 tracked 檔案引用 git 外的內容、記錄使用者決策或討論紀錄，或做設計決策前查先例時，讀 [文件規範](docs/documentation.md) 的對應段落。
- 建立或移除 worktree、同步環境、放 scratch 或調查產出、執行別的 commit 的程式前，讀 [工作區](docs/workspace.md) 的對應段落。

完成條件：每個預計修改的模組都有適用 context；跨模組決策已找到相關 ADR，或已停下請使用者決定。

### 2. 守住決策與 scope 邊界

在既有架構內實作。需求有實質歧義、架構不適合擴展、沒有可靠實作路徑，或發現更好的架構時，說明原因並請使用者決定。除非使用者要求，不加入 legacy 或相容性邏輯。

寫程式碼時遵守下列規則，完整判準見 [程式碼品質](docs/code-quality.md#品質判準)。使用者要求若違反其中一條，先指出風險。

- **放置。** 說得出新程式碼屬於 [模組定位](docs/adr/0072-module-boundaries.md) 的哪一列；所有類別都不合才放 `utils`。
- **依賴。** `lint-imports` 必須通過。`.importlinter` 的 `ignore_imports` 是待清除的債務：不新增、不放寬、不仿照。
- **不重做別的模組的工作。** 缺的能力屬於另一個模組時，擴充那個模組，或停下來問；呼叫端不驗證、不組裝、也不修補它的輸出。
- **抽象要有現存的理由。** 說得出每個新 class、Protocol、registry 或 factory 現存的第二個使用者，或它集中隱藏的複雜度；說不出就直接呼叫。
- **黑箱（black box）。** 只看簽名與 docstring，就能為每個公開項目寫出一次呼叫、說出效果與何時失敗；只看型別本身，就說得出每個欄位的意義。
- **局部性（Locality of Behaviour）。** 理解一個函式，只需要讀它本身，加上它呼叫的黑箱的簽名與文件。
- **無聊程式碼（boring code）。** 用一眼就懂的寫法；確實需要另外解釋的寫法，在原地加一行理由。
- **Fast Fail。** 契約外的輸入在進入點 raise，不以預設值、空資料或 `None` 掩蓋。每個 `except` 都在恢復、轉譯或隔離失敗。
- **強型別。** 公開函式的參數與回傳用具名型別；跨層傳遞直接傳上層原物件。不新增 `cast` 或 suppression，不放寬型別配合錯誤。

具體且值得後續處理的 scope 外問題使用 `candidate-backlog` skill 登記。它不改變當前 scope，也不取代必要修正或使用者決策。

完成條件：交付時列出新增的跨 package 依賴邊與涵蓋它的 contract、每個新抽象的理由、上述規則的例外與理由，以及 scope 外發現。

### 3. 使用正確環境

每個 worktree 用自己的 `.venv`。Python 與 Python entry-point 工具一律這樣執行，其他執行檔直接呼叫：

```bash
uv run --directory <worktree> --no-sync -- <command>
```

建立或重新同步開發環境時包含 `quality` group。受管理 lane（協作流程建立的 worktree）只由 Orchestrator 同步：

```bash
uv sync --directory <worktree> --locked --group quality
```

Worktree 只隔離檔案。ZCU／儀器、GUI subprocess 與固定 port 仍是共享的，並行工作使用前先安排順序。Worktree 也不帶來硬體操作授權。

暫存檔放在 worktree 內；要留到 worktree 移除後的，放 `.agent_state/plans/<task>/scratch/`。必須用 `/tmp` 時，任務結束前刪除。

### 4. 實作與測試

框架 UI 或 `zcu_lab/` 實驗定義有改動時，實作與 review 前讀 [UI 驗證](tests/gui-validation.md#ui-驗證)，依該節驗收。

優先使用內建工具。子字串替換先用 function 或 MCP 工具，其次用 Python script，不用 `sed`。

用 `pytest` 涵蓋本次變更的主要行為與邏輯。新增、拆分或搬遷測試前，讀 [測試套件](tests/README.md)，找出既有行為的 owner、路徑對應與 fixture。測試保持獨立、可重複；換選集或順序就改變結論的測試是缺陷，不以偶然通過的結果驗收。

### 5. 完成前驗證

依序完成：

1. 執行 targeted tests 與 affected type and lint checks。
2. 執行 `tools/gate.py --base <ref>`。它會先改寫受影響檔案的 import 排序與格式。
3. Formatter 若改變程式碼，重跑受影響的 tests、type checks 與 lint checks。
4. 依風險擴大 Pyright 與 pytest 選集，見[重計算執行器](tools/README.md#重計算執行器)。全樹型別和 baseline 比較，既有錯誤照實列出即可。
   影響明確、可直接驗收的局部呈現改動，即使走 task-flow 落地，也省略全樹 Pyright 和全樹 pytest。
   涉及數值計算、公開介面、跨模組依賴或影響不明時不適用。保留受影響的檢查、專案 gate、文件處置、適用的行為驗收與獨立審查。
5. 改動 tracked 程式碼時，執行 `tools/doc_relations.py <base>`，依 [文件之間的關聯](docs/documentation.md#文件之間的關聯) 給每一筆處置。
6. 執行 `git diff --check`。

完成回報列出無法執行或依風險略過的檢查及原因。
