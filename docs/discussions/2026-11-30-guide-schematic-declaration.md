---
date: 2026-11-30
status: active
superseded_by:
related:
  - ../adr/0067-gui-application.md
  - 2026-11-21-wall-time-coverage.md
  - 2026-11-26-registry-key-path-warning.md
  - ../../zcu_lab/v2/measure-authoring.md
basis:
  repo_commit: c9dc78f07
  external_sources: none
---

# Guide 示意圖以宣告指名

## 結論

使用者採用 B-2 的顯式宣告，並把 guide 與示意圖合成一個宣告值：`guide=Guide(markdown=..., schematic=...)`。選 Guide 分頁時，右側顯示 `schematic` 指名的圖。None 表示沒有示意圖，框架不依檔名自動找圖。宣告的檔案讀不到時記 warning，右側顯示路徑，tab 照常開啟。114 個 `gui.py` 的 116 處 `guide=` 一次改寫，不保留舊寫法。規則寫進 [ADR-0067〈Adapter capability 與事件〉](../adr/0067-gui-application.md#adapter-capability-與事件)：GUI 要顯示的檔案一律由宣告指名，之後的說明類宣告加在 `Guide`。

## 問題

使用者有時看不出某個實驗在做什麼，想在實驗分頁加示意圖。實驗分頁的右側是依左側分頁切換的圖區；選 Guide 時，這一區原本只顯示 `(no plot yet)`。左側 Guide 已能顯示 guide Markdown 內引用的 PNG／JPG，但圖片擠在左欄，而當時 113 份 guide 都沒有放圖。

## 考慮過的選項與比較

- **A：不改程式碼。** 圖片放進 guide Markdown，顯示在左側 Guide。今天就能用，但圖受左欄寬度限制，右側仍空著。
- **B-1：固定檔名。** guide 目錄有 `schematic.png` 就顯示。作者只放檔案，不改 Adapter 介面。
- **B-2：顯式宣告。** Adapter 加 `schematic=Path(__file__).with_name("schematic.png")`，寫法與 `guide=` 相同。
- **C：從 guide 路徑推導。** `guide.md` 對應 `guide.png`，`guide.gain.md` 對應 `guide.gain.png`。不改註冊，同目錄多 adapter 也各有一張圖。
- **混合方案：** `guide=`、`schematic=` 都有參數，預設值在目錄裡找約定檔名，需要時覆寫。
- **Run 頁未出圖前顯示示意圖：** 要動 Run 的 placeholder 與清圖、Load 流程，狀態多一層。

當時的註冊慣例：

- 實驗清單由 `zcu_lab/definitions.py` 逐條列出，框架不掃描目錄。
- 114 個 `gui.py` 裡的 116 個實驗 adapter 都以 `guide=Path(__file__).with_name(...)` 宣告 guide，沒有 None。
- `zcu_lab/v2/twotone/zigzag_scan/` 與 `zcu_lab/v2/singleshot/t1_tone_sweep/` 各放兩個 adapter，各自宣告 `guide.gain.md`／`guide.freq.md`。

先例與立場：

- [ADR-0067](../adr/0067-gui-application.md#adapter-capability-與事件) 規定 Adapter 擁有 guide 宣告。遵循：示意圖同樣由 Adapter 宣告。
- [牆鐘報表的 guide 與輸入](2026-11-21-wall-time-coverage.md) 否決「依 adapter key 猜 guide 路徑並維護例外表」，理由是搬檔後兩份資訊會不同步。遵循：不從 key 或目錄推導檔案。
- [實驗選單 key 路徑警告](2026-11-26-registry-key-path-warning.md) 中，使用者裁定目錄對齊「是慣例而不是規則」。遵循：自動發現實驗會讓目錄結構變成硬規則，所以實驗維持顯式註冊。
- `zcu_lab/v2/measure-authoring.md` 已寫明「Adapter 明確宣告檔案，不依 class 名稱推導路徑」。遵循。

使用者問到整體設計：自動發現還是主動註冊。Agent 先分兩層回答。實驗註冊會 import 並執行 Python，顯式清單讓錯誤定位在一行，順序固定。Reload experiments 會重新 import 並重跑 `register_all`，所以顯式註冊不妨礙動態重載。對靜態圖檔，agent 曾建議 C。使用者指出：「但你这样子你就会造成设计上的不一致。使用者会预期要么就是统一用发现，要么就是统一用注册。一半发现一半注册，很容易搞混，维护造成困难的感觉。」

統一發現要讓 guide 也能自動找，Adapter 就要知道自己的宣告目錄。可行的做法是讀呼叫者的 stack frame，或由 Registry 用登錄來源推導。前者是簽名外的隱藏輸入，經 helper 建 adapter 時會靜默指錯目錄。後者違反 2026-11-26 方案「來源只交給查核工具，不放進 Framework Registry」。所以統一的做法只剩全面顯式宣告。使用者答：「那目前看来 B2 就是最佳的选择了。然后如果 none 的话，就是没有 C 图也是合理的。文件不存在就抛警告就好了，不用报错。」

右側要不要顯示錯誤，使用者說：「如果说显示错误信息和路径在右侧是很简单的做法，那没问题。如果需要一些比较复杂的判断逻辑，那就算了。」讀圖失敗本來就要換一段文字，把路徑寫進同一段文字不需要額外判斷，因此採用。

`schematic` 先實作成獨立的 Adapter 參數後，Ruff 的 PLR0913 觸發：`max-args = 6`，`Adapter.__init__` 從 6 個參數變成 7 個。[程式碼品質](../code-quality.md) 不允許新程式碼加 suppression，也不允許放寬設定，例外要由使用者決定。比較過三種做法：

1. 在 `Adapter.__init__` 加一行 `# noqa: PLR0913` 例外。lib 一處，zcu_lab 不動。之後每加一項說明類宣告，Adapter 就多一個參數。
2. 把 guide 與示意圖合成 `Guide(markdown, schematic=None)`，Adapter 回到 6 個參數，每個參數對應一件事：存檔、表單、取數、說明、分析、後分析。代價是 116 處註冊與 10 處測試宣告一次改寫。
3. 把 `max-args` 改成 7。全 repo 放寬，規範禁止。

Agent 建議 1，理由是改動最小。使用者說：「我想評估2，他潛力比較大」。評估指出：合併的理由要建立在內聚上，不是為了降低檢查數字；guide 正文與它的示意圖同屬給操作員的說明，符合這個條件。之後的摘要、多張圖或圖說可以加在 `Guide`，不動 Adapter 簽名。使用者答：「採用2，採用Guide」。名稱 `Guide` 是宣告；讀出來的結果仍是 `AdapterGuide`，兩者在 docstring 各自說明。

## 被否決的選項與理由

- **B-1、C 與混合方案：** 都依檔名發現，和 guide、實驗清單的顯式宣告混在一起。B-1 在同目錄多 adapter 時會讓兩個實驗共用一張圖。混合方案的預設路徑需要宣告目錄，理由見上。
- **缺檔時報錯：** 使用者裁定只要警告。宣告但缺 guide 檔仍照原契約 raise，這次不改。
- **`schematic` 作為獨立 Adapter 參數加 noqa 例外：** 改動最小，但說明類宣告會逐一擴大 Adapter 簽名；使用者選擇合併成 `Guide`。
- **放寬 `max-args`：** 全 repo 放寬檢查，規範禁止。
- **`Guide` 先加入摘要或多張圖：** 目前沒有使用者，等需要時再加。
- **Run 頁顯示示意圖：** 要多管一層狀態，Guide 頁右側原本就空著。

## 留下的問題

- MCP 不回傳示意圖路徑。Agent 需要時另行裁定。
- 這次沒有替任何實驗加示意圖；由各實驗作者依 [Operator guide 格式](../../zcu_lab/v2/measure-authoring.md#operator-guide-格式) 補上。

## 依據

討論在 2026-11-30，以本 repo `c9dc78f07` 為基準。原始對話未入庫，結論與必要事實已寫入本文。
