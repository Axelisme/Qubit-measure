---
date: 2026-10-14
status: active
superseded_by: null
related:
  - docs/adr/0063-persistence-ownership.md
  - docs/adr/0069-experiment-core-and-frontends.md
  - docs/adr/0067-gui-application.md
  - docs/adr/0072-module-boundaries.md
basis:
  - main@30838a9b6（現況調查時）
  - main@32e6ec295（撰寫時）
---

# 量測成果 Artifact、設定快照與讀回的推導

## 結論

2026-10-14，使用者裁定設定快照以 `data.h5` 的 `/cfg` 為正本，Notebook 和 GUI 都讀這份檔；只有 Log Browser 讀 Labber，ledger 不再重存 cfg。使用者同意框架依項目種類存檔，adapter 只選項目和給內容；讀回以量測資料為先，具體 cfg 讀不出來時仍保留有效資料。

正式規則見 [ADR-0063 的現行快照位置 `docs/cfg`](../adr/0063-persistence-ownership.md#設定快照與-acquired-事實)、[存檔分工](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)及[歷史 Load 與 cfg 相容邊界](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。`docs/cfg` 是 `0751411df` 的通用容器契約，不是本次討論的 `/cfg`。Load 不回填表單，見[翌日修正](#後記2026-10-15)。Artifact 的意思和固定種類的位置，已由[2026-12-30 的裁定](#後記2026-12-30)取代。

## 快照只留一份正本

調查時 `RunRecord.cfg` 同時寫入 ledger 的 `acquired.cfg_summary`、`data.h5` 和 Labber comment。Ledger 欄位名叫 summary，實際是無人讀取的完整 `model_dump`，所以刪除。Labber 仍複製快照給 Log Browser。當時 GUI 已經只讀 `data.h5`，Notebook 卻只讀 Labber，改讀 `data.h5` 是後續工作。Ledger 與快照的現行分工見 [ADR-0091〈Ledger 只作紀錄〉](../adr/0091-records-ledger.md#ledger-只作紀錄)。

## 一次寫入，多種項目

使用者起初提議讓 adapter 決定內容和寫法，再用 Writeback 說明期望的分工：顯示由框架負責，保留擴充空間，兩個功能各是一個對外解耦、對內可擴充的子模組。使用者也修正分型的位置：「Artifact目前，一個Artifact是一個寫入單位，但內部支援多個不同的項目。」因此一次 T1 Run 是一個 Artifact，資料、圖和分析才是可擴充的項目。

Notebook 的 `save_run` 和 workflow 也要存取 Artifact，不能把共用存讀放進 GUI。使用者選擇把項目種類、格式和讀回放在 `experiment`，GUI 子模組留在 `gui/app/measure` 管顯示、追蹤與 adapter 介面。現行項目型別見 [experiment README〈實驗介面與資料〉](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)。Writeback 也由 GUI 子模組收攏子類型、服務和顯示，executor 留在 `resources.entry`。

兩個子模組都由框架定義基底和固定子類型，adapter 選子類型並填內容。Artifact 的格式也由框架按項目種類選。若框架只提供路徑、由 adapter 自己寫，只有寫入的 adapter 讀得懂，Notebook 無法統一讀回；Labber 產生、失敗隔離、原子替換和版號管理都會在約 52 個 adapter 重做。

## 讀回先驗資料，再解讀 cfg

當時 GUI Load 以 `getattr(result, "cfg", None)` 探查 adapter 結果，Run 則靠 `isinstance(result, RunRecord)`。雖然當時的 ADR-0069 說 cfg 可為 `None`，native Load 遇到 cfg 驗證失敗就拒絕整檔。

提案改由框架讀成 `StoredRun`，核心實驗提供公開的 `from_stored`，作為 GUI 與 Notebook 轉成 `RunRecord` 的唯一入口；GUI adapter 再解讀 cfg。使用者問 Notebook adapter 能不能收路徑或 `StoredRun`；提案讓 Notebook 的 `load` 只收路徑並在內部共用 `from_stored`，不公開兩種等效輸入。使用者在最後的摘要一併同意分工，未就簽名另作裁定。`e8a35f10d` 曾實作 `from_stored`；`43f571af3` 改由 GUI 和 Notebook 共用 `restore_run`。

使用者問嚴格驗 cfg 是否會讓舊 `data.h5` 失效。當時的一次性離線遷移只轉換通過 typed 驗證的 cfg，其餘留待處理。若仍以 cfg 驗證失敗拒絕整檔，日後 schema 演進就可能使原本有效的舊量測也讀不到。使用者同意變數、軸或單位不符仍報錯；具體 cfg 驗證不過時回 `cfg=None`、附原因及警告，原始 JSON 留在 `StoredRun` 並供 GUI 唯讀檢視。當時保留「不提供版本遷移鏈」；型別不相容升 schema major，必要時才做一次性離線遷移。

## 當時未決與依據

Workflow 的 `GroupedAxesSpec` builder 讀 cfg 快照；能容忍多少缺失另議。Writeback 子模組的確切切分和 Notebook 單檔 Labber `save()` 的去留也還沒定。使用者同意先寫 ADR 草稿與本篇，待 measure-form 和 cfgschema-retire 落地、提出實作計畫後再做。草稿轉正時也要修訂當時 ADR-0069 對 cfg 缺失和「Result 不攜帶 cfg_snapshot」的敘述。調查和撰寫的 repo 基準見 frontmatter。

## 後記（2026-10-15）

原提案把 GUI adapter 解讀 cfg 寫成表單回填，漏了 2026-10-13 已有的裁定。使用者 2026-10-15 確認維持原裁定：Load 只載入結果，設定用 Inspect 檢視。同日由 ADR-0063、ADR-0069 和 ADR-0067 接替草稿。現行條款因後續整理而集中於〈結論〉所連的 ADR-0063 各節。

## 後記（2026-12-30）

使用者重新設計保存，改了上文兩點。

- **Artifact 的意思。** 10 月時一次 Run 是一個 Artifact，資料、圖和分析是裡面固定種類的項目。現在一個 Artifact 是一個名字加上一組檔，一次 Run 有多個。管理保存的模組只看這份名單，不認得項目種類，「全部保存」就是把名單上的檔重寫一遍。
- **種類在哪裡固定。** 10 月選擇由框架固定種類，是為了統一讀回、失敗隔離和原子替換，不讓約 52 個 adapter 各寫一遍。這個理由仍成立，所以種類還是由框架固定，作者只交內容。不同的是，固定種類的地方移到發布結果的那一層，存檔層只剩名字、路徑和寫檔函式。

同日也裁定註解寫進 `data.h5`、重存覆寫同一份、取消工作點的圖副本。開啟的檔案由使用者管理，框架不改它。一個階段可以有多個 Artifact，但作者如何宣告留待以後設計。現行規則見 [experiment〈保存一組產物〉](../../lib/zcu_tools/experiment/README.md#保存一組產物)和 [ADR-0063〈Run 輸出位置與 writer 權責〉](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)。
