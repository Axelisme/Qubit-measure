---
date: 2026-11-17
status: active
superseded_by: null
related:
  - 2026-11-16-range-find-writeback-upsert.md
  - 2026-11-17-alias-file-cached-observation.md
  - ../adr/0063-persistence-ownership.md
  - ../adr/0067-gui-application.md
  - ../adr/0081-point-data-disk-sync.md
  - ../../lib/zcu_tools/resources/entry/README.md
  - ../../lib/zcu_tools/gui/session/README.md
basis:
  repo: e49630b95d4e2468a4519bfd76eaf933dc87c80e（型別調查）、de8245e3ff4ff958a05663771bf15dc30bbfeaff（文件組調查）、0908a9d7b3a62ae04bdd884758186e3118e807e3（落地候選）
  external: none
---

# Global／point 參數型別收斂與文件組

## 結論

使用者 2026-11-16 裁定，entry 根的文件叫 global，不再稱 setup。Global 與 point 共用 `ParameterDocument`、`ParameterGeneral` 和 `ParameterView`，由管理層以 `point: str | None` 選檔，預設 `None` 選 global。GUI 的管理層是 ContextService，Notebook 則是 caller。這也解決了 [range_find 寫回的兩種 View](2026-11-16-range-find-writeback-upsert.md#已接受的取捨與後續)，`commit_parameter_updates` 改收中立 View。

使用者同日採用文件組：同一 scope 的 parameters、library 和 aliases 整組切換、整組捕捉；session 持有文件組，resources 保留各檔獨立開啟，但入口形狀一致。磁碟格式、header、檔名和路徑不變。現行邊界見 [ADR-0081 的共用型別與文件組](../adr/0081-point-data-disk-sync.md#同一種資料不因-global-或-point-分兩套)與 [ADR-0067 的 ContextService 寫入責任](../adr/0067-gui-application.md#session狀態與協作)。

## 為什麼合併型別

2026-10-04 的 agent 為了讓 point 疊在 setup 上而分出兩套型別；同日移除 layering 後沒有合回。兩份參數檔的 header、結構與驗證已相同，沒有使用者裁決要求兩種型別。選檔早已看 target 有沒有 point，卻還要依 View 型別分派 clone 和 migration。Global 也曾以 setup、entry 等不同名稱出現，GUI 甚至列兩個指向同一份檔的目的地。

使用者要管理層持有 focus，不要底層資料結構跟著分兩套。採用案也收斂 capture、writeback target、session target 和 `ParameterContext` 的 factory；完整來源仍要核對，不能只比 label。新 View 保留兩種 View 公開成員的聯集，不新占元件名稱。

- 留兩套或只在一個函式加 Protocol，仍到處保留兩套型別；使用者已拒絕為單一函式加局部 Protocol。只合併 View 也會留下完全相同的 Document 和 General。只改 resources，管理層仍分兩套，未達這次採用的範圍。
- 不讓 View 新增公共 `point` 屬性，因為元件也可以叫 `point`；新增這個屬性後，就不能再保證磁碟檔一律不用遷移。也不移出已保留名稱 `resolve`，那會改 lab 教學與 Notebook 用法而沒有對應好處。
- 不把 global 那一組叫 Entry。Result entry 本身包含所有 point，兩個意思會混。當時把「Setup」視窗改名「Entry」，指的是 entry／point 管理，而非專指 global。

## 為什麼把整組留給 session

當時 ContextService 用六個平行欄位持有兩組文件，選擇邏輯寫在多處。三種檔的 Refresh 和 revision 也不同形。只統一名字和入口仍留著六個欄位；只合型別更沒有替「同時切換與捕捉」的三檔命名。

採用案用 session 的 `DocumentSet` 收攏兩組，ContextService 改持有 `global_set` 與 `active_set`。固定捕捉稱 `DocumentSetCapture`，位置稱 `DocumentSetRef(entry_name, point)`。各檔開啟都用同形的 `point` 參數，revision 與 refresh 分別統一成 `document_revision(x)` 和 `refresh(*, strict=False) -> bool`。檔案仍不逐名回退；這裡的 focus 是文件選擇，不是 MCP 要不要跟著 GUI dialog。

- Resources 一次開三檔會令壞 aliases 擋住 library，單檔操作也要多讀兩檔，而且缺乏注入 library `assets` 的位置。Notebook 和 migration 當時並不需要整組。另加惰性文件組只給 session 用，准入與 watcher 邏輯仍在 session；有第二個整組使用者時再考慮。
- 不用 DocumentGroup，因為 library group 另指分區；ActiveDocuments 把內容與當前 focus 混在一起，WorkingSet 和 working point 混，其餘 Scope／Workspace／Environment／Context 已另有含義。位置也不叫 `DocumentSetTarget` 或 `ContextTarget`：repo 的 Target 指會寫檔的物件，Context 語意太寬。

## 實作時的決定與追認

Designer 依授權於 2026-11-17 代裁下列細節。使用者同日追認前兩項：

1. 以 `use_point(point: str | None = None)` 取代 `use_global()` 和只包一欄的 `PointUseRequest`，不用 `PointUseRequest | None` 另定一種選檔形狀。`point.use` 的 wire 不變。
2. 程式內識別同步改成 Entry 系列及 `DialogPrefill`，`open_dialogs` 的值改為 `"entry"`，wire 版本 139 升 140。保留舊識別會要求讀者對照兩個名稱；只改 Python、保留舊 wire 值也未採用。
3. Migration 1.0 的 manifest 與 `migration-initialization.json` 仍用 `"setup"` 表示 global，不讓舊 manifest 無法續跑。改 token 要另行升版。Session 啟動準備、一般英文和持久 token 不在清除 setup 一詞的範圍；只改說明文字、區域名稱與 README 的 global 用詞。
4. 本次清舊名不改歷史討論正文，也不逐篇補後記；由本文回答前篇留下的問題。

當時 aliases 存檔沒有樂觀鎖，library 有；改成相同會改變行為，所以另案處理。型別與文件組調查未入庫，repo 基準見 frontmatter。現行各檔位置見 [entry README〈文件與 seed〉](../../lib/zcu_tools/resources/entry/README.md#文件與-seed)。本篇的 GUI `DocumentSet` 見 [session README](../../lib/zcu_tools/gui/session/README.md#documentset)，不是 entry 的 Notebook 文件組。
