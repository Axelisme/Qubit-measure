---
date: 2026-10-12
status: superseded
superseded_by: 'docs/adr/0075-agent-interface-layers.md'
related:
  - docs/discussions/2026-10-12-agent-interface-layers.md
  - docs/adr/0075-agent-interface-layers.md
  - docs/adr/0068-remote-transport.md
basis:
  - main@0e469d8bc
---

# Fluxdep MCP 的定位與介面重設計（已取代）

## 結論

2026-10-12，使用者選擇按六個判斷點重設 fluxdep MCP。MCP 組裝 GUI 的 RPC；每個判斷點回一張證據圖，程式能自行判斷的操作不回圖；操作按譜定址，GUI 跟隨 agent 的操作對象，人也能接手。這套逐譜開啟互動、跟隨顯示和回圖的舊設計已退役。接替的是 [ADR-0075〈L3 跨實驗整合分析〉](../adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)的檔案分析邊界。這項接替撤的是遠端入口；現行本機行為分見 [Fluxdep GUI 的逐譜草稿](../../lib/zcu_tools/gui/app/fluxdep/README.md#譜集合與分析步驟)、[採點 checkpoint](../../lib/zcu_tools/gui/app/fluxdep/README.md#採點-checkpoint)與[本機如何區分標過期、仍可檢視和清除 fit](../../lib/zcu_tools/gui/app/fluxdep/README.md#搜尋版本與繪圖)。

## 問題與當時的量測

使用者認為舊 MCP 對 agent 不友好。當時只查到開發測試的紀錄，討論以真實的 twotone flux spectrum 跑一輪完整分析。該輪工具回覆約 115k token，占最終 context 的 48%；逐點陣列占回覆約 38%，依 server instructions 重讀資源約 42%，各互動回覆重複帶 commands schema 占 18%。資源重讀與陣列有重疊，比例不能相加。新介面對同份分析的估算約 20k token，為原實測的 17%；呼叫預估從實測 177 次降到約 60 次。這不是改版後實測。

Agent 回報的不順手處，約一半出在 GUI 行為。開啟互動時會關掉舊互動，finish 後又會自動開下一個 picker；回覆沒有交代已開啟下一個 picker。`auto_align` 先回 busy，agent 要自行輪詢。改了對齊仍顯示舊 fit，參數範圍也沒列在 schema 裡。

## 討論中使用者的判斷與修正

使用者要求先找出判斷點，再問 GUI 的互動設計能不能支援它們。當時列出的六個判斷如下。順序可變，可重做；後段依 J4 → J5 → J6 的順序循環。

| 判斷點 | Agent 要判斷什麼 | 證據 |
| --- | --- | --- |
| J1 挑資料 | 這張譜能不能用。 | 原始譜 |
| J2 對齊 | 辨認 half／integer 對稱點；完整涵蓋 half／integer 才設完初值跑 `auto_align`，否則沿用上一張的錨點或手動設定。 | 對齊結果 |
| J3 採樣 | 選盡可辨識的線，不必知道每條線是哪個躍遷；不另存猜測，search 不使用它，修改搜尋目標也超出當時範圍。 | 點疊在譜上 |
| J4 躍遷假設 | 猜躍遷、選搜尋資料庫與參數界線再擬合。 | 上述各圖 |
| J5 驗收 | 檢查模型曲線與資料點的配對。 | 疊圖，點依配到的躍遷上色 |
| J6 剔除 | 濾掉沒有躍遷能解釋的點或雜訊，不必退回單張譜補採樣；沒選以已發布點為底重採。 | 與 J5 疊圖對照 |

在 J2，僅用「設初值加 auto-align」會在覆蓋不足時失敗，而且辨認哪個對稱點像 half 或 integer 本身需要判圖。使用者當時提供這些線索：one-tone 平坦的對稱點通常是 integer，陡峭的通常是 half；two-tone 的 plasmon-like transition 有較平坦且約 4–6 GHz 的 `f01`，常見於 integer。變化快且約 0.5 GHz 的 fluxon-like `f01`，或約 3–7 GHz 的 `f03`、`f13` 等高階線若呈對稱反交錯圖案，則指向 half。判圖不另帶「線有沒有落在範圍內」的欄位，第一張沒有初值。使用者確認 `r_f` 是讀取腔頻率，sideband 是 qubit 躍遷頻率加減 `r_f`；`sample_f` 是 DAC／ADC 取樣頻率，mirror 是對 `sample_f` 的鏡像。

## 當時選定的 GUI 與工具行為

使用者選人與 agent 共駕，而不是 agent 獨占。兩邊都能做每一步，看同一狀態與同一張圖，同時只有 holder 可寫。當時沿用控制身份的設計，未在本篇重議。單一 holder 的現行 Measure 契約見 [ADR-0070〈Owner 與身份〉](../adr/0070-control-identity.md#owner-與身份)，不是舊 Fluxdep 的接管規格。當時 MCP 只能控制目前的譜，不能用名稱指定。只改成按名稱定址仍不夠：若只留一個編輯 context，切譜會清掉 agent 正編的點。故選逐譜保有草稿，也避免自動打開的 picker 被直接取消。Active 譜只控制畫面。11-20 後哪些 GUI RPC 會切頁，見[畫面跟隨討論](2026-11-20-fluxdep-gui-follows-agent.md)。

MCP 原先要涵蓋每一步 GUI 操作，並加上 MCP 專屬命令；最後改按上表所需的能力選工具。保留連線或開 GUI、列出／加入／移除譜、錨定、採樣、Export／Restore、Filter、擬合與查看結果，以及將擬合參數匯給 dispersive。其他 GUI 能力只留在 RPC。送某類命令就讓指定譜進入對應階段，不另設開啟互動的 MCP 動作、cancel 或 context ID；每個互動命令當時組裝兩次 RPC，先叫冪等的 open 再叫 command。錨定命令由使用者設計，其他能力照同一形狀安排。

| 階段 | 當時的命令 |
| --- | --- |
| 錨定 | `move_line(role, position, conjugate=False)`、`auto_align`、`finish` |
| One-tone 採樣 | `set_threshold`、`finish` |
| Two-tone 採樣 | `stroke`、`set_settings`、`undo`、`finish` |
| Filter | `stroke`、`set_min_distance`、`undo`、`finish` |

模式寫在參數裡，不補能由其他命令表達的動作。使用者考慮取消 `finish`。立即發布能讓 agent 少記一個狀態，但 owner 要把草稿當成已發布狀態，GUI 和 MCP 的語意也會分歧；每筆 stroke 還會使下游失效；用下一階段隱式發布在同一張譜內可行，但無法判斷跨譜的 Filter 或 fit 該提交哪幾份草稿。使用者以實作負擔為由保留 `finish`，沿用原有草稿模型，回覆附該判斷點的證據圖。判斷前本來就要取圖，保留 `finish` 不增加呼叫數。

### 回覆、等待與過期

使用者因 wire 當時只有 MCP 一個使用者，一度選在 GUI remote 投影中做摘要，後改判由 MCP 組裝基本 RPC。MCP 不另存業務狀態或重做驗證；可按需要求渲染。機械操作回計數、範圍和差量，不回點陣列。精確值讀匯出檔，測試直呼 controller，不另外提供 `detail="full"`。各回覆列階段、是否有未發布編輯、現值、發生變化的參數或點的 `changes`（`[before, after]`），以及失效的下游。工具描述帶 schema、minimum／maximum 和領域詞彙，不逐次重附。當時方案讓 `spectrum_load`、`spectrum_snapshot` 預設帶原始譜，證據圖的預設可覆寫。

工具由 24 個減為 14 個，lifecycle 另計。`project_info`、`project_setup`、`state_check` 入 connect；selection 快照入 `spectrum_list`；設參數、search 和 operation 合為 `fluxdep_fit`。資料庫參數改名 `search_db`，資料根改名 `data_root`。另加資料庫資訊查詢，列參數範圍、能階數與 flux 範圍。`auto_align` 與 search 由 MCP 輪詢 RPC 等到完成，不設上限；設定擬合參數和開始搜尋是一步。Export／Restore 只留採點後的 checkpoint，不含 Filter；Restore 遇同名譜即拒絕。

當時設計的依賴順序是對齊、該譜採樣點、Filter 遮罩、fit；不應用它推論後來本機 GUI 如何處理參數改動。Fit 記錄後任一上游改變都標過期，增減譜或改參數也一樣。設計保留舊結果並標明原因，但過期時不能匯出或回疊圖。Search 回平均殘差、各躍遷配到的點數及平均與最大殘差，以及大殘差點總數；J5 在圖上標出那些點，MCP 與 GUI Show tab 用同一渲染。使用者沒採用只列零匹配的躍遷，因為交錯處常會碰巧配上一兩點；也沒選在 Filter 的 selection 圖疊模型與標出大殘差點，因使用者暫時看不出用處。

## MCP 設計範式

這次曾把 RPC／MCP 分工、按判斷點選能力、只在判斷點回證據圖、共駕、用真實操作量測負擔等歸納為 GUI app 的 MCP 設計方法。當時有人建議寫成 ADR 或抽共用 helper，使用者先選只寫設計方法；當時的結論是把回覆和命令原則寫在規格，不寫進 ADR。結案計畫仍包含更新既有 [ADR-0075〈MCP 設計原則〉](../adr/0075-agent-interface-layers.md#mcp-設計原則)與 [ADR-0068 的現行 RPC／MCP 分工](../adr/0068-remote-transport.md#分層與連線)，不開新 ADR；後者當時擬把「由 GUI declarations 產生 pipeline tools」改為「組裝 GUI RPC」。那兩篇連結供查後來的共通規則，不是此處舊 GUI 命令的規格。當時 L3 草稿從「分析步驟由呼叫者驅動」改成由 agent 選順序、在宣告點判斷。這以[分層前案對 L1 與腳本判斷的分工](2026-10-12-agent-interface-layers.md#討論中使用者的判斷與修正)為依據。Fluxdep 被定為獨立、可選的跨實驗分析 app。這套早期範式要求每階段都由編輯命令加 `finish` 組成，切換顯示對象不取消其他對象的編輯。使用者對依流程依賴判定失效與品質仍不確定，暫不納入範式，只保留為 Fluxdep 的行為。

使用者另限制兩項推廣。長操作應先看 agent 能否影響進行中的結果；measure-gui Run 可查進度和提早停止，所以適合先回 token，而當時 fluxdep 的 auto-align 和 search 不需要。按依賴標過期只定成 fluxdep 行為，沒有列成普遍規則。第一版先做能力清單所需的命令與回覆，再依實際使用補功能。

完整判圖線索和反例放在可跨前端使用的 `measure_knowledge/experiences/fluxdep-fit-analysis/`，不讓程式 repo 依賴該知識庫。Skill 保留流程、完成條件、每步一行最小判準與一句知識庫入口，知識庫不在也能操作。

## 當時待驗證與修復

- Filter 遮罩當時按整個點雲的位置套用；即使點雲總數未變，點一換就會靜默套到錯的點。已安排改為按譜持有遮罩。
- `transitions` 類別 key 拼錯會被靜默略過，不進 search。修法已定，當時未排程。
- 改了對齊還能匯出 `params.json`，把舊 EJ／EC／EL 配上新錨點。預定由過期規則擋下。
- 大殘差門檻先用平均殘差三倍，規格仍可調。專案只用識別名稱，不帶路徑；參數格式等另一項重構。
- Server instructions 和 `run-fluxdep-gui` skill 預定按判斷點重寫。因控制身份及 GUI 互動重構都改 fluxdep GUI，原定等控制身份與負責按譜修復 Filter 遮罩的那批 GUI 互動重構都交付，再接上實作，也在該次更新兩篇 ADR。

依據版本見 frontmatter。當時互動 owner、遮罩和 fit 分別在 `lib/zcu_tools/gui/app/fluxdep/interactive.py`、`state.py`、`services/fit.py`，RPC 在該目錄的 `remote/`；躍遷在 `lib/zcu_tools/analysis/fluxdep/search_models.py`。當時的 `lib/zcu_tools/mcp/fluxdep/README.md` 與 `.agents/skills/run-fluxdep-gui/SKILL.md` 已刪。
