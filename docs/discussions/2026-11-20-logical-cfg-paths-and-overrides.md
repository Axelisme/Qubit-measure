---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-10-21-recipe-interface-redesign.md
basis:
  repo:
    main: 0d871cbd5
---

# Agent 只用 logical cfg 路徑；recipe overrides 支援 value、select、command

## 結論

2026-11-20，使用者選擇只給 agent 一套省略 GUI 表單包裝層的 logical cfg 路徑，並讓 recipe overrides 和 tab 一樣能設值、選選項、執行命令。Overrides 由各 recipe 宣告，不放框架基底。當時公開讀取仍留 `tab.get_cfg` 例外；這項例外及當時的 tab 讀寫工具後來由[共用草稿工具](2026-12-15-agent-draft-tools.md)取代，沒有推翻單一路徑或作者宣告 overrides 的取捨。

## 兩套路徑使同一件事有兩種寫法

一次 two-qubit CZ 任務後，發現 `rpc_list` 同時列 canonical 方法和 logical 方法。前者的 model-field 路徑含表單生成的 inline 包裝層，後者省略它。Agent 容易選錯方法；`tab.read_elements` 甚至用 canonical 指目標、logical 指 `fields`。當時 override 也只能設值，換 waveform style 得用會跑 converter 的 select，不能在 recipe 輸入做到。

只改文件約需 30–60 行，但 catalog 仍讓 agent 看見兩套路徑。只保留 tab 的 logical 路徑與讀取、設值、選選項、執行指令四類動作，並修 `read_elements` 估計要 30–70 行程式和 50–100 行測試，卻仍要改用 `tab.select_recipe_option` 才能換 style。使用者要求降低操作與實作負擔，保留擴充性，選再讓 override 支援 select 和 command，讓操作一致；估計在收窄版上另加 65–230 行程式、60–140 行測試，42 個 recipe 都要改。

## 當時選定的 tab 與 override 契約

- Agent 看到 `tab.read_recipe_field`、`tab.read_elements`、`tab.edit_recipe_fields`、`tab.select_recipe_option`、`tab.run_recipe_command`、`tab.check_recipe_ready`。`read_elements` 的目標與回傳 row 全改 logical。當時 ADR-0068 將 `tab.run_cfg_command` 列為公開方法，remote README 將 describe 和 edit 定為 canonical；使用者改將這三個方法收為內部，套用既有 internal 機制：catalog 不列，GUI 內部仍 dispatch。
- 盤點發現當時的 logical 讀取入口已能提供和 `tab.describe_cfg` 相同的單層 metadata，但還不能讀整表 diagnostics，故保留 `tab.get_cfg` 為唯一公開的 canonical 讀取。查公開與內部 method 的區別見 [ADR-0068〈Method 與一致性〉](../adr/0068-remote-transport.md)。
- 每筆 override 用 path 加 `value`、`select`、`command` 之一。例如當時以 `{"path": "modules.cz", "select": "Inline: cosine"}` 切 waveform style。`select: null` 可清空可清的 selector；`command` 接受欄位宣告的任何指令。沿用 ADR-0079 和 form adapter 的 selector、command 和 logical path，不新增 owner 層機制。
- `RecipeTab.apply_overrides` 依序套，失敗報 `overrides[i]` 和 path，已套用的保留。回復整串需另做 tab 快照和還原，估計 50–100 行；原本各 value 各一筆 RPC 也不原子。先改分支內欄位再選分支，可能先失敗或讓 converter 丟掉值，順序由作者或 agent 負責。

使用者一度考慮將 overrides 當中性欄位留在 `RecipeInputs`，後決定遵循 [10-21 的作者輸入裁定](2026-10-21-recipe-interface-redesign.md)：lib 只給 `Overrides` 和 `apply_overrides`，42 個 recipe 各寫 `overrides: Overrides`。既能有慣例也不需放寬基底責任。規則見 [ADR-0075〈Agent 介入點〉](../adr/0075-agent-interface-layers.md)。

當時 ADR-0065 談 recipe 經 canonical 讀表單的文字已過時，ADR-0073 提到該讀取方式的 recipe 段也只是建議。依據是基準版的 `lib/zcu_tools/mcp/measure/recipe_api.py`、`lib/zcu_tools/gui/app/measure/remote/method_entries/tab.py`、`lib/zcu_tools/gui/form_adapter/_logical.py` 與當時的 measure MCP 和 remote README；盤點及驗證工作檔未入庫。

## 後記

使用者 2026-12-05 取消 `tab.get_cfg` 的公開 canonical 例外，並將 snapshot 與 overrides 的欄位路徑改用陣列，見[持久文件與路徑裁定](2026-12-05-agent-edit-contract.md)。12-15 的[草稿工具紀錄](2026-12-15-agent-draft-tools.md)列出 `draft_read` 如何接替 `tab.get_cfg`、哪些工具退場，以及哪些實作細節未經使用者覆核。當時 GUI 內部的 canonical 方法與 RecipeTab 作者 API 不因更換 tab 工具而變。
