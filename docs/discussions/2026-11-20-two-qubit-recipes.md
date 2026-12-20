---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-20-logical-cfg-paths-and-overrides.md
basis:
  repo:
    main: 4b13489c5
---

# Two-qubit MCP recipes 的首版範圍與輸入

## 結論

2026-11-20，使用者為首版選七個 two-qubit recipe，每個實驗一個工具，每次一輪，下一輪仍由 agent 看結果決定。名字沿用 `two_qubit_` 前綴。使用者也移除共通基底裡的 `target` 和 `reuse_tab_id`，讓作者按需宣告。現行輸入分工及當時移除兩欄的依據見 [ADR-0075〈Agent 介入點〉](../adr/0075-agent-interface-layers.md#agent-介入點)。其中「每個實驗一個工具」由 [ADR-0075〈用路徑執行 recipe〉](../adr/0075-agent-interface-layers.md#用路徑執行-recipe)取代，改成每個實驗一個 recipe 檔。

## 為什麼先做七個單輪 recipe

11-19 的 FTF CZ 任務手動串了七個 adapter，開 11 個 tab 並發 42 次 Run、40 次欄位編輯、30 次 Save。這些是 tab RPC 次數，不是有效量測或成功存檔筆數；原始量測調查未入庫。`cz_amplitude` 在同一 tab 就 Run 了 17 次。每輪怎麼改頻率、增益或脈衝長度都要看上一輪，Recipe 要減少重複操作，但當時沒有可寫成程式的跨實驗轉移條件。

- 四個基本入口是 `cz_amplitude`、`rb`、`local_z`、`conditional_phase`。使用者另選 `rb_heralded`、`conditional_phase_heralded`、`constructive_phase`，供下一次 CZ 重做量雙線相對相位，以 heralded IRB 的 20 個 seeds 比較單線、雙線，並量 heralded conditional phase。
- 沒選把其餘 `chevron`、`conditional_spectroscopy`、`idle_zz`、`joint_readout`、`cz_optimize` 一次全做。這五個未在 11-19 使用，也不在下一次重做規劃。
- 一輪是 Run、Analyze、有提案才問 writeback，再 Save。需要下一輪時可傳 `reuse_tab_id` 重用同 adapter 的 idle tab。不做把 conditional phase、CZ amplitude、local Z 和 RB 串在一起並自選下一步的工具。基準版 43 個 recipe 也各對應一個實驗。

## 角色由 recipe 宣告

原共通 `RecipeInputs.target` 只是一個字串，two-qubit Reset 卻要在同一個 tab 選 `f1`、`f2`、`coupler`、`mux`。本來就是 recipe 將 alias 對照表傳給 `open_tab`，框架不讀 `inputs.target`，所以沿用 [overrides 的作者宣告先例](2026-11-20-logical-cfg-paths-and-overrides.md#當時選定的-tab-與-override-契約)。單目標維持字串，two-qubit 可用 `target: {"f1": "Q3", "f2": "Q5", "coupler": "C0", "mux": "MUX2"}`；未填或 null 的角色沿用全域 alias。既有 43 個 recipe 加宣告，輸入 schema 不變。

若另加 `roles`，schema 還會留下無用的 `target`；若只用全域 alias，每次換目標都要先改全域設定。使用者追問原基底內容，得到 `target`、`reuse_tab_id` 和共通驗證、略值規則的答覆。基準版 `RecipeInputs` 拒絕未知欄位和非有限數值；實驗欄位省略用 KEEP 保留 Form 值、null 則清空或停用可空欄位。兩個開 tab 欄位例外：略過或填 null 時使用全域 aliases 或開新 tab。Agent 原建議保留各處傳法一致的 `reuse_tab_id`，使用者要求也移出；需要重用的 recipe 可自行宣告。

## 先命名，不擴充自動流程

使用者選 `two_qubit_` 加實驗 key 末段，例如 `two_qubit_rb_heralded`。前綴避免日後和單 qubit 的 `rb` 撞名。保存靠 tag 辨認實驗，改工具名只改宣告和文件。若先定整批 two-qubit 命名，會把尚未安排的工作拉進首版；若等排程，又會耽誤 CZ 重做。當時留待命名工作一起核對，也未定跨實驗的自動決策。

現行工具名稱與實驗對照見 [Two-qubit recipe guide](../../zcu_lab/recipes/two-qubit-guide.md)，含兩個已改用 `heralded_` 前綴的入口；[Two-qubit registry 清單](../../zcu_lab/v2/README.md#two-qubit-實驗清單)只列 `two_qubit/`；另查 [heralded 新工具名、入口及舊 Native tag](../../zcu_lab/v2/heralded/README.md#開新-tab-與載入搬移前的結果)。兩表都不是首版 recipe 名單。43 個 recipe 的數量依基準版 `zcu_lab/recipes/__init__.py`；overrides 討論的 42 個用的是不同基準。上文角色名稱是當時輸入，現行多角色 JSON 見 [CZ amplitude 的呼叫範例](../../zcu_lab/recipes/two-qubit-guide.md#two_qubit_cz_amplitude)，框架共通的輸入與重用條件見 [Measure MCP〈共用輸入與自訂步驟〉](../../lib/zcu_tools/mcp/measure/README.md#共用輸入與自訂步驟)。
