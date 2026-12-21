---
date: 2026-10-21
status: active
superseded_by: null
related:
  - docs/adr/0075-agent-interface-layers.md
  - docs/adr/0068-remote-transport.md
  - docs/adr/0072-module-boundaries.md
  - docs/discussions/2026-10-16-recipe-workflow-yield-vs-async.md
  - docs/discussions/2026-10-21-three-role-protocol.md
  - zcu_lab/recipes/README.md
  - lib/zcu_tools/mcp/measure/README.md
basis:
  - "repo@2a8a67b71：zcu_lab/recipes 22 個 recipe，RecipeDefinition 手寫 input_schema，mux 系列以 library／inline／overrides 三清單輸入"
  - "設計稿與 prototype（schema 投影、t1／mux_t1／singleshot_ge 改寫版、22 recipe 統計）為研究工作檔，未入庫；結論與參考實作寫在本文"
---

# Recipe 介面重設計：作者定義輸入與回覆（generator 介面已取代）

## 結論

2026-10-21，使用者把 recipe 定位為操作 GUI tab 的腳本，不再限制輸入少或只跑一次實驗。作者可以串多個 tab；輸入從作者的型別宣告產生，回覆報告也由作者定義。當時選擇把 Wait／Ask generator 驅動與 GUI 便利層分開，避免引擎理解實驗。Generator 作者介面後來由 [ADR-0095〈Async 協作與控制命令〉](../adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)的 coroutine 取代；[ADR-0075〈Agent 介入點〉](../adr/0075-agent-interface-layers.md#agent-介入點)說明定位與分工。下表的顯式註冊由 [ADR-0075〈用路徑執行 recipe〉](../adr/0075-agent-interface-layers.md#用路徑執行-recipe)取代。

## 為什麼重做宣告

在基準 commit，22 個 recipe 共 3,952 行，每檔約四成是手寫 JSON schema 和 summary 宣告。相同參數出現在簽名、docstring、schema 和 summary 四處，`t1` 用 noqa 容忍十個參數。單 qubit recipe 只開放作者選定的欄位，想多改一個純量就得降到 L1；mux recipe 雖把輸入分為 library、inline 和 overrides 三份清單，三者都要 agent 先知道 Form path，實際上仍在做 L1 的欄位操作。使用者問這樣寫是否足夠簡潔和靈活。

| 取捨 | 當時的採用方案與理由 |
| --- | --- |
| 一份輸入宣告 | 用 pydantic `FormModel` 投影 MCP schema、欄位說明及驗證，不手寫 JSON，也不另發展 dataclass 路徑。Workflow 的 plan 和 tunables 已用 FormModel 與 `Annotated`；GUI Form 和 MCP schema 是同一種宣告的兩種投影。 |
| 欄位型別 | 作者用 `str`、`int`、`float`、`Literal`，只對 recipe 自有語意加約束；不用 `NonBlank` 等別名重驗 Form 已驗的 ref 或 expts。 |
| 選填欄位 | 採 `T \| None`，None 保留 GUI 值。清空沒有需求，必要時走 L1；`Given[T]` 的 MISSING／None／有值三態會滲入 helper 型別，保留日後按需相容擴充的做法。`model_fields_set` 加 `set_given` 或 `given()` 也不採用，使用者想要一行明寫一個欄位。 |
| Overrides | 不放在含 `target`、`reuse_tab_id` 的框架基底；各欄位的意義由作者定。便利層供應 `FieldEdit`、`tab.apply`，輸入不設框架基底，不用者可不宣告。當時 value 用不加 tag 的 `{"expr": ...}`、`{"library": ...}` 或 `{"inline": ...}`；只有要把 recipe inputs 畫成 GUI 時才需要 tagged envelope。 |
| 註冊 | `@recipe(name, description)` 比照 `@workflow`，不再另寫 `DEFINITION = RecipeDefinition(...)`；沿用顯式註冊（basis commit 當時在 [Recipes](../../zcu_lab/recipes/README.md) 的〈宣告與註冊〉）。去掉只供 `recipe_guide` 用的 adapter 參數，因多 tab 不能用單一 adapter 代表；[指南查詢](../../lib/zcu_tools/mcp/measure/operations.md#setup-工具)改以 adapter 為單位。 |
| 回覆 | 作者回傳小型 report model；引擎用 `RecipeOutcome(status, report, runs)` 包裝，依 generator 的結束方式定 status。不再宣告 `summary_parameters`、`summary_estimates`。 |

## 驅動與便利層

底層只推進 [Wait／Ask 協定](2026-10-21-three-role-protocol.md)，不知 GUI、Form 或實驗語意。上層包裝 measure GUI RPC，提供有型別的 Form `read`、`set`、`select`，泛用 `call`，和 run、analyze、save raw、ask writeback 等 helper。Tab 不暴露 `use_library`、`set_sweep` 或原型的 `require_calibrations`；Form 當時已移除實驗詞彙，tab 也就留 Form 的 ref 概念；`choose_frequency`、`require_pi` 等實驗 helper 留在當時的 `zcu_lab/recipes/helpers.py`。

當時多數收尾都有 run、save、primary analyze、ask、accept。方案選用 `analyze_steps`、`ask_writeback` 合併相鄰步驟，不維持約 20 行都手寫，也不做隱藏取消點的整段 helper。使用者認可 `ask_writeback` 的便利層定位。取消也沒改用例外，以免推翻 10-16 交付具名 status 的裁定；[10-16 generator 比較](2026-10-16-recipe-workflow-yield-vs-async.md)說明有型別 helper 的背景；舊方案如何交付取消結果見 [10-22〈Recipe 取消〉](2026-10-22-workflow-single-generator.md#recipe-取消)。命名採 `run`、`analyze`，不再用已由 `yield from` 表達的 `_step`。截至當時，22 個 recipe 都在取消時直接 return。當時的統計列了 16 個典型收尾、2 個有多個 post 段、4 個不問寫回、1 個只 preview。

## 參考實作

當時比較的 T1 草圖約 60 行，基準版 179 行。以下節錄示範主分析直接由作者等待，再問寫回；不是 `analyze_steps` 的規格，也不是接替後的呼叫方式。草案的 `t1(session: RecipeSession, inputs: T1Inputs) -> RecipeGenerator[T1Report]` 以激發態衰減量 T1。`T1Inputs.target` 是 qubit alias，省略或傳 null 都用 GUI focus；`reuse_tab_id` 是要 Reset 的 idle `twotone/t1` tab 的 ID，省略為 None。作者用 `open_tab(..., aliases={"qubit": inputs.target}, reuse=inputs.reuse_tab_id)` 明傳角色，不把整個 inputs 傳給開 tab。Readout 和已校準 π pulse 的 ref 是預設 None 的可空 library key；`reset_ref` 收 library key 或預設的 `"off"`，由 `select_or_disable` 處理。將 `$resonator.freq` 作為校準參照交給 `choose_readout_frequency`，π pulse 用 `require_pi(tab, inputs.pi_ref)`。`max_delay_us` 是延遲掃描終點（微秒），`points` 是延遲取樣的點數；`reps`、`rounds` 也為整數，四欄預設均為 None。`T1Report` 也是 FormModel，`t1_us`、`t1_err_us` 為預設 None 的可空浮點數，`writeback_applied` 為預設 False 的布林值。

```python fragment
result = yield from tab.run()
if result.cancelled:
    return None
tab.save_raw()
fit = yield from tab.analyze("primary")
if fit.cancelled:
    return None
answer = yield from tab.ask_writeback()
if answer.accepted:
    tab.accept_writeback(answer.items)
return T1Report(t1_us=fit.result.t1, t1_err_us=fit.result.t1_err,
                writeback_applied=answer.accepted)
```

Agent 看到的是 Ask 的問題及作者回傳的 report。`ask_writeback()` 只取 `tab.writeback_proposal()`，再透過 `yield from` 委派給 `session.ask(WritebackQuestion(proposal))`；不自己套用。作者可先篩 proposal、依條件不問直接接受，或自行組問題。

## 當時未決

現行 lab 的輸入基底與報告欄位見 [Recipe〈宣告〉](../../zcu_lab/recipes/README.md#宣告)，helper 和 KEEP／null 見[〈作者可呼叫的操作〉](../../zcu_lab/recipes/README.md#作者可呼叫的操作)；框架入口、override 形狀與完整狀態另見 [Measure MCP〈共用輸入與自訂步驟〉](../../lib/zcu_tools/mcp/measure/execution.md#共用輸入與自訂步驟)及[〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。

當時預計多 tab 回覆按序列 tab、adapter、run_id，status 顯示目前在第幾個 tab。預設 status/report/runs 與 `status(execution, detail="full")` 的細節切分，要等 mux 使用測試；同一次測試要整理七個 mux recipe 的具名參數與推導。第一版不提供 `session.context.write(...)` 寫 proposal 外的值。基準行數和草圖來自 frontmatter 所列的未入庫研究檔。作者宣告的後續取捨分見 [11-20 的 overrides](2026-11-20-logical-cfg-paths-and-overrides.md#當時選定的-tab-與-override-契約)與 [two-qubit 開 tab 欄位](2026-11-20-two-qubit-recipes.md#角色由-recipe-宣告)。
