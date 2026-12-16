---
date: 2026-10-13
status: active
superseded_by: null
related:
  - docs/adr/0073-measure-form-derivation.md
  - docs/adr/retired/0012-cfgbuilder-value-layer-fluent-assembly.md
  - docs/adr/0065-cfg-editing.md
  - docs/adr/0072-module-boundaries.md
basis:
  - main@bc244c544（討論起點，2026-10-12）
  - main@553ac802f（撰寫時）
---

# Measure 表單改從 core cfg 推導

## 結論

當時選擇從 core 的 Pydantic cfg 推導表單，不再由 adapter 用 builder 重抄形狀。欄位說明用 core 的 `Annotated[..., FieldMeta]`，各實驗在 `form.py` 用與 cfg 對齊的樹放初值和覆寫。Adapter 仍是黑箱，只有外部形狀和 core 不同才明寫轉換。[ADR-0073〈Adapter 是黑箱〉](../adr/0073-measure-form-derivation.md#adapter-是黑箱)記現行的轉接責任；當時提議以 `extras` 宣告外部格式和 core 的差異，並用具名 `lower` 明寫轉換；這兩項和生成器的 `fallback` 都已退役。現行分工見[〈Form 的形狀與初值〉](../adr/0073-measure-form-derivation.md#form-的形狀與初值)。

## 為什麼不再改 builder

原題是如何搬移 seeds。使用者指出 seed 和 builder 是同一件事的兩面，都可以帶實驗知識。真正的問題是看了實驗模組，還是不知道表單長什麼樣。替 builder 加 `describe()`、收斂 23 個直接呼叫 `.field` 的宣告，或把預設值資料化，都還是維護兩份形狀。

52 個有 `cfg_definition` 的 adapter 中，只有 5 個的外部形狀不同於 core，且都只在 `super()` 後翻譯一個欄位。Core 約十種欄位型別也都對得到既有的 spec 型別。提案因此反轉預設：形狀預設等於 core，偏差明寫。使用者確認黑箱不等於內外形狀必須不同。舊 builder、seeds 和 spec helpers 的測試有 1,285 行，會隨舊機制退役；使用者接受把原訂的合成測試縮成機械搬移。

欄位說明可放 adapter overlay 或 core。作者以整個實驗為維護單位，使用者偏向放 core；判準是 MCP 的 schema 描述是否用得到。當時選 `zcu_tools.cfg_model` 放 `FieldMeta`，讓 program 也能用。若 core 從 `experiment.cfg_editing` 引用它，會間接依賴 `gui.cfg`，違反 C15。

## 初值要能覆寫巢狀欄位

推導後，原來的角色表只需保留新建 module 的範本。為免 52 個 adapter 各傳一次目錄，改由組合根注入。範本以 qubit／resonator alias 為參數，預備多 qubit。通用 path 對應不好讀，改用 lab 的 `pulse()`、`ro()` 小工具建立對應，讓 trigger offset 的預設看得見。

提案比較了三種初值寫法：

- 放進 core 的 `Annotated`：使用者擔心個別實驗還得覆寫 module 裡的欄位。
- 角色縮成槽位或範本，去掉 init 模式：使用者認為最值得試。庫裡找不到槽位時，使用者要求不能只標 Invalid，於是加回 `fallback=Template(...)`。
- 另寫資料檔：使用者認為適合已有多個檔案的實驗，但不值得加專用解析。保留為日後可換的語法。

最後採第二種的語意，初值用 Python 字面值寫成樹。使用者要求確認複雜預設、`dev` 預設與是否獨立放 `form.py`。Singleshot 的 confusion matrix 是分析時從參數讀的，不是表單預設；舊 `custom` seed 不讀 context，只回運算式字串，`Expr` 足以表達。三種既有裝置預設可由 `str`／`str | None` 加 `AliasName` 表達。使用者接受方案並要求記下 `form.py` 慣例。未入庫的原型用真實 `PROGRAM_SHAPES` 和 spec 型別推導 twotone/freq 與 onetone/flux_dep，和舊 builder 比對只剩三項已知差異。

## 裝置直接寫具名欄位

Device snapshot 已另存 `/device`，儀器也改為直接操作 driver。使用者否決讓 core 宣告角色再作為 `RunContext` 的 key：core 只宣告實驗，不知道 GUI、MCP 或 Notebook 的包裝。當時選擇把 `dev` 袋子換成具名欄位，由 adapter 解析 alias，連 GUI 的 `flux_dev` 初值也填 direct 名稱。改成額外 run 參數會另需 provenance。使用者不要遷移舊 `dev`，理由是改版後還沒有實驗在用。[ADR-0073〈Core 使用具名裝置欄位〉](../adr/0073-measure-form-derivation.md#core-使用具名裝置欄位)記現行直接裝置名稱的分工；[退役 ADR-0012](../adr/retired/0012-cfgbuilder-value-layer-fluent-assembly.md)記的是舊 builder，不是裝置遷移規則。

## 留下的問題

當時還要定 `list[...]` 的推導與 mux 多 qubit 的顯示。遷移也要逐實驗確認 `Slot(copy=True)` 複製庫中 module 後再套 `set` 是否合適，因為舊角色 seed 是新建 blank。原型沒有接上 `TemplateCatalog` 或 library 槽位。
