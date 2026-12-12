# 用 startup script 建立 entry 與 alias

**讀者：** lab-author、agent。用自己的 startup 建立 entry、選取 point，並讓表單從 alias 取得初值。

## 用 FTF kickstart 建立 entry

在 repo root 執行下列指令。把 `/absolute/my-ftf-project` 換成自己的絕對路徑，用獨立目錄避免改到原有專案。

```bash
mkdir -p /absolute/my-ftf-project
uv run --directory . --no-sync -- python -m apps.measure \
  --project-root /absolute/my-ftf-project \
  --script zcu_lab/kickstart/FTF/startup.py
```

等狀態列的 startup 結束，再確認目前 entry 是 `FTF`，point 是 `initial`。[FTF kickstart](../kickstart/FTF/README.md) 不連 SoC 或 device，也不安裝模擬環境。它不提供 module library 或校準完成的量測輸入，建好 entry 不代表可以 Run。

`--project-root` 指向既存的絕對目錄。它只改資料根目錄，不改程式碼與腳本的定位。省略時使用 repo root。

如果改用 Measure MCP，向 [`connect` tool](../../lib/zcu_tools/mcp/measure/README.md#startup-scripts) 傳入這組參數。把兩個絕對路徑換成自己的位置，不要同時用兩個 GUI 操作同一份 entry。

```json
{
  "launch": "new",
  "script": "/absolute/repo/zcu_lab/kickstart/FTF/startup.py",
  "project_root": "/absolute/my-ftf-project"
}
```

這是 MCP tool 的參數，不是 Python 函式呼叫。`launch="new"` 要求啟動新 GUI。Attach 不重跑 startup，且帶 `script` 或 `project_root` 會報錯。Connect 回覆只表示 RPC 已就緒，仍要等 startup 完成。

## 先分清 startup 與 entry

Startup 是定義 `startup(ctx)` 的可信 Python 檔。Measure 在視窗顯示後於背景執行，狀態列顯示進度，完成前暫停 Run。腳本透過 [`StartupContext`](../../lib/zcu_tools/gui/app/measure/startup_context.py) 的 `ctx.setup` 建立或開啟 entry，再透過 `ctx.context` 加入元件或保存 alias rows。只有需要 point 時才選取。可用能力與例外行為見 [ADR-0064〈Measure 啟動腳本〉](../../docs/adr/0064-process-startup.md#measure-啟動腳本)。

Entry 保存一組實驗參數與結果。開啟 entry 後就使用 global 的 `parameters.yaml`、`library.yaml` 和 `aliases.yaml`；選取 point 時整組換入，不逐名稱回退 global。新 point 預設從 global 複製文件，之後編輯 global 不會更新既有 point。見 [entry 文件與 seed](../../lib/zcu_tools/resources/entry/README.md#文件與-seed)。Startup 操作這些資源，不是 entry 的檔案格式。

[`FTF/startup.py`](../kickstart/FTF/startup.py) 初次先建 `FTF`，把相鄰的 [`entry-template.yaml`](../kickstart/FTF/entry-template.yaml) 中的元件加入 global，再建立並選取 `initial`，最後存入該 point 的 alias 表。

`--script` 只執行指定腳本，不會先還原上次 session。需要先還原時，在自己的腳本中 import 並呼叫 [`zcu_tools.gui.app.measure.default_startup.startup`](../../lib/zcu_tools/gui/app/measure/default_startup.py)。`--clean` 略過全部腳本，不能和 `--script` 同用。見 [ADR-0064〈保存與關閉〉](../../docs/adr/0064-process-startup.md#保存與關閉)。

## 修改自己的 entry-template

在 repo root 把兩份檔案複製到同一目錄，再編輯副本：

```bash
mkdir -p /absolute/my-startup
cp zcu_lab/kickstart/FTF/startup.py \
  zcu_lab/kickstart/FTF/entry-template.yaml /absolute/my-startup/
```

把 CLI 的 `--script` 或 MCP 的 `script` 改成 `/absolute/my-startup/startup.py`。腳本依自身檔案位置找 YAML，不依 shell 的目前目錄。若改 entry 名稱或第一個 point label，把建立和重開分支的名稱一起改掉。

改 [FTF 範本](../kickstart/FTF/entry-template.yaml) 時，保留外層和內層各自的 header：

| 位置 | 怎麼填 |
| --- | --- |
| 外層 header | `format: zcu.entry-template`、`format_version: "1.0"`。 |
| `components` | 以 `Q1`、`Q2`、`coupler`、`R1`、`R2`、`MG12` 等名字整理元件。每項的 `kind` 選擇已註冊 model，由該 model 驗證其他欄位。 |
| `MG12.wiring` | `gen_ch: 1`、`ro_ch: [1, 2]`，ADC 清單逐項對應 `MG12.resonators: [R1, R2]`。列表不等長會在載入時報錯。 |
| 單 tone 接線與頻率 | R1、R2 自己的 `wiring.ch: 0`、`wiring.ro_ch: 0` 是單 tone 接線，不是 mux ADC。Qubit 的 `freq` 保留 null，接線不代表已知量測頻率。 |
| `aliases` | 填完整的內層文件，含 `format: zcu.aliases`、`format_version: "1.0"` 和另一層 `aliases` mapping。Mapping 保留列順序及原始字串，不先解析軟連結。 |

格式與載入限制見 [可攜 entry 範本](../../lib/zcu_tools/resources/entry/README.md#可攜-entry-範本)。需要新 kind 時，先依 [component 教學](01-components.md) 註冊。

## 綁定 alias rows

先決定哪一列應該跟著 qubit 切換。FTF 的 `qubit` 和 `qubit1` 都填具體名稱 `Q1`。要跟隨 `qubit` 的是下一列 `resonator`：

| Alias | Value | 改綁 `qubit` 時 |
| --- | --- | --- |
| `qubit` | `Q1` | 目前直接指向 Q1。 |
| `resonator` | `$qubit.resonator` | 先取得 Q1 的 `resonator` 欄位，解析為 R1。改綁後跟隨該欄位。 |
| `qubit1` | `Q1` | 仍指向 Q1。 |

欄位連結只能引用前列，不能指向自己或後列。不要把 `qubit1` 寫成裸 `$qubit`。Alias 表只接受像 `$qubit.resonator` 的欄位連結，表單 expression 才能直接讀裸 `$alias`。完整語法見 [global 與 point alias 表](../../lib/zcu_tools/resources/entry/README.md#global-與-point-alias-表)。

在 Python 中，從 `zcu_tools.resources.entry.alias_table` import [`AliasRow`](../../lib/zcu_tools/resources/entry/README.md#aliasrow) 和 [`AliasTable`](../../lib/zcu_tools/resources/entry/README.md#aliastable)。建立 row 只保留輸入；建表時才驗整組語法。建表的語法錯誤是 `zcu_tools.resources.entry.errors` 的 [`AliasSyntaxError`](../../lib/zcu_tools/resources/entry/README.md#aliassyntaxerror)；GUI session 入口將它轉成 `InvalidInputError(alias_invalid)`。

```python
from zcu_tools.resources.entry.alias_table import AliasRow, AliasTable

rows = (
    AliasRow("qubit", "Q1"),
    AliasRow("resonator", "$qubit.resonator"),
)
table = AliasTable(rows)
```

建表不解析元件、不保存檔案。要在自訂 startup 保存，將 rows 交給 [`StartupParameters.apply_alias_rows`](../../lib/zcu_tools/gui/app/measure/startup_context.py)。不必手動建表，該入口會驗證。下面的獨立範例要求 `my-entry` 已存在，`Q1` 是之後要使用的元件名：

```python
from zcu_tools.gui.app.measure.startup_context import StartupContext
from zcu_tools.resources.entry.alias_table import AliasRow

rows = (AliasRow("qubit", "Q1"),)


def startup(ctx: StartupContext) -> None:
    ctx.setup.open_entry("my-entry")
    ctx.context.apply_alias_rows(rows)
```

`apply_alias_rows(rows, *, point=None)` 預設保存 global 的 `aliases.yaml`，不必建立 point。要寫 `initial`，先選取它，再明傳 `point="initial"`。傳入不是目前 focus 的 label 會被拒絕。未開 entry 時回報 `no_context`，不暫存 rows 或自動建立 entry。保存 alias 不建立元件，也不連硬體。若要保留先前編輯的表，不要每次啟動都重套 rows。見 [context 與 Run snapshot](../../lib/zcu_tools/gui/session/README.md#contextsession-environment-與-run-snapshot)。

## 在表單確認新的初值

先在 FTF 開啟 flux 表單，確認 Open 或 Defaults 從 `$qubit.flux_dev` 得到 `f1_bias`，不需要裝置 alias。再到 Inspect 的 Aliases 頁，選 Destination `initial`。把 `qubit` 的 Value 改成 `Q2` 並按 Enter。有效編輯立即保存，沒有另一個 Apply 按鈕。

此時 `resonator` 解析成 `R2`，`mux: MG12` 不受影響。已有的 tab 不會更新 input。重新開啟 tab 或按 Defaults，表單才從 Q2 的 `flux_dev` 取得 `f2_bias`。元件的 source 欄位和表單的裝置名稱都不會連線或建立 device。Alias rows 也不替 [`Template.bindings`](../v2/measure-authoring.md#目錄佈局) 填入模板佔位符。

Inspect 的 Destination 選 Global 時只編輯 global 表，即使目前已選取 point。切到另一個 point 會載入那個 point 的表，缺檔即空表，不回退 global。

## 關閉後再開一次

正常關閉 GUI，再用同一個 project root 和同一份 FTF startup 啟動。腳本只重開 `FTF` 並選取 `initial`，不重讀 YAML 或覆寫已改的元件與 alias。改 entry-template 只影響新建時的 seed。要測新的範本請換一個 project root；要修改已有資料，請在目前 point 明確編輯。

若 `initial` 不存在或 entry 不完整，腳本會報錯。GUI 保留已完成的操作，不回滾，也不改跑預設腳本。先按錯誤訊息檢查資料，再決定修復或另建專案。

要安裝離線 SoC 與 devices，另用 [FTF 模擬 startup](../simulation_envs/FTF/README.md#建立-entry-與啟動)。本篇的 kickstart 不需要模擬環境。
