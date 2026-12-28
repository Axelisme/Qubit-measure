# 新增實驗與 GUI 表單

**讀者：** lab-author、agent。複製並註冊實驗，接上 core、Form、GUI adapter 與 operator guide。

這篇把 [twotone/power_dep](../v2/twotone/power_dep/) 複製成 `twotone/power_map`。
新實驗仍量測 qubit drive gain 對頻譜的影響，先用不同的名稱完成註冊，再改量測內容。
你會改五個 leaf 檔案，最後把 adapter 加進 [definitions.py](../definitions.py)。
不需要讀框架原始碼。各檔案的責任見 [adapter 目錄佈局](../v2/measure-authoring.md#目錄佈局)。

## 1. 複製 leaf package

在 repo root 執行：

```bash
cp -R zcu_lab/v2/twotone/power_dep zcu_lab/v2/twotone/power_map
```

下文的檔名都指新目錄。保留原目錄，原本的 `twotone/power_dep` 會繼續使用原 adapter。
先檢查以下清單，再逐檔修改。型別改名時，同步修改 import、型別參數與建構呼叫。

| 檔案 | 要改的位置 | 完成後的狀態與契約 |
| --- | --- | --- |
| `core.py` | cfg、Result、experiment 類別、`RUN_SPEC`、`run`，以及是否需要 `analyze` | 核心與持久化名稱獨立，見 [新 experiment 檢查清單](../v2/experiment-authoring.md#寫新-experiment-時的檢查清單)。 |
| `form.py` | `PowerCfg` import、Form 型別、初值樹、角色引用、Template／Slot | Open／Defaults 能建立新 cfg 的輸入樹，見 [Form 與固定來源](../v2/measure-authoring.md#目錄佈局)。 |
| `gui.py` | core import、RunRecord alias、Adapter 值與選填分析／writeback | GUI 能建立核心並配對同次 cfg／Result，見 [GUI ownership](../v2/gui-contracts.md#ownership)。 |
| `guide.md` | 量測目的、必要校準、操作、結果判讀、writeback | operator 能知道何時能 Run，見 [operator guide 約束](../v2/measure-authoring.md#operator-workflow-guide-約束)。 |
| `__init__.py` | package 說明，若有 exports 也要更新 | import package 不啟動 GUI 或量測，見 [實驗目錄佈局](../v2/experiment-authoring.md#目錄佈局)。 |

## 2. 在 core.py 定義資料與量測

把 `PowerResult`、`PowerCfg`、`PowerExp` 改名為 `PowerMapResult`、`PowerMapCfg`、`PowerMapExp`。
Cfg 繼承 `ConfigBase`。Module 與掃描欄位放在頂層，不加 Modules／Sweep group：

```python
from typing import Annotated

from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.program.v2 import Pulse, Readout, Reset, SweepCfg


class PowerMapCfg(ConfigBase):
    reset: Reset.Cfg | None = None
    qub_pulse: Pulse.Cfg
    readout: Readout.Cfg
    gain: Annotated[SweepCfg, FieldMeta(unit="a.u.")]
    freq: Annotated[SweepCfg, FieldMeta(unit="MHz")]
    reps: Annotated[int, FieldMeta(unit="count")] = 1
    rounds: Annotated[int, FieldMeta(unit="count")] = 1
    relax_delay: Annotated[float, FieldMeta(unit="µs")] = 1.0
```

這段示範頂層型別與單位，複製的 power map 仍需保留其他實驗欄位。
Run 明傳 builder 的 reps／relax_delay，acquire 明傳 rounds。
完整組合方式見 [v2 cfg 慣例](../v2/experiment-authoring.md#v2-cfg-組合慣例)。

這次不改資料形狀。`PowerMapResult` 保留 `gains`、以 MHz 表示的 `freqs`，
以及 shape 為 `(Ngain, Nfreq)` 的 complex IQ `signals`。
把 `RUN_SPEC.tag` 改成 `"twotone/power_map"`，並讓 `result_type`、`cfg_type` 指向新型別。新入口沒有歷史檔，不複製 `native_v3`。
Result 沿用 `DataMeta`：`gains` 對應 `Power`，`freqs` 對應 `Frequency`。`Frequency` 的記憶體單位是 MHz，保存時自動換成 Hz。
`signals` 用 `DataMeta("data", dims=("Power", "Frequency"), unit="a.u.")` 依 NumPy 順序保存。Labber 選集仍是 `("data",)`，不把兩條座標當成獨立訊號。見 [具名陣列的 Result 宣告](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)。

`run(cfg, *, context)` 先保留原序列。它對每個 host gain 掃描 FPGA frequency，
依序執行 reset、選用的 init pulse、qubit probe 與 readout，最後回傳純 Result。
Gain 是 drive amplitude，不是 dBm。之後改量測時，直接在 `run` 寫 pulse 序列與階段註解，
不要把整段序列藏進 helper，見 [core 中的序列與分析政策](../v2/experiment-authoring.md#1-在-core-直接寫出-pulse-序列與分析政策)。

原範本的 `analyze` 只重畫來源圖。本篇的 `power_map` 不提供 Analyze，刪掉複製來的 `analyze` 方法。
若你的實驗需要分析，在 core 實作同步 `analyze(source, options, *, plots)`，
從 explicit RunRecord 讀資料，回傳數值結果並向本次 Plots 發圖。
不要從目前表單補歷史 cfg，見 [分析與保存](../v2/experiment-authoring.md#實驗特有的分析與保存)。
這項變更也需要下一節的 Analysis 值接線，不能只加 core method。擬合、逐 tone 迴圈、失敗隔離與結果型別都放 core，不放 gui.py。

## 3. 在 form.py 設定初值樹

把 `.core` 的 import、回傳 annotation 與 `Form(...)` 的 cfg 換成 `PowerMapCfg`。
這次把 gain 初值改為 `Range(0.001, 0.2, expts=31)`，
frequency 點數改為 `101`。這些只是新表單的起始值，不代表硬體安全範圍。

逐項核對原本的初值樹：

- `"$qubit.freq"` 與 `"1.5 * $qubit.kappa"` 決定 frequency centre／span。
  它們讀取 Open／Defaults 的固定來源。缺校準時欄位保持 Invalid，不填猜測數字。
- `Template("qub_probe", bindings={"qubit": "$qubit"}, ...)` 產生 inline probe。
  保留 freq／gain 的 `Hidden(0.0)`，因為 `run` 會用 sweep 座標覆寫它們。
- `Slot("$resonator.module.readout")` 使用綁定 resonator 已選的 library module。
  Alias `resonator: $qubit.resonator` 讓讀出跟隨目前 qubit 的 resonator，不讀 qubit 上的舊 readout slot。
  複製後保留 `source(ctx, path, template)`，有來源就回傳 Slot，缺來源才用 Template。
  來源錯誤、metadata 與共用 set 的規則見[來源選擇](../v2/experiment-authoring.md#來源選擇與分類-read-axis)。
- `Slot("$qubit.module.reset")` 是選用的 reset 來源。`init_pulse` 繼續隱藏。
  不要為了開表單而建立假的 library reference。

將複製表單的參數 `_ctx` 改名為 `ctx`，讓來源選擇使用這次的 capture。
在 `form.py` 匯入下列名稱，把 readout 指派放進 `make_form(ctx)`。
沿用其餘 tree 欄位，將 readout node 放在 `Form(..., tree={"readout": readout, ...})`：

```python
from zcu_tools.cfg_model import FieldMeta, Template

from zcu_lab.v2.support.measure.ctx_helpers import source


readout = source(
    ctx,
    "$resonator.module.readout",
    Template(
        "readout",
        bindings={"resonator": "$resonator"},
        seed_metadata={
            ("readout", "module", "gain"): FieldMeta(
                description="Confirm readout gain before Run.",
            ),
        },
    ),
)
```

`source` 依固定 capture 的 `ctx.has(path)` 選擇，不複製來源 Slot。
缺 capture、缺 key、未設定或懸空 slot、缺或未綁 alias 時，`ctx.has` 回 False。
Helper 這時保留 Template 的 set 與 metadata，Form 只合併採用範本的 metadata。
`Form.with_seed_metadata` 在同路徑優先。
路徑語法錯誤與來源故障直接傳出，family 不相容仍由 Form 報錯。
只用 Slot 而不給 Template 時，缺來源的 required 欄位保持 Invalid。
Nullable 且預設 None 的欄位停用且有效。

新增欄位時，先在 core cfg 定義型別與 FieldMeta，再在 tree 指定初值或顯示方式。
本例依前節 cfg 的宣告順序顯示，不另寫 `field_order`。命名、排序與取數欄位的規則見[寫法慣例](../v2/experiment-authoring.md#cfg-名稱順序與取數欄位)。
模組保留 selector 與子表單，掃描保留 `SweepCfg` 子表單，不再包 Modules／Sweep group。
Pulse 的 Advanced group 仍將 NQZ、Phase、Pre-delay、Post-delay 與 Mixer freq 放在可摺疊區塊。
Tree 不另定義一份 cfg shape。Expression、Slot／Template 與 Reset 的契約見
[Form 與固定來源](../v2/measure-authoring.md#目錄佈局)。

## 4. 在 gui.py 接上 adapter 與 writeback

先把原本指向 `zcu_lab.v2.twotone.power_dep.core` 的絕對 import 改成：

```python
from .core import PowerMapCfg, PowerMapExp, PowerMapResult
```

把 `PowerDepRunResult` 改成 `PowerMapRunResult`，其中的 RunRecord 型別參數改用新 cfg／Result。
保留本地 run，明確配對同一次量測：

```python
from pathlib import Path

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Guide

from .form import make_form


def run(cfg: PowerMapCfg, *, context: RunContext) -> RunRecord[PowerMapCfg, PowerMapResult]:
    return RunRecord(cfg=cfg, result=PowerMapExp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=PowerMapExp.RUN_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
)
```

這個範例沒有分析；用上面的 `DEFINITION` 取代複製來的 adapter，不保留 `analysis=...`、`_analyze` 或 `_summary_lines`。不要手填 capabilities、experiment_tag 或 exp_cls。
若新增 core fit，以 `analysis=Analysis(fn=analyze, options=make_options, writeback=writeback)` 接上。
`make_options(source, env)` 回傳初值物件，框架從其型別生成欄位。
無參數時省略 options，不宣告空 class。Figures-only 的 fn 回 None，仍保存圖與空摘要，不提出 writeback。
Writeback callback 提出具體 target 與值，讓 operator 審閱後套用，不直接更新來源。
值的簽名與 owner 見 [分析宣告](../v2/gui-contracts.md#capability-宣告與實作) 與
[writeback ownership](../v2/gui-contracts.md#修改原則)。

## 5. 寫 guide.md 與 package 說明

把 `guide.md` 改成新實驗的 operator 文件。
寫出它掃 gain／frequency、依賴哪些 qubit／resonator 校準、何時會有 Invalid 欄位，
以及如何從 2D map 判讀。明說本篇沒有 fit 或 writeback。
不要把 Python 類別解說放進 guide，見 [operator guide 約束](../v2/measure-authoring.md#operator-workflow-guide-約束)。

原範本的 `__init__.py` 只有 package docstring。改成 power map 的說明即可，
不需要補 eager imports。若你另加公開 exports，確認它們指向新核心，且 import 時沒有硬體或背景工作副作用。
這項限制與重載範圍見 [adapter 載入契約](../v2/measure-authoring.md#目錄佈局)。

## 6. 在 definitions.py 註冊，再從 New Tab 開啟

在 `zcu_lab/definitions.py` 的 imports 加入：

```python fragment
from zcu_lab.v2.twotone.power_map import gui as power_map_gui
```

再在 `register_all` 的 `adapters` 字典加一行，依[命名慣例](../v2/measure-authoring.md#目錄佈局)用實驗目錄作 key：

```python fragment
"twotone/power_map": (power_map_gui.DEFINITION, power_map_gui),
```

Catalog 從同一個模組取出 Adapter 與來源，不掃描 class 或目錄。完整規則見 [adapter 載入契約](../v2/measure-authoring.md#目錄佈局)。
啟動 GUI 並開啟你自己的 entry／point，讓 alias 指向可供這個表單讀取的元件。
如果 GUI 已在執行，關閉所有 tabs 並等待操作結束，再用 Reload experiments 載入新 catalog。
修改 startup-only component 或保留的共用基礎層時，要重啟 GUI。

在 GUI 完成以下檢查：

1. 打開 New Tab，展開 `twotone`，確認有 `power_map`，原本的 `power_dep` 也仍在。
2. 選 `power_map`，確認出現 modules、gain／frequency sweep 與 averaging 輸入。
   展開頂層 Gain，起始範圍應為 0.001 到 0.2，共 31 點。
3. 切到 Guide tab，確認顯示新 `guide.md`，沒有指回舊實驗。
4. 缺少校準時，補 entry／library 資料後按 Defaults 重新捕捉來源。
   能開表單不表示 cfg 有效，也不表示已取得硬體執行授權。

若 New Tab 沒有新項目，先核對 definitions 的 import／key 與載入錯誤。
若表單無法開啟，核對新 core import、Template binding 與 alias。
下一篇會為這個 adapter 加上 [MCP recipe](04-recipe.md)。
