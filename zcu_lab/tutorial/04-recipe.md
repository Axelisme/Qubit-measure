# 為實驗加入 MCP recipe

**讀者：** lab-author、agent。為已註冊的實驗新增 async recipe，離線驗證操作流程。

Recipe 把 GUI tab 操作串成一個 MCP 流程，量測仍由 adapter 執行。
這篇接續 [實驗與表單](03-experiment.md)，為 `twotone/power_map` 加入 `power_map` recipe。
先確認 adapter 已列在 GUI New Tab，且 `guide.md` 能讀取。
Recipe 不負責註冊 adapter，也不從 recipe 名稱推測 adapter。

## 1. 選擇與實驗能力相符的範本

有 fit 與 writeback 的實驗可以從 [t1.py](../recipes/t1.py) 開始。
本篇的 power map 沒有 analysis，改參考
[onetone_spectrum_over_power.py](../recipes/onetone_spectrum_over_power.py) 的 Run、Save、preview 流程。
不要把 T1 的 Analyze／writeback 複製到 `AnalysisMode.NONE` 的 adapter。
GUI cfg、Form 初值與量測序列仍由原實驗擁有，不在 recipe 再建一份。

## 2. 宣告 inputs 與 async 函式

建立 `zcu_lab/recipes/power_map.py`，放入以下範例。
它使用新 tab 的 Form 初值，取得資料後 preview，最後同步保存 raw 與已完成的 artifacts。
範例不補校準，check_ready 先回報缺值與路徑，阻止 Run。
執行前先在 entry／library 備好來源，並核對量測範圍。

```python
from pydantic import Field

from zcu_tools.mcp.measure.recipe_api import (
    Overrides, RecipeInputs, RecipeReport, RecipeSession, ReuseTabId,
    SingleTarget, recipe,
)


class PowerMapInputs(RecipeInputs):
    """Use the captured Form with optional target, reuse and ordered overrides."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides


class PowerMapReport(RecipeReport):
    """Report acquisition progress; Save receipts are returned separately in runs."""

    map_acquired: bool = Field(
        description="Whether acquisition reached preview; not a Save success flag."
    )


@recipe("power_map", "Map qubit drive gain and frequency, then save and preview.")
async def power_map(
    session: RecipeSession, inputs: PowerMapInputs
) -> PowerMapReport:
    """Acquire the tab's frequency/gain map without fitting or writeback.

    Target selects this Reset's qubit alias; overrides edit the captured Form.
    Form defaults supply the scan and pulses. check_ready reports missing cfg
    values before Run. After a child Run stop, the Run can return the data it
    acquired, which the Save scope saves on this worker. A root cancellation
    during Run drains it and raises before the scope is entered, leaving any
    acquired data in the tab.
    """
    # Capture the requested target without changing the global aliases.
    tab = session.open_tab(
        "twotone/power_map",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        tab.preview("run")
        return PowerMapReport(map_acquired=True)


DEFINITION = power_map
```

`RecipeSession` 由 runtime 傳入，不是 MCP input。
`@recipe` 從第二個參數的 inputs model 推導 MCP JSON schema，並驗證呼叫輸入。
Inputs 不渲染 GUI Form，不另寫 input_schema。
Recipe 可以開多個 adapter，因此宣告不設 adapter_name。
Report 是作者選擇的具名 model，不需要 SummaryParameter、SummaryEstimate 或空的 summary 宣告。
框架另外回 `RecipeOutcome(status, report, runs)`，runs 記每次 Run 與 Save 收據。
`map_acquired=True` 只表示程式走到該處，不表示所有格式都保存成功。

`target` 只覆寫這個 tab 在 Reset 時捕捉的 qubit alias，不改 GUI 全域 aliases。
其他角色沿用該 entry 的 alias 關係。省略／KEEP／null target 都保留全域 alias。
`reuse_tab_id` 指定 idle matching tab，省略／KEEP／null 則開新 tab。

加入可省略的 Form 欄位時，從 recipe_api import `KEEP, Keep`，宣告 `T | None | Keep = KEEP`。
省略保留 Form 值，明填 null 原樣交 owner。KEEP 不是 JSON 值，schema 不列 Keep 或 KEEP default。
主體先明寫選 module 與逐欄 set，再用 `tab.apply_overrides` 依序套 overrides，最後 check_ready。
`RecipeInputs` 不宣告欄位。`target`、`reuse_tab_id` 與 `overrides` 都由 recipe 按需宣告。
作者呼叫 `tab.set("freq.n", inputs.points)` 時仍用 dotted string。
Recipe 輸入的 `FieldEdit.path` 用陣列，例如 `{"path": ["freq", "n"], "value": 51}`。
每筆 override 只能填一種操作：`value`、`select` 或 `command`。`select: null` 清空 nullable selector。
Overrides 省略是空 list，不接受 null，不去重。某筆失敗時報出它的索引與 path，前面已套用的保留，不 rollback。
`tab.read("qub_pulse")` 用 dotted string，回 FormField。
明填 scalar 前直接 command to_inline，再 set。已 inline 時 command 不改值。
單 kind module 與巢狀 waveform 同規則，保留原 family，不強選 const。
全部 scalar 省略時不切來源，也不因來源無效而 fallback。
Center／span 必須成對提供或省略，不從 endpoints 或校準補齊，null 不參與算術。
具名參數讀取用 `tab.read_parameter`，裝置快取單位用 `session.device_unit`。
完整逐欄範例見 [Recipe 撰寫](../v2/measure-authoring.md#recipe-撰寫)。
Author API 與來源語意見 [recipe 與 execution](../../lib/zcu_tools/mcp/measure/README.md#recipe-與-execution)。

## 3. 有分析時明確串接問答與保存

FIT adapter 的 Run 後可使用以下流程。Analysis updates 只濾 KEEP，明填 null 原樣交分析 owner。
`FitSummary` 直接 import 分析 owner 的具名 summary，不另宣告鏡像。`Report` 由作者宣告。
框架以 TypeAdapter 驗證 owner summary，不補欄位。
此例的 Report 包含 nullable value、writeback_applied 與 nullable analysis_failure。

```python
await tab.run()
with tab.save_on_exit():
    analysis = await tab.analyze("primary", result=FitSummary)
    if analysis.result is None:
        # Descendant analysis cancellation, not a fitting exception.
        return Report(
            value=None,
            writeback_applied=False,
            analysis_failure=analysis.reason,
        )
    decision = await tab.ask_writeback()
    writeback_applied = False
    if decision.accepted:
        receipt = tab.accept_writeback(decision.selections)
        receipt.raise_for_error()
        writeback_applied = bool(receipt.items)
    return Report(
        value=analysis.result.value,
        writeback_applied=writeback_applied,
        analysis_failure=None,
    )
```

GUI 的 Run／Analyze 操作以失敗結束時，MCP recipe 收到 `GuiRpcError(reason="operation_failed")`，不是原本的例外型別。同一個 recipe 程序內直接呼叫 fitting，仍可捕捉原例外，例如 `zcu_tools.analysis.failure.AnalysisFailed`。詳見 [Recipe 作者的錯誤處理](../recipes/README.md#analyze問答與取消)。
未捕捉的例外會使 recipe failed，不會轉成 AnalysisResult 的失敗值。
範例的 result=None 分支只處理子層分析取消且無結果的情況，
此時 status="failed"，reason 說明取消原因，Report 用 analysis_failure 保存它。
每次 Analyze 後先檢查 result，再解參照估計或開始下一個分析。
取消而無結果時不詢問或接受 writeback，也不跑相依 Post，先前成功的估計可由作者保留。

離開 `save_on_exit()` 區塊時會同步保存進入時固定的 Run，包含 raw 與已完成的分析產物。
需要立即保存及取得收據時，可在 Run 返回後另外呼叫 `tab.save()`。
回答本身不寫回，只有明確 accept_writeback 才寫已捕捉的項目。
它回傳收據，`receipt.raise_for_error()` 在失敗時保留 owner 診斷並終止作者流程。
不要以 decision.accepted 宣稱已寫入。Owner 一次核對兩個 stages 的選定 IDs，unknown／duplicate 在第一筆寫入前拒絕。
問答期間 draft 編輯或替換不觸發 stale 拒絕，寫入採 owner 當下 draft 的值與目的地，不還原舊 proposal。

Run scope cancel 請求停止當前取得。Run 正常返回時交付已取得的資料，可能只有部分結果，之後步驟仍繼續。
取消 recipe 根則讓下一個 operation await 或 `await tab.ask_writeback()` 拋出 `ScriptCancelled`。
進行中的 Run 先合作 drain，保留 `run_id`、`stop_requested` 與完成事實，再 raise。
`stop_requested` 記錄停止請求，資料完整性以實際結果為準。
`tab.analyze` 與 `tab.ask_writeback` 回非 Optional 物件，不用 None 表示根取消。
子層分析取消且無結果時，AnalysisResult.result 為 null；fitting 例外與根取消都不走這個值路徑。
作者讓根取消繼續傳播。離開 `save_on_exit()` 時由同一 worker 同步保存固定的 Run。
範例先等 `await tab.run()` 返回，再進入區塊。若根取消發生在 Run await，已取得的資料留在 tab，交由 agent 決定是否另存。
Runtime 回 `cancelled`、`report=null` 與 `runs`。若收尾 Save 拋錯，可從摘要的 `runs[].save_errors` 或完整 `status` 的 `outcome.runs[].save_errors` 查詢。
作者 task 不會收到 `asyncio.CancelledError`，真正的 owner 或 cleanup 例外仍保留診斷。

Lab async 函式的 await 與序列執行限制遵循 [ADR-0095](../../docs/adr/0095-workflow-recipe-cooperation.md#async-協作與控制命令)。

## 4. 把宣告加入明確清單

在 `zcu_lab/recipes/__init__.py` 加入 import：

```python
from .power_map import DEFINITION as POWER_MAP
```

再在 `RECIPES` tuple 加入 `POWER_MAP,`。
只新增檔案不會出現 MCP tool，import 也不自動註冊或開始量測。
[mcp_servers/measure.py](../../mcp_servers/measure.py) 把清單注入 session 與 tool table。
要從 MCP 使用新 recipe 時，重啟 MCP server 重新載入清單。
GUI 的 Reload experiments 只更新 adapter catalog，不更新另一個 process 的 recipe registry。
若也新增 adapter，先在 GUI 重載 catalog 或重啟 GUI，再連線。

## 5. 離線驗證 recipe 流程

從 repo 根目錄執行下面的範例。它直接執行已註冊的 Echo recipe，不啟動 MCP server、GUI 或儀器。
[`make_client`](../../tests/mcp/measure/_support.py) 建立程序內測試 session，記錄 recipe 送出的請求。
[`SyntheticGui`](../../tests/mcp/measure/_script_recipe_support.py) 為 Run 與 Save 提供合成回覆。
本例提供 Analyze 摘要和 T₂ 寫回候選，再回答「拒絕寫回」。兩個 helper 都是本 repo 的內部測試支援，不是安裝後的公開 API。

```bash
PYTHONPATH="$PWD:$PWD/lib" uv run --directory "$PWD" --no-sync -- python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.mcp.measure._script_recipe_support import SyntheticGui
from tests.mcp.measure._support import make_client
from zcu_lab.assembly import lab_definitions

name = "t2echo"
inputs = {"max_delay_us": 42.0}
(recipe,) = (item for item in lab_definitions().recipes if item.name == name)
owner = SyntheticGui()


def respond(method: str, params: dict[str, object]) -> dict[str, object]:
    """Supply the Echo summary and candidate; delegate other requests to the fixture."""
    if method == "tab.get_analyze_result":
        return {
            "summary": {"fit_quality": None, "t2e": 20.0, "t2e_err": 1.0},
            "invalid": [],
        }
    if method == "tab.writeback_preview":
        return {
            **owner.respond(method, params),
            "items": [
                {
                    "id": "echo-t2",
                    "target_name": "$qubit.t2e",
                    "actual_path": "Q1.t2e",
                    "proposed": 20.0,
                    "current": 18.0,
                    "stderr": 1.0,
                    "kind": "parameter",
                }
            ],
        }
    return owner.respond(method, params)


with TemporaryDirectory() as directory:
    client = make_client(Path(directory), respond, recipes=(recipe,))
    try:
        waiting = client.call(name, {**inputs, "timeout": 10}).data
        assert waiting["status"] == "waiting", waiting
        pending = waiting["pending_question"]
        final = client.call(
            "answer_and_wait",
            {
                "execution": waiting["execution"],
                "request_id": pending["request_id"],
                "answer": {"accepted": False, "selections": []},
                "timeout": 10,
            },
        ).data
        assert final["status"] == "completed", final
        assert final["report"]["t2echo_us"] == 20.0, final
        assert final["report"]["writeback_applied"] is False, final
        methods = [method for method, _ in client.transport.sent]
        assert "tab.writeback_accept" not in methods, methods
        assert methods.count("tab.save_artifacts") == 1, methods
        (run,) = final["runs"]
        (save,) = run["saves"]
        assert save["status"] == "completed" and save["run_id"] == run["run_id"], run
        print("Echo: writeback skipped; one Save requested for the completed Run.")
    finally:
        client.context.session.close()
PY
```

成功時最後一行是 `Echo: writeback skipped; one Save requested for the completed Run.`
要換測別的 recipe，改 `name`、`inputs`、`respond` 和斷言，保留 session 的建立與關閉。
若案例不提問，直接檢查第一次呼叫的終態，不送 `answer_and_wait`。
不要用一律回成功的回覆補齊未知的請求。先核對 recipe 為何送出該請求，再為案例提供對應結果。

這個範例驗證 recipe 是否送出寫回或保存請求，沒有套用真實 Form、擬合或寫出資料檔。
需要驗證實驗的 Run、分析或存檔還原時，分別使用[實驗定義的離線驗收](../README.md#實驗定義的離線驗收)。
Recipe 定義以 schema 審閱、guide 與離線 smoke 驗收，不為這份 lab source 新增 pytest。
Framework tests 用合成 recipe 驗證執行契約，不 import zcu_lab。

## 6. 用 adapter 查 operator guide

連到已有新 adapter 的 GUI 後，呼叫：

```text
recipe_guide(adapter="twotone/power_map")
```

工具回 adapter 與 guide，不推測 recipe 到 adapter 的 mapping。
`guide.markdown` 是 adapter 的 guide.md 全文，resource_dir 是 GUI host 上該目錄的絕對路徑。
未宣告 guide 時 markdown 回預設文字，resource_dir 為 null。
跨機 client 不一定能存取該目錄。
工具不讀圖、不執行量測，也不把 Python docstring 當作 guide。

用 MCP tools/list 確認 power_map 工具已註冊，再查 adapter guide 核對操作步驟。
Unknown tool 時檢查 RECIPES 並重啟 MCP server。
Adapter 查詢失敗時檢查 GUI catalog 與重載狀態。
看到 guide 只證明文件能讀取，不代表校準齊全或已允許操作硬體。
