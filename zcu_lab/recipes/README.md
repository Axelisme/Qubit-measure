**讀者：** lab-author、agent。宣告 MCP recipe，查操作順序、可用 API 與量測入口。

# MCP recipes

Recipe 選來源、設定 GUI tab，並決定 Run、Analyze 和寫回問答的順序。Core 擁有 cfg、量測與分析計算；adapter 接上表單、RunRecord 與分析來源。協作、await 與取消的架構規則見 [ADR-0095](../../docs/adr/0095-workflow-recipe-cooperation.md)，草稿操作分工見 [ADR-0075〈Agent 草稿工具〉](../../docs/adr/0075-agent-interface-layers.md#agent-草稿工具) 和 [ADR-0079〈固定具名元素與參與清單〉](../../docs/adr/0079-form-field-transitions.md#固定具名元素與參與清單)。

## 宣告

以 [`@recipe(name, description)`](../../lib/zcu_tools/mcp/measure/recipe_api.py) 裝飾 `async def run_recipe(session: RecipeSession, inputs: Inputs) -> Report`。Lab 的 `Inputs` 繼承 `RecipeInputs`，逐欄寫單位、預設和 null 的意思。這是本目錄的慣例；[框架接受 Pydantic model](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#作者-api)，用它驗證 `recipe_run` 的 inputs，不畫 GUI Form。

要選目標、重用 tab 或最後改欄位時，由 Inputs 明加 `target`、`reuse_tab_id`、`overrides`，型別從 `recipe_api` 匯入。單目標用 `SingleTarget`，多角色可用 [`TwoQubitTarget`](two_qubit_helpers.py) 或宣告自己的 model。可省略的實驗輸入用 `T | None | Keep = KEEP`，省略保留 Form 值、null 交 owner 驗證。KEEP 是 Python 省略標記，不是 JSON 輸入。

`Report` 可繼承 `RecipeReport`。轉出分析 owner 已算的診斷，不新增門檻。GE 的 `fit_quality` 是 joint 擬合，`ground_fit_quality` 與 `excited_fit_quality` 分列兩個直方圖的診斷；[mux GE](mux_singleshot_ge.py) 逐 tone 回報，不合併成頂層值。非有限或不可估計的 scalar 用 `report_number` 轉成 null。沒有 fit 的流程不補 fit，例如 [`onetone_range_find`](onetone_range_find.py) 直接轉出 `RangeFindSummary`。

檔案第一行 docstring 寫用途，agent 列目錄時靠它挑選。結尾把宣告指定給 `DEFINITION`。檔名與 `@recipe` 的 name 相同。Lab 模組一律用絕對 import，例如 `from zcu_lab.recipes.mux_helpers import ...`，檔案複製到任務目錄才能執行。Import 不開 GUI 或執行量測。不需註冊；新增或修改後直接執行，改動何時生效見 [Measure MCP〈執行 recipe 檔〉](../../lib/zcu_tools/mcp/measure/execution.md#執行-recipe-檔)。完整骨架及離線驗收見 [Recipe 教學](../tutorial/04-recipe.md)。

## 作者可呼叫的操作

公開簽名及輸入見 [`RecipeSession`、`RecipeTab`](../../lib/zcu_tools/mcp/measure/recipe_api.py)。主流程直接寫 tab、來源、掃描端點、裝置單位核對與取數順序，不由 helper 代選。依 [Lab POLICY](../POLICY.md#2-在-recipe-寫出操作流程) 檢查。

| 操作 | 何時用 |
| --- | --- |
| `session.open_tab(adapter, target=..., reuse=...)` | 用 role mapping 覆寫本次 Open／Reset 來源；例如 range find 用 `resonator`，mux 用 `mux`。未指定的 role 沿用 alias，不寫回 alias 表。重用須是同 adapter 的 idle tab。 |
| `tab.read_parameter`、`session.device_unit` | 讀 tab 固定參數、讀裝置快取單位；不刷新硬體。 |
| `tab.read`、`tab.set` | 當前 Form 欄位用 dotted path，例如 `tones.2.drive.gain`。索引屬於完整清單，module 和 sweep 欄位不加外層包裝。Set 不切換引用或轉換單位。 |
| `tab.select`、`tab.command` | Select 用精確 option label 或 captured key。Inline 選項是 `Inline` 或 `Inline: <kind>`，以 owner 實際提供的為準；nullable selector 用 null 關閉。改 scalar 前先 command `to_inline`，複製當前來源與 waveform family；已 inline 不改值，所有 scalar 都省略則不切來源。來源壞了不換 fallback。 |
| `tab.apply_overrides`、`tab.check_ready` | 先 set 實驗值，再套 overrides，最後驗整份 cfg。覆寫逐筆執行，失敗不回滾；check 不 Run 或刷新來源，缺參時列出路徑與原因。 |
| `await tab.run()`、`await tab.analyze(..., result=...)` | 先取得 Run，再分析。匯入分析 owner 的具名 summary 供驗證；不要另造鏡像型別。`updates` 略過 KEEP，null 原樣交分析 owner。 |
| `await tab.ask_writeback()`、`tab.accept_writeback` | 有候選才問；只接受選定項目。用 `receipt.raise_for_error()` 保留失敗，`writeback_applied` 依收據的成功項目，不依答覆的 accepted。 |
| `with tab.save_on_exit():`、`tab.save()` | 前者在取得 Run 後包住 Analyze 與問答，離開就保存該 Run 及已登記產物；後者立即保存並回收據。 |

Center／span 成對明填或成對省略。少一項回缺參，不從舊 endpoints 推算；null 不作算術。逐 tone 範圍照完整清單填，見 [Mux guide](mux-guide.md#choose-inputs)。Overrides 的 logical path、具名元素索引與單筆操作見 [Measure MCP〈共用輸入與自訂步驟〉](../../lib/zcu_tools/mcp/measure/execution.md#共用輸入與自訂步驟)，不是 Set 的 dotted path。Await 的檢查命令見 [Lab-script await guardrail](../../tools/README.md#lab-script-await-guardrail)。

### Analyze、問答與取消

Figures-only 成功時 summary 是 `{}`，例如 [MIST recipe](mist_drive_frequency.py) 用 `result=dict` 接收空 dict，不是取消。子層分析取消且無結果時，`AnalysisResult.result` 才是 `None`，並帶原因；不詢問或接受寫回，也不跑相依 Post。先檢查結果再取欄位。

GUI 的 Run／Analyze 操作以失敗結束時，MCP recipe 收到 `GuiRpcError(reason="operation_failed")`，帶原診斷，不傳遞 GUI 的例外型別。在 recipe 程序內直接呼叫 fitting，仍可捕捉原例外，例如 `zcu_tools.analysis.failure.AnalysisFailed`。分析、record 或 postprocessing 例外不改成空報告。參見 [`RecipeRuntime`](../../lib/zcu_tools/mcp/measure/recipe_runtime.py) 與 [MCP〈取消與錯誤〉](../../lib/zcu_tools/mcp/measure/recipe-authoring.md#取消與錯誤)。

問答保留當次候選及分析證據。接受時使用 owner 當下的草稿，不把舊候選當成實際寫入的值或目的地。歷史 Run／Load 來源如何求值、何時用當前作用中的 entry／point 提交，見 [ADR-0008〈Writeback proposal 與提交〉](../../docs/adr/0008-cfg-editor-session.md#writeback-proposal-與提交)；retarget 與收據見 [Measure RPC〈Captured writeback〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#captured-writeback)。

子層 Run Stop 若正常交付已有資料，recipe 可續做；根取消讓 `ScriptCancelled` 繼續傳播，不用 `None` 表示。若根取消發生在 Run await，尚未進入 `save_on_exit`，保留的資料在 tab，交由 agent 決定是否另存。若已在區塊內，原 worker 仍同步收尾；收尾失敗記在該 Run 的 `save_errors`。根取消仍回 `cancelled`，公開的 `error` 可列 Save 失敗；已有非取消的分析例外時，以該例外為主、附上 Save 診斷。不重跑取數。完整狀態見 [MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。

## 查找操作入口

依 adapter 名用 `recipe_guide` 取得操作指南，參數見 [MCP〈Setup 工具〉](../../lib/zcu_tools/mcp/measure/operations.md#setup-工具)。一條 recipe 可以串多個 adapter。下表按需求找 recipe，檔名就是表中的名稱。沒列出的看本目錄各檔第一行，逐欄輸入見檔內的 Inputs；`*_helpers.py` 是共用 helper，不能執行。

| 要做的事 | MCP recipe／Adapter |
| --- | --- |
| 窄掃腔共振，讀取 One pole 的 `j_per_dof` | [`onetone_spectrum`](onetone_spectrum.py)／[判讀擬合偏差與雜訊](../v2/onetone/freq/guide.md#compare-the-residual-with-shot-noise) |
| 找並命名腔共振 | `onetone_range_find`／[`onetone/range_find`](../v2/onetone/range_find/guide.md) |
| 量 mux 共振、Rabi、coherence 或 flux map | [Mux guide](mux-guide.md)，含 `mux_onetone` 與逐 participant 分析的 flux 流程 |
| 掃 STIRAP 三種獨立軸 | `stirap_delay`／[Stokes lead](../v2/twotone/stirap/delay/guide.md)；`stirap_amplitude`／[兩路 gain](../v2/twotone/stirap/amplitude/guide.md)；`stirap_detuning`／[兩路 detuning](../v2/twotone/stirap/detuning/guide.md) |
| 掃雙光子 Raman | `raman_gf`／[`twotone/raman_gf`](../v2/twotone/raman_gf/guide.md) |
| 不等熱平衡就校準 π 與 π/2 gain | [`readout_chain_amp_rabi`](readout_chain_amp_rabi.py)／[`chain/amp_rabi`](../v2/chain/amp_rabi/guide.md) |
| 不等熱平衡就校準 π 與 π/2 長度 | [`readout_chain_len_rabi`](readout_chain_len_rabi.py)／[`chain/len_rabi`](../v2/chain/len_rabi/guide.md) |
| 不等熱平衡就量 T2* 和 Ramsey 條紋 | [`readout_chain_t2ramsey`](readout_chain_t2ramsey.py)／[`chain/t2ramsey`](../v2/chain/t2ramsey/guide.md) |
| 不等熱平衡就量 T2 echo | [`readout_chain_t2echo`](readout_chain_t2echo.py)／[`chain/t2echo`](../v2/chain/t2echo/guide.md) |
| 量冷 qubit 的 T1 和 X180 翻轉機率 | [`readout_chain_x180_t1`](readout_chain_x180_t1.py)／[`chain/x180_t1`](../v2/chain/x180_t1/guide.md) |
| 以雙讀估 T1 或熱布居 | [`t1_cov`](t1_cov.py)／`twotone/time_domain/t1_cov`；`readout_chain_t1`／[`chain/t1`](../v2/chain/t1/guide.md) |
| 掃一軸讀出條件 | `readout_tune_power`／[Power](../v2/chain/ro_optimize/power/guide.md)；`readout_tune_length`／[Length](../v2/chain/ro_optimize/length/guide.md)；`readout_tune_freq`／[Frequency](../v2/chain/ro_optimize/freq/guide.md) |
| 同時搜尋讀出頻率、gain 與窗長 | [`readout_tune_auto`](readout_tune_auto.py)／[Readout auto tuning](../v2/chain/ro_optimize/auto/guide.md) |
| 掃固定長度下的頻率 × gain 全圖 | [`readout_tune_freq_gain`](readout_tune_freq_gain.py)／[Readout frequency and gain tuning](../v2/chain/ro_optimize/freq_gain/guide.md) |
| 量 CPMG coherence | [`cpmg`](cpmg.py)；報告列可加權的 fit rows，沒有 fit 仍保存 Run。 |
| 量單 qubit 的 flux map 並校準 half／integer | [`onetone_spectrum_over_flux`](onetone_spectrum_over_flux.py)／[`onetone/flux_dep`](../v2/onetone/flux_dep/guide.md)；[`twotone_flux_dep`](twotone_flux_dep.py)／[`twotone/flux_dep`](../v2/twotone/flux_dep/guide.md) |
| 比較四個初態的躍遷頻率、校準 CZ 與 local Z，或量 paired RB | [Two-qubit guide](two-qubit-guide.md)，含掃 coupler bias 的條件頻譜，以及條件頻譜、conditional phase 與 RB 的 heralded 版 |

### 讀出調參

單軸調參回報只帶選點的 gain、length 或 freq、該格未平滑的 `r2` 和 [`selection`](../v2/support/readout_tuning.py)，不帶逐格陣列。無有效格時不選點，選值、`r2`、`index` 與 `position` 都為 null，不問寫回。要查各格，見對應 guide 的分析圖及 [RPC 圖形工具](../../lib/zcu_tools/mcp/measure/operations.md#分析與寫回)。非掃描條件取自所選的 Readout 模組。要改這些值，換模組，或用 `overrides` 修改模組欄位。候選以 Run 捕捉的 pulse readout slot 為目標，只替換選中的掃描欄位；沒有該 slot 或舊檔沒有 cfg 就不提案。掃長度時同時換積分窗與脈衝長度，保留兩者差距。只接受選定候選。

`readout_tune_freq_gain` 回報選到的頻率、gain、該格未平滑的 r²、有效格數與總格數、邊界註記，以及是否寫回。不回傳逐格陣列。無有效格時頻率、gain 和 r² 為 null，不問寫回。確認後只寫頻率與 gain，長度不變。

`readout_tune_auto` 回報終點、獨立補量的 r² 與標準誤、輪數、搜尋點數及短標籤。不回傳逐點陣列。有終點且補量有效才問寫回；判讀與重跑條件見 [Readout auto tuning](../v2/chain/ro_optimize/auto/guide.md#next-step)。

STIRAP 與 Raman 的 Run 需選已存 centroid3 校正的讀出；缺校正才做並 Apply [三態參考](../v2/singleshot/qutrit_population/guide.md)。Analyze 用保存的 g/e/f counts 和該 Run 的校正。缺可用矩陣的分析摘要與 [Native restore 的 `cfg_issue`](../../lib/zcu_tools/experiment/README.md#實驗介面與資料) 是不同診斷。[ADR-0074〈Classifier 隨 readout 保存〉](../../docs/adr/0074-flat-readout-module.md#classifier-隨-readout-保存) 說明來源；[ADR-0092](../../docs/adr/0092-experiment-figure-presentation.md) 說明圖與摘要的分界。沒有可用矩陣時只畫分類圖，**不表示沒有摘要**。矩陣的 condition number 與 minimum singular value 在未校正時為 null；[Raman report](raman_gf.py) 不報 f 峰。這幾條 recipe 不提寫回。

STIRAP 的 `f_population_estimate` 取最大的有限校正 f，不裁切。有校正時不另報分類峰。無校正時，校正峰與座標為 null；改由 `classified_f_peak` 報 `f_label_fraction` 和掃描座標。並列按[原掃描陣列順序](../v2/twotone/stirap/_population_peak.py)取第一個，圖和摘要共用。若無有限峰或 Analyze 無結果，峰值與座標留 null；掃描峰不是 gate fidelity 或全域最佳值。

| STIRAP recipe | 峰值座標 |
| --- | --- |
| `stirap_delay` | `stokes_lead_us` |
| `stirap_detuning` | `pump_detuning_mhz`、`stokes_detuning_mhz` |
| `stirap_amplitude` | `pump_gain`、`stokes_gain` |

Lab 實驗定義與離線驗收的分工見 [ADR-0072〈分層〉](../../docs/adr/0072-module-boundaries.md#分層)。
