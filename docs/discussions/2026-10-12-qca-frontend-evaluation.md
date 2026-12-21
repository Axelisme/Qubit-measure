---
date: 2026-10-12
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-12-agent-interface-layers.md
  - docs/adr/0075-agent-interface-layers.md
basis:
  - main@9c956097f
  - NVIDIA/Quantum-Calibration-Agent-Blueprint@d8d37bc（2026-07-29，v0.1.0）
---

# QCA 作為前端的可行性評估

## 結論

2026-10-12 的評估認定 NVIDIA Quantum-Calibration-Agent-Blueprint（QCA）不適合取代 measure-gui MCP，也不值得另作前端導入。QCA 擅長提供 agent 聊天、工作計畫與判圖，卻沒有本 repo 當時已有的硬體單一 owner、寫入一致性、寫回來源追蹤或統一存檔。評估只留下兩項做法供後續評估：規劃時先與使用者約定各步的成功和失敗條件，判圖時以校準專用 VLM 提供第二意見。

## QCA 當時怎麼跑實驗

檢查的版本是 [QCA v0.1.0，commit `d8d37bc`](https://github.com/NVIDIA/Quantum-Calibration-Agent-Blueprint/tree/d8d37bc)。以下是會影響接入的限制。

- `core/discovery.py` 用 AST 掃描 `scripts/*.py`，取第一個標記回傳 `dict` 的公開函式。只認字面預設值和 `Annotated[float, (lo, hi)]` 形式的範圍；`float | None` 被當成字串。給 agent 的 schema 只帶 docstring 第一行，不帶 `Args:`。
- `core/runner.py` 的 `run_experiment` 驗參數，拒絕未知 key，不轉型。整數參數不收 `100.0`，預設是 `None` 才放行 JSON `null`。Runner 每次用 `python -c` 開子程序，把參數 JSON 寫入 stdin 後關閉。stderr 即時寫 log，stdout 只能是結果 JSON。300 秒一到就以 `process.kill()` 終止。
- Script 回 `data` 和 `plots`。Runner 把 `data` 和 `results` 原樣合併回給 LLM，放在 `data` 的陣列會整個送進模型。頂層 `arrays` 只保存，不回傳，只收實數，複數靜默略過。`core/storage.py` 寫 `data/experiments/YYYY/MM/DD/HHMMSS_<type>.h5`，在 root attrs 放 `params` 和 `results` 等 JSON，在平坦且無單位的 `/arrays` 放陣列，在 `/plots` 放圖的 bytes。SQLite `index.db` 每次實驗一列。同類型實驗在同一秒會撞檔名。
- 當時的結論是程式不做判斷。`data/knowledge/skills/experiment-execution/SKILL.md` 提供 SNR、單峰等判準和放寬範圍 1.5 倍等重試策略。Agent 判讀實驗回傳的純量，或用 `vlm_inspect` 把圖送給另一個模型，預設為 `nvidia/ising-calibration-1-35b-a3b`，取得文字意見。QCA 沒有參數存放處；workflow 把 `extracted` 和 `context` 存進 `data/workflows/<id>/workflow.json`，由 LLM 為下一步選欄位、轉單位和傳參數。

Web backend `server.py` 使用 FastAPI 與基於 LangGraph 的 `deepagents==0.5.3`。`MemorySaver` 內的對話在重啟後消失；`interrupt_on = {}`，預設不需人工核准；`LocalShellBackend` 可執行 shell。Web 版只自動載入 `data/knowledge/system-prompt.md`。其餘知識也全是 Markdown，由 agent 用檔案工具從 `documents/`、`skills/<name>/SKILL.md`（Agent Skills 格式）和 `memory/` 按需讀取。CLI 走 `deepagents-cli`；當時未驗證它另讀 `.qca/` 下的 skill 和 `AGENTS.md` 的行為。`.env` 設 API key 與 `QCA_MODEL`，`config.yaml` 設 FastAPI 和 VLM；`QCAL_SCRIPTS_DIR`、`QCAL_DATA_DIR` 只有 CLI 子命令讀取，agent 工具的路徑固定。

## 兩種接法都沒有採用

整套改用 QCA 會先失去原本的儀器保證，因此討論轉向保留本 repo 的執行和存檔邊界。使用者不願侵入性修改 QCA，也否決另加一個實驗來補寫回；使用者關心的是實驗之間怎麼傳參數以及存檔怎麼對齊。

**接 QCA 的 script。** 只寫實驗 core 不夠。方案是在 QCA `scripts/` 放只用標準函式庫的 stub，轉進本 repo 的 uv 環境；無頭 host 仿 `NotebookAdapter` 執行 prepare、run、analyze、save，再把結果投影成 QCA 的 `dict` 回傳。Core 不變；當時 GUI adapter 和 MCP recipe 都是實驗 adapter，這個方案會為每種實驗再加 QCA adapter，使用者認為平坦參數可沿用 MCP recipe 的宣告方式，再從 QCA adapter 的宣告產生 stub。當時比較的既有 host 是 GUI、`NotebookAdapter` 和 MCP。擬新增的無頭 host 還需要 `PlotHost`，當時只有 `QtPlotHost`、`NotebookPlotHost`。

存檔比較把 `RunRecord`、`AnalysisRecord`、`RunMetadata` 這些資料物件和儲存格式分開。方案沿用 `save_run` 的保存流程，不把 QCA HDF5 當權威檔案。不改既有保存分工：正本見 [ADR-0063〈保存目的與 owner〉](../adr/0063-persistence-ownership.md#保存目的與-owner)，`SaveLayout` 見同篇[〈Run 輸出位置與 writer 權責〉](../adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)，現行的外部保存介面見 [ADR-0069〈核心與前端〉](../adr/0069-experiment-core-and-frontends.md#核心與前端)，無頭環境的繪圖接縫見[〈圖形產物與呈現〉](../adr/0092-experiment-figure-presentation.md#圖形產物與呈現)。QCA 的 HDF5 只存當次投影，用 `run_id` 和 native path 指回 `data.h5`，重分析不回寫；`data` 只放純量及單位，陣列放頂層 `arrays`，複數拆成 I/Q。

這樣可以保留 QCA 的歷史、面板與 VLM，卻會多一個硬體 owner。每次 script 執行都要重連 Pyro 與儀器，當時判斷不能與 GUI 共用設備。QCA 原本沒有寫回入口。長掃描超過 300 秒會中斷，且 SIGKILL 只殺 stub，讓本 repo 的子程序成為孤兒並繼續操作硬體。QCA 早已寫完參數並關閉 stdin，不能用該 stdin 的 EOF 辨認 stub 死亡。草案由 stub 持有通往子程序的 pipe，stub 被殺時 pipe 關閉，才觸發 `StopSignal`。補 host、adapter、程式生成、停止處理與寫回入口的成本大於收益。

**接 measure-gui MCP。** 改 QCA 的 `server.py` 用 `langchain-mcp-adapters`，可保留 GUI 的儀器保證。評估時依 adapter 文件判斷 `MultiServerMCPClient` 預設每次呼叫開新 session；未記文件版本，也未在本機驗證。這會讓舊的 seen guard 和 execution ID 失效，方案要用 FastAPI lifespan 留住 session，還要手動將 MCP server instructions 搬入並重寫 system prompt。

這樣只剩瀏覽器聊天、換模型和 Knowledge 面板。Experiments、Apparatus 面板、`lab` 歷史查詢和 `vlm_inspect` 都用不到；聊天也不顯示工具回圖，因為 `server.py` 用 `str(msg.content)` 顯示工具結果。使用者指出 Claude 與 Codex 桌面 app 已支援 MCP，因此無須為聊天或換模型導入 QCA Web UI，也不必要求使用者用終端機。使用者也指出進行中的[控制身份重構](../adr/0070-control-identity.md#問題與選擇)以單一 holder 取代 seen guard 與 `CfgRef`，可減輕模型負擔；重取控制權仍要先重讀狀態。

## 當時未決

當時兩項借鑑都還沒落地：在執行前約定各步的成敗判準，以及用 VLM 小工具提供校準的第二意見。前者還沒決定要寫在 skill 或作者的接受度設定。現行的長等待如何限制客戶端 deadline，分別見 [recipe 的等待預算](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)與 [device setup](../../lib/zcu_tools/mcp/measure/operations.md#device-setup-的等待)。桌面 app 仍須符合若干前提，當時未逐一驗證：呼叫逾時須超過 300 秒、會否載入 server instructions、能否取得 repo 的 skill 和角色規則，以及 GUI 在同機執行的條件。

## 依據

外部依據是上述 QCA 版本的 `core/`、`tools/{lab,vlm,workflow}_tool.py`、`server.py`、`cli.py`、`prompt.py` 和 `data/knowledge/`。本 repo 的比較以當時的 `zcu_lab/v2/twotone/time_domain/t1/` 接線與上列 ADR 為據；連結指現行版本。現行 GUI owner 和 MCP 的分工見 [ADR-0068〈分層與連線〉](../adr/0068-remote-transport.md#分層與連線)，execution ID 的 session 範圍也見 [Measure MCP〈Runtime 與回覆〉](../../lib/zcu_tools/mcp/measure/execution.md#runtime-與回覆)。後續如何從這次評估推導 agent 的介入點，見[介面分層討論](2026-10-12-agent-interface-layers.md)；現行層級見 [ADR-0075〈四層〉](../adr/0075-agent-interface-layers.md#四層)。
