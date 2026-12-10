# Notebook 用途入口

**讀者：** operator、lab-author。依分析或電路設計用途選擇 Notebook 與支援介面文件。

`notebook_md/` 收錄 Jupytext Markdown 格式的 Notebook。Notebook 記錄輸入、探索步驟與結果解讀；支援程式的 README 說明可呼叫的介面和限制。

- [FTF 雙路 mux readout 練習](demo/ftf.md) 使用原生 QICK 播放兩個 tone 並觸發兩路 readout。選一路掃五個接收解調相位，畫出 single-shot I/Q 與點雲中心。[標準答案](demo/answer/ftf.md) 可直接執行。見[開啟步驟](#開啟-ftf-notebook)。
- [`single_qubit.md`](single_qubit.md) 已改為 FTF 公開 acquisition 範例，示範共用 GUI／Notebook environment、gen2 charge drive、R1 readout、decimated acquisition 與 round 間 A 單位 DC bias 修改。它不連硬體，不依賴尚未交付的單顆 preset。範例直接呼叫公開 `zcu_tools.simulators.ftf.environment.ftf(...)`，並明示 [`zcu_lab/simulation_envs/FTF/`](../zcu_lab/simulation_envs/FTF/README.md) 的工作副本 YAML 路徑。GUI 使用該目錄的 `startup.py`。
- [`analysis/mist/branch.md`](analysis/mist/branch.md) 示範從既有 entry 與 typed fits 讀取一個 point，計算與匯出 branch populations。它不產生 acquisition 或接受校正值。
- [`analysis/fast_drag_design.md`](analysis/fast_drag_design.md) 從避開頻率設計 FAST-DRAG 波形，畫出與 GUI 共用的三張圖，註冊公式資產並存讀設計檔。
- [`analysis/dispersive.md`](analysis/dispersive.md) 分析 dispersive shift；[`analysis/effect_temp.md`](analysis/effect_temp.md) 計算有效溫度。
- [`analysis/mist/data_analysis.md`](analysis/mist/data_analysis.md) 分析 MIST 的 dispersive、CKP 與 AC Stark 結果；[`analysis/mist/overlay.md`](analysis/mist/overlay.md) 疊繪量測與模擬資料。
- [`analysis/`](analysis/) 另有 flux-dependence、T1/T2 等主題；Fluxonium 擬合工具的契約見 [fluxdep README](../lib/zcu_tools/notebook/analysis/fluxdep/README.md)。
- [`circuit_design/`](circuit_design/) 收錄電路設計 Notebook。相關程式見 [circuit design README](../lib/zcu_tools/notebook/circuit_design/README.md)。

需要 entry 的參數範例先在 kernel 顯式執行 `zcu_lab.components.register_all(component_registry)`，再開啟條目與 point。重跑 bootstrap 前重新啟動 kernel，重複註冊會報錯。Existing-data 範例要求已完成離線遷移，不讀舊的 `exps/` 或 `meta_info.json`。Result 與 Database roots 分別傳入，entry 名稱與 point label 都只能是一個路徑段。範例的 Q1、R1 是元件名稱，不是由 entry 名稱推導的身分。

Point 的 flux_value、flux_half 與 flux_period 必須使用相同的顯式 flux_unit。容器不換算數值。新 run 的保存與接受契約見 [Notebook owner](../lib/zcu_tools/notebook/README.md)。

重複或實驗專用的 `test.md`、`develope.md` 與 `analysis/mist/branch_floquet.md` 已退休。前者的環境與實驗接線由 single_qubit 範例取代；後兩者的模擬探索不再提供逐 cell 範例，branch 範例只保留一條離線分析路徑。計算能力仍由原有 simulate、analysis 與使用者實驗套件提供。

Markdown 與 ipynb 的同步與覆寫風險見 [scripts/README.md](../scripts/README.md#資料作業)。

## 開啟 FTF Notebook

在 repo 根目錄開終端機。若 `.venv` 還沒有 `client` 依賴，先安裝：

```bash
uv sync --directory "$PWD" --locked --no-dev --extra client
```

依要開啟的版本執行對應的一組命令。練習與答案各自在原目錄另存為 `ftf-demo-flow.ipynb`。如果輸出檔已存在，命令會跳過轉檔並保留該檔。要另存一份，請把 `output` 改成尚未使用的檔名。先前轉出的 `ftf-phase-sweep.ipynb` 也不會被改動。

```bash
# Exercise
output=notebook_md/demo/ftf-demo-flow.ipynb
test ! -e "$output" && \
    uv run --directory "$PWD" --no-sync -- jupytext --to ipynb --output "$output" notebook_md/demo/ftf.md

# Answer
output=notebook_md/demo/answer/ftf-demo-flow.ipynb
test ! -e "$output" && \
    uv run --directory "$PWD" --no-sync -- jupytext --to ipynb --output "$output" notebook_md/demo/answer/ftf.md
```

在 Notebook 編輯器開啟生成的 `.ipynb`，選 repo 的 `.venv` Python kernel。讓 kernel 的工作目錄留在 repo 內，例如 repo 根目錄或 Notebook 所在的目錄。練習版先填兩個 TODO；答案版可直接按 **Run All**。

依賴裝好後可離線執行，不需要 GUI、Qt 或實體儀器。

五格的順序參考 [QICK tProc v2 教學的 mux readout 範例](https://github.com/openquantumhardware/qick/blob/b2abda7b8ad092aca0b9c0ba5f28f429be32efe8/docs/source/tutorials/07_Advanced_Generators_And_Readouts.ipynb)。
