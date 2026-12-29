**讀者：** operator、lab-author。依量測、分析或電路設計用途選擇 Notebook，確認執行前需要的資料與會產生的檔案。

# Notebook 用途入口

這裡存放 Jupytext Markdown。用 Notebook 編輯器開啟，依各篇準備輸入、執行所需步驟並判讀結果。要雙向同步 Markdown 與 ipynb，先看 [scripts 的覆寫規則](../scripts/README.md#資料作業)。

| 要做什麼 | Notebook | 執行結果 |
| --- | --- | --- |
| 練習雙路 mux readout | [FTF 練習](demo/ftf.md)／[答案](demo/answer/ftf.md)，見[開啟步驟](#開啟-ftf-notebook) | 離線掃接收解調相位，畫 single-shot I/Q 與點雲中心。 |
| 試單 qubit 的模擬取數 | [FTF 單 qubit 示範](demo/single_qubit.md) | 示範 charge drive、decimated acquisition 和 round 之間更改模擬 DC bias，不連硬體或寫入 entry。 |
| 查單 qubit 實機校準順序 | [單 qubit 量測工作腳本](single_qubit.md) | 保留參數與實驗順序，可[轉一份副本](#開啟單-qubit-工作-notebook)查閱，不要執行整本。 |
| 用既有 MIST 資料算 branch populations | [Branch populations](analysis/mist/branch.md) | 讀一個 point 與擬合結果，匯出分析。不產生 acquisition 或接受校正值。 |
| 看 MIST 的 dispersive、CKP 或 AC Stark 結果 | [MIST data analysis](analysis/mist/data_analysis.md)／[Overlay](analysis/mist/overlay.md) | 畫圖或疊繪量測與模擬資料，可寫 PNG 或 NPZ。 |
| 設計、檢查及保存 FAST-DRAG 波形 | [FAST-DRAG design](analysis/fast_drag_design.md) | 畫設計圖，寫公式資產和可重開的設計檔。 |
| 從光譜擬合 Fluxonium 或 dispersive shift | [Fluxdep fit](analysis/fluxdep_fit.md)／[Dispersive](analysis/dispersive.md) | 兩本都在開頭填讀寫路徑。要另外更新 global，再一起指定 `entry_path` 和 `component`。Python 介面見 [Fluxdep 分析工具](../lib/zcu_tools/notebook/analysis/fluxdep/README.md)。 |
| 從量測結果估計溫度 | [有效溫度](analysis/effect_temp.md) | 可保存分析圖；其他主題見 [analysis 目錄](analysis/)。 |
| 合併多個來源的樣本 | [Sample merge](analysis/Sample_merge.md) | 產生 `samples.csv`，會取代同一路徑的檔案。 |
| 擬合弛豫或 echo 資料 | [T1](analysis/T1_curve.md)／[T2](analysis/T2_curve.md) | 可保存分析圖。查[各曲線的輸入與擬合](../lib/zcu_tools/notebook/analysis/README.md)或[共用誤差與權重](../lib/zcu_tools/notebook/analysis/fit_tools/README.md#缺測誤差與-flux-權重)。 |
| 設計電路或匯出 GDS | [平面電路](circuit_design/R59_C1,1_3Q.md)／[其他電路工具](circuit_design/) | 先選 [Python 3.12 的設計環境](../README.md#其他執行環境)；可呼叫的介面見 [電路設計支援程式](../lib/zcu_tools/notebook/circuit_design/README.md)。 |

需要既有 entry 的範例使用現行格式。若手上只有舊 `exps/` 或 `meta_info.json`，先看[離線遷移工具](../migrations/README.md#choose-a-migration)。要從 Python 取得實驗、開 entry 或把新 run 存回，見 [Notebook 支援程式](../lib/zcu_tools/notebook/README.md)；[ADR-0069〈顯式 cfg 與裝置環境〉](../docs/adr/0069-experiment-core-and-frontends.md#顯式-cfg-與裝置環境)說明前端與實驗的責任。

## 開啟 FTF Notebook

先裝[工作站的 `client` extra](../README.md#其他執行環境)。從 repo 根目錄執行所選版本的命令。若輸出檔已存在，命令不覆寫；要另存一份，可換一個檔名。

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

開啟產生的 `.ipynb`，選 repo 的 `.venv` Python kernel。Kernel 的工作目錄須在 repo 內，例如 Notebook 所在目錄。練習版先填兩個 TODO；答案版按 **Run All**。兩版都不需要 Qt 或實體儀器。

## 開啟單 qubit 工作 Notebook

在 repo 根目錄產生工作副本供查閱。若檔案已存在，直接開啟或換輸出檔名，不覆寫。

```bash
mkdir -p notebook
output=notebook/single_qubit.ipynb
test ! -e "$output" && \
    uv run --directory "$PWD" --no-sync -- jupytext --to ipynb --output "$output" notebook_md/single_qubit.md
```
