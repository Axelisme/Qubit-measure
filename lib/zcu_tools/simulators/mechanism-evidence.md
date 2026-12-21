**讀者：** framework-dev、lab-author、agent。查核特定版本的物理機制比較、輸入與限制。

# 物理機制的版本證據

現行支援範圍見[機制目錄](README.md#mechanism-catalog)。下列結果只適用於各自的版本與輸入。固定版本的 README 記錄當時的比較，不是獨立量測收據。要量現行 FTF 場景，見[實驗 Run 牆鐘](../../../tools/simulation-run.md#實驗-run-牆鐘)。該工具使用 FTF fixture，不能用來重跑下表的 Single、Integer 或 Six。

## 讀出續接

[磁通與控制邊界](README.md#讀出續接的磁通與控制邊界)決定哪些間隔能續接。以下分開列完整 Run 的成本和跨讀統計的驗證。

### 完整 Run 的牆鐘與記憶體

在 CPU High-RAM Colab 比較 `d920d23db`（改前）與 `cd4f70edf`（改後）。每列的四次量測都用同一台 VM、同一份輸入、每輪 1,000 發、10 輪。每次在新程序先跑一次完整 Run 暖機，再量同程序第二次完整 Run 的牆鐘。峰值 RSS 是**整個程序**的峰值，包含暖機與計時兩次 Run，不是讀出階段的峰值。表中的比值與 RSS 均以第三次改前量測 A 對改後量測 B；前兩次改前量測 A1、A2 是同版波動對照。

| 場景 | 點數與每點中途投影段數 | A1／A2／A → B 牆鐘（s） | B/A | A → B 峰值 RSS（KiB） |
| --- | --- | --- | ---: | --- |
| FTF `readout_chain_t1` | 31 點 × 15 段 | 13.530／13.358／13.622 → 4.886 | 0.359 | 1,115,596 → 1,080,876 |
| Single `readout_chain_t1` | 11 點 × 15 段 | 3.525／3.561／3.577 → 2.705 | 0.756 | 746,048 → 737,336 |
| Integer `readout_chain_t1` | 11 點 × 15 段 | 2.578／2.651／2.592 → 2.220 | 0.856 | 676,896 → 673,268 |
| Six `readout_chain_t1` | 11 點 × 15 段 | 9.052／8.959／8.870 → 8.255 | 0.931 | 741,056 → 734,212 |
| FTF `two_qubit/conditional_spectroscopy_heralded` | 2 點 × 1 段 | 262.746／261.825／265.904 → 262.618 | 0.988 | 685,120 → 685,196 |

兩個版本使用相同的 [FTF 場景清單](https://github.com/Axelisme/Qubit-measure/blob/cd4f70edfda644c043d4c4de662bf17eb5e31806/tools/data/experiment_wall_time/case-inputs.json)。`readout_chain_t1` 用當時的入庫場景。這次量 `two_qubit/conditional_spectroscopy_heralded` 時，將掃描縮為一個 DC 值、兩個頻率。

Single、integer、six 用各自 preset 的脈衝讀出，掃 0 至 30 µs 的附加等待。Chain 的讀出間隔沒有控制，不把它的比值外推至有控制的流程。

### 合成三讀與轉移表

在 `cd4f70edf` 的合成三讀模型中，相鄰讀出起點相隔 3.5 µs，每次用 2 µs、6 GHz 的脈衝，以 8 ns 間距取 125 點。用四個環境各自預設 DC 的方向率（Six 取 Q5），初始布居前四態為 0.4、0.3、0.2、0.1。每種情境抽 200 萬發，從 seed 230 派生亂數；有控制的情境在兩段間隔各自的 2.5 µs 處翻轉前兩態。

基準是獨立抽樣、跨三讀不中斷的 CTMC 路徑。

保留整段轉移但不續接逐發跳躍時，跨讀分類事件機率相對基準最大差為 FTF 1.63、single 2.05、integer 0.62、six 2.08 個百分點。續接後，跨讀 I/Q 與分類統計最大差為 2.517 個標準誤（FTF 有翻轉）。這是無接收雜訊的模型，不估硬體的分類差。

FTF heralded 頻譜的加權轉移表總變差最多 `2.289e-5`。編譯雙讀 template 最多 `4.721e-6`，出現在 FTF 間隔內有未觸發讀出音的場景。含快磁通時 FTF 與 single 都走 `adiabatic_map`，最大差分別為 `3.936e-6` 與 `2.550e-11`。

## 相干轉移

歷史無驅動比較 `e13f88081` 的四個預設模型中，拿掉 pair-complete transfer，FTF Q1/Q2 的 Ramsey T₂ 改變約 29%，其餘環境小於 10⁻⁵%。這不是現行路由或其他輸入的誤差界。見[無驅動量測](../../../docs/discussions/2026-12-06-secular-coherence-transfer.md#後記2026-12-07-重量與速度驗收)。其他驅動條件見[相干轉移驗證入口](README.md#coherence-transfer-的驗證入口)。

## Purcell 損耗

預設 DC 點的 0→3 linewidth 相對本徵值增加 12.54%（FTF F2，`e357af4e6`）、21.83%（Six Q6，`0499d6a14`）、1046.72%（Integer，`5944106ba`）。見[DC／STIRAP 輸入與 Run 計時條件](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#purcell-measurement-inputs)。

## FTF 的 MIST

以 `3b51c35` 的 F2 `chain_power` 工作點為例（7.079687937 GHz、2100.801 ns、n̄ 約 450）。以 `f1e8d8f1b` 為基準的 Colab 原型讓腔場按線寬升降，估計每次讀出額外離開機率約 2 個百分點。

## Six 的 MIST

`469abf47a` 的[預設 Q3 校準掃描](../../../tools/data/simulator_measurement/mist-calibration-20261222.json)中，650 ns、增益 0.10 的三態單發錯判率由無 MIST 的 0.72% 升至 6.77%。

[六腔 mux 11 點完整 Run](../../../tools/data/experiment_wall_time/baselines/mist-readout-20261222.json)在同機第二輪由 `6f5ed88d5` 的 1.348 秒增至 `7bacdaa81` 的 4.549 秒。例外範圍見[機制目錄](README.md#mechanism-catalog)。

## 讀出間殘場

在 n̄=1、間隔 5/κ 的 toy，加入殘場使第二讀 assignment 降約 10%（FTF、single、six）或 0.5%（integer）；FTF `55fd73d2`，其餘 `de076f5488`。不外推至別的脈衝。見[歷史 toy 輸入與 A/B/C 計時](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。

## 靜態 TLS

`3b51c35` 的預設 FTF，對每 qubit 做 100,000 次 prior 抽樣，T1 相對改變中位數約 16%，第 5 至第 95 百分位約 2%–72%。見[分位數與 T1 計時](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。

## 顯式腔 Fock 態

`43b169f` 的 Six 100,000-shot 原型，每 qubit/branch 共用一份 Fock response，完整耗時中位比為 14.729×。這是原型成本，不是現行警告成本。見[原型成本](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。

## DAC response

`83b5f404` 的分別校正脈衝，ideal 與 box-ZOH 的 transfer error 相對差約 −6.83% 至 +0.36%（single 32 ns、six 50 ns、integer 100 ns）。FTF 的 400/480 ns cosine 只有形狀 proxy，不是 gate 演化。見[各脈衝與缺少的板卡輸入](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulators/README.md#mechanism-catalog)。
