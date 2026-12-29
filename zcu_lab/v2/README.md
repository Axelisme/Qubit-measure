**讀者：** lab-author、agent。找實驗入口、判定程式應放在哪一層，並查共用工具與分析規則。

# v2 experiments

## Reading routes

| 要做什麼 | 入口 |
| --- | --- |
| 新增實驗或改取數 | [擴充教學](../tutorial/README.md)走完新增流程，再從[實驗寫法指南](experiment-style.md)取範本；[Experiment authoring](experiment-authoring.md#寫法慣例)查 cfg、分析與保存寫法。 |
| 接 Measure 表單、Analyze、寫回 | [Measure authoring](measure-authoring.md) 的預演、固定來源與寫回；[GUI contracts](gui-contracts.md) 的 adapter hooks 與 capability。 |
| 查共用表單初值或寫回工具 | [Measure support](support/README.md#表單與寫回) 依工作選 helper。 |
| 設計 live plot 或 Analyze 圖 | [實驗呈現規則](figure-style.md) 的軸、色與誤差棒；[即時圖工具](support/README.md#即時圖工具)提供 artist 更新。 |
| 選家族或查局部裁定 | [家族索引](#家族索引)列出各家族的開發規則和操作入口。 |
| 量不依賴 classifier 的 T1 | [Readout chain T1](chain/t1/guide.md)（New Tab → chain → t1）不需要 qubit drive。 |
| 一次搜尋讀出頻率、增益與窗長 | [`chain/ro_optimize/auto`](chain/ro_optimize/auto/guide.md) 用連讀重複性；[`twotone/ro_optimize/auto`](twotone/ro_optimize/auto/guide.md) 用 g/e IQ 分離 SNR。Agent 可用 [`readout_tune_auto`](../recipes/README.md#讀出調參) 跑讀出鏈。 |
| 改完怎麼驗收 | [Lab 離線驗收](../README.md#實驗定義的離線驗收) 的 Run、Analysis、Save 與表單快照。 |

## 套件邊界

實驗目錄的 `core.py` 擁有 cfg、Result、量測與分析政策。`gui.py` 用 Adapter 值接 Form、固定來源與寫回；core-only caller 不載入 GUI 附件。通用取數放在 [`zcu_tools.experiment.v2.runtime`](../../lib/zcu_tools/experiment/v2/runtime/README.md)；取數程式的宣告與量化查 [Program v2](../../lib/zcu_tools/program/v2/README.md)。

方向由 [ADR-0069〈核心與前端〉](../../docs/adr/0069-experiment-core-and-frontends.md#核心與前端)及 [ADR-0072〈實驗計算與 GUI 接線〉](../../docs/adr/0072-module-boundaries.md#實驗計算與-gui-接線)管轄，`.importlinter` C15 擋 core 直接或間接依賴 GUI framework。重載與固定 support 的範圍見[作者的重載規則](measure-authoring.md#實驗重載)。測試框架接縫不 import `zcu_lab`，實驗定義改動走[離線 probe](../README.md#實驗定義的離線驗收)。

實驗作者選擇擬合的資料、參數和 covariance，將 `fit_quality` 附在摘要。數值可用 [`compute_fit_quality`](../../lib/zcu_tools/analysis/fitting/README.md#fitting-helpers) 計算。框架不靠該欄位重判接受或寫回，見 [ADR-0085〈實驗保留的責任〉](../../docs/adr/0085-numerical-fitting-owners.md#實驗保留的責任)。分析的原生回傳值交給 [Measure 摘要驗證](../../lib/zcu_tools/gui/app/measure/README.md#immutable-definition-values)，不在 adapter 另寫 serializer。

Gain 和 Freq 掃描各有自己的 Exp、Cfg、Native tag 及 GUI／MCP registry key，不用共用舊 tag 猜掃描軸。從 [`singleshot.t1_tone_sweep`](singleshot/t1_tone_sweep/__init__.py) 和 [`twotone`](twotone/__init__.py) 查 Notebook imports；從各變體的 `RUN_SPEC.result_type` 查[具名陣列宣告](../../lib/zcu_tools/experiment/README.md#宣告具名陣列的-result)。頻率座標在 Native 用 Hz，在 Result 和圖用 MHz。Load 只讀 Native major 4。檔案版本、結果 tag 與 cfg 相容性分開判定，見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../../docs/adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。變體拆分的理由見[掃描身分裁定](../../docs/discussions/2026-12-02-native-sweep-identity-and-selective-read.md)。

## 家族索引

家族共用規則寫在該家族的 README。只有一個實驗適用時，以實驗名開節，有獨立維護需求再下分。操作步驟寫在 guide。跨家族的寫法放作者指南，共用工具的契約放 [support](support/README.md)。引用時連到原節，不複製規則。架構決策依[文件規範](../../docs/documentation.md#使用者決策的引用)處理。

| 家族 | 查什麼 |
| --- | --- |
| [One-tone](onetone/README.md) | 單 resonator 掃描與電延遲 |
| [Lookback](lookback/README.md) | 讀出時序與飛行時間 |
| [讀出鏈](chain/README.md) | 連讀調參、Rabi、T1、Ramsey 與 echo 的操作入口 |
| [Twotone](twotone/README.md) | 讀出搜尋、Reset、RB 與時間掃描 |
| [Singleshot](singleshot/README.md) | 分類、初態與 [T1 tone sweep Analyze](singleshot/README.md#t1-tone-sweep-analyze) |
| [Mux](mux/README.md) | 多 tone 的表單、資料軸與寫回 |
| [Two-qubit](two_qubit/README.md) | [配對與 CZ 校準](two_qubit/guide.md)、[普通入口](two_qubit/README.md#two-qubit-實驗清單)和[多類 herald](two_qubit/README.md#保留多類-herald-的實驗) |
| [JPA](jpa/README.md) | 泵浦與偏壓校準 |

查取數策略見[路徑分流](experiment-authoring.md#取數路徑分流慣例)與[序列量化](experiment-authoring.md#序列與量化入口)。表單初值與寫回工具見 [Measure support](support/measure/README.md)。
