---
date: 2026-11-23
status: superseded
superseded_by: 2026-11-23-singleshot-t1-amplitude-naming.md
related:
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1
  - ../adr/0073-measure-form-derivation.md#form-的形狀與初值
  - 2026-11-23-inverted-error-bars-and-figure-facts.md
  - 2026-11-23-singular-readout-analysis.md
basis:
  repo_commit: a242eeaeff3e57fce0674d1844776a4ec487f7b1
  external_sources: none
---

# Single-shot T1 的兩個衰減時間與 tone Stop 初值

## 結論

2026-11-23，designer 依夜間授權代裁，當時待使用者覆核：普通和固定 probe tone 的 Single-shot T1 在 Analyze 圖從短到長列兩個模型衰減時間，保留實驗名與 reduced χ²，不指定 qubit T₁。普通版不提案；固定 tone 仍提議寫入較短值。固定 tone、tone gain、tone frequency 的 exposure Stop 初值仍是已存值的五倍。

同日，[使用者改以振幅命名、兩版都用主模提案](2026-11-23-singleshot-t1-amplitude-naming.md)。五倍初值保留。

## 為什麼先取消快慢標籤

模型用 g、e 兩種準備的 G/E/Other 分類比例共擬合轉移率。Other 是分類結果，並非已識別能階。`d0c2d75e7` 按非定常特徵值負實部的倒數，將較短時間放 `t1`、較長放 `t1_b`；`d90838e2f` 沿用數值卻把標籤貼反，`12702c57c` 又把快慢和 tone 寫回寫反，adapter 一直提議 `t1`。只對調標籤，仍可能被誤讀成兩種準備各有一個 lifetime，或其中一個就是 qubit T₁。複共軛根也可能有同一包絡衰減時間。

## Stop 的取捨

改寫入較長時間，可能拉長掃描而沒有可見慢尾。同一個 key 的新舊值也會來自不同判準。取消提案只停止更新，已存值仍優先。當時保留 `$qubit.ext.t1_with_tone` 的較短值與既有 fallback，請操作員看兩種準備的末端再調 Stop。普通 `$qubit.t1` 不變；校正無解當時[只發布分類比例，不擬合或提案](2026-11-23-singular-readout-analysis.md)，該分支亦在同日被取代。

當時的單輪離線 Analyze 用 21 個 0–100 µs 延遲，每個延遲和準備各 1,000 個合成 counts；HEAD `c15a15706`、執行 tree `b15f6735`，得到 11.16261 與 23.16890 µs。五倍 Stop 由 55.81 變 115.84 µs 是外推，不是 Run 實測。較短 Stop 的慢模包絡尚有約 9%，但沒有測慢模的絕對振幅，不能說總布居還差 9%。

另報 g/e 的 `1/(ge + eg)` 也不能決定 Stop，因為排除了經 Other 的路徑，tone 下的 pair 值不能當無 tone 的 qubit T₁。以振幅選模則要先定準備與可觀察量；例如有無 π pulse 的 `P(e)` 差值中，振幅大的模不一定決定尾端。[ADR-0071 的 manifold 先例](../adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1)和舊 `chain/t1`（基準版本的 `zcu_lab/v2/chain/t1/guide.md`，已刪除）都先定觀測量，沒有可直接沿用的振幅判準。

## 依據與限制

當時未定 plateau 的觀測量、容許偏差、擬合不能辨識尾端時怎麼辦，或初值能否跨 tone 條件沿用。歷史 probe 未入庫，落地靠同一 post-R11 基底的前後合成重跑，不沿用上面的數字驗收。初值來源與觸發未改，見[作者指南的 T1 初值](../../zcu_lab/v2/measure-authoring.md#t1-與等待)及 [ADR-0073 的表單初值](../adr/0073-measure-form-derivation.md#form-的形狀與初值)。[ADR-0092 的圖與 Writeback 分工](../adr/0092-experiment-figure-presentation.md#呈現規範)說明為何 core 報時間及品質、adapter 才提案。
