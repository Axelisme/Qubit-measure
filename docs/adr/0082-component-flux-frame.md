---
status: accepted
date: 2026-10-27
---

# 0082 — Component flux frame

## Component 保存 offset 與 signed periods

**規則。** Component 的 offset 是所有儀器輸出為零時的 reduced flux，以 Φ₀ 為單位。相差整數的 offset 在物理上等價；存檔接受任何有限值，不限制範圍。各儀器只保存一個有限非零的 signed period，單位是儀器原生單位／Φ₀。正向換算是 offset 加上各儀器的值除以其 period；負 period 表示提高輸出會降低 flux。缺 period 或缺儀器值不貢獻，明寫無效值則報錯。Half／integer 由模型投影，不是每條線另外保存的錨點。

`flux_dev` 只指定主要或預設控制儀器，不參與公式，也不要求已校準。改名、註冊與 flux frame 共用的裝置名稱限制見 [ADR-0076〈未連線 device 改名〉](0076-device-activity-and-readback.md#未連線-device-改名)。文件只驗名稱語法；使用處才依自己的裝置資料查 membership，不新增 catalog。Component 欄位見 [Lab 的 Qubit flux frame](../../zcu_lab/components/README.md#qubit-flux-frame)，表單選用見[角色與引用](../../zcu_lab/components/README.md#角色與引用)。

**依據。** 使用者 2026-10-27 裁定零輸出 offset、各線獨立係數及預設儀器。以其他線的 integer 作錨點會讓第一條線無法獨立校準。Membership 與 detached device 的接線為 advisor 代裁，使用者未覆核。

## 量測 writeback 與獨立分析匯出

**規則。** 量測 fluxdep 從擬合與同次 Run-start snapshot 提出 period 和 offset。同一張譜不因整個 flux frame 變號而改變，不能單靠譜判定新儀器的相對方向。沒有已存 offset，也沒有其他儀器的 period 時，把 offset 約化到 [0, 0.5] 來定方向，兩端取正。被掃儀器自己的 period 不影響這條規則。已有 offset 時，保留被掃儀器的原方向；新儀器比較正負方向的 offset，取離已存值最近者，一樣近取正。寫回選最接近已存 offset 的整數分支。若沒有已存 offset，但其他儀器有 period，offset 取 mod 1，已有方向就保留，新儀器取正。

未掃儀器只取同次 snapshot，不用目前 device cache 補。被掃線的位置如何替代 snapshot、缺值何時可繼續，見 [`fluxdep_writeback_items` 的 snapshot 契約](../../zcu_lab/v2/support/measure/writeback_helpers.py)與 [Lab〈Fluxdep writeback〉](../../zcu_lab/v2/support/measure/README.md#fluxdep-writeback)。

獨立 Fluxdep 的 `gui.app.fluxdep.core.export_fluxdep_fit` 用目前的 fit 取得能量，用目前所有已對齊的譜推導 predictor 的 offset 與 signed periods。推導用該批譜的對齊線、flux jump 與同次 snapshot，不讀 component 或 live device。選填的寫回讀取當前 global，只更新已宣告的能量與推導出的 period，不讀 `flux_dev`、不比對 component 單位、不改 component offset。不同批次可能經歷 flux jump，資料集的對齊不能代替目前的校準。Flux 與 fit 各看當前對應步驟的狀態，不用匯出當下的選區決定參與的譜，工作檔不另存 fit 對應的來源譜清單。

**方向。** 保留 component 已有的方向，即使兩台既有方向與推導的相對方向衝突也只警告。新儀器參照相對方向可解的共同儀器，無可用參照時寫正值並警告。若 component 沒有任何 period，沿用 predictor 選中的方向，即使部分方向不確定：資料可能已排除全正，也不應無故與 predictor 分歧。多儀器無任何 snapshot，或無自洽解而整組靠猜時，predictor 仍匯出，先假定儀器方向同號，再隨 offset 約化，並附警告。整組靠猜時，寫回仍保留既有方向，新儀器用正值。若這時 component 沒有任何 period，全部寫正值並警告，不沿用 predictor 約化後的號。

**邊界。** `analysis.fluxdep.flux_frame` 擁有[資料集推導及寫回方向](../../lib/zcu_tools/analysis/fluxdep/flux_frame.md#推導-predictor-flux-frame)。Lab 的 [`plan_fluxdep_export`](../../zcu_lab/fluxdep_export.py) 將結果對應到 component 欄位；框架不解讀這些 lab 欄位。何時要同時選 Entry 與 Qubit，以及驗證與提交順序，見 [ADR-0072〈分析 app 的輸出與寫回〉](0072-module-boundaries.md#分析-app-的輸出與寫回)。

**依據。** 使用者 2026-10-27 指出跨批資料可能有 flux jump，不能套成一份共同 offset。使用者 2026-12-17 裁定量測寫回的方向與 offset 分支。使用者 2026-12-16 裁定輸出 frame 與能量各自取對齊與 fit 狀態、寫回方向，以及空 period 時沿用推導方向的例外。原始討論未入庫。

## Record 與分析

**規則。** 實驗作者配對同次 Run 快照與固定的 flux frame，把量測當時的證據寫進 record。接受提案不重讀 live point、aliases 或 device，也不拿新校準覆蓋當時的 frame。裝置改名不改歷史。RecordTable 保存 producer 證據，不負責 flux 物理；分析函式按顯式 flux、該列 frame、明傳 fallback 的順序取證據。Fallback 的儀器值須使用相符的單位，不暗中換算。格式、缺值與 fallback 檢查見 [RecordTable 的作者 flux 換算](../../lib/zcu_tools/resources/record_table/README.md#作者-flux-換算)，adapter 組裝輸入及缺 Run 快照時是否提案，見 [GUI、Workflow 與 Notebook 的 record policy](../../zcu_lab/v2/measure-authoring.md#record-policy)。

**依據。** 此分工沿用使用者 2026-10-25 裁定的中立 RecordWriteback，及 2026-10-27 對歷史資料對齊與目前 component 校準的區分。只保存儀器值，發生 flux jump 或重校後就無法還原該次 flux。

## Flux 數學與元件的分界

**規則。** `analysis.flux` 擁有正向計算、單儀器投影、offset 反解與單次掃描的方向校準（`calibrate_device`），只收中立型別及 caller 提供的值與單位。不讀 component、alias、cache 或硬體。呼叫端用共用入口，不重算仿射式。模擬 predictor 與 `simulate.fluxonium.physical_fit` 只收 reduced flux 與能量。Workflow FrequencyModel 保留單儀器的 native alignment；caller 用 `analysis.flux` 投影輸入，並將 Fit 的 Φ₀ correction 換回 native bias。不另開接收 native input 的 analysis 或 simulate 入口。共用數學介面見 [analysis 的多儀器 flux 座標](../../lib/zcu_tools/analysis/README.md#多-device-flux-座標)。[ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)的 C14、C16 禁止 framework 反向匯入 lab 定義。單儀器對齊與修正量反算見 [Workflow 的 `FrequencyModel`／`FrequencyTracker`](../../zcu_lab/workflows/common/frequency_tracking.py)。

**依據。** 使用者 2026-10-27 確認投影及反解工具介面。Advisor 2026-10-28 代裁以 reduced flux 交接，使用者未覆核；另一個 native 入口只會重複同一個換算。

## Component 文件版本與升級

[ADR-0090〈Component 文件版本與明確升級〉](0090-working-document-validation.md#component-文件版本與明確升級)定義長期升級的責任。舊線的參考點、保留 half 分支的方法與缺主來源時的處置見 [Component flux 格式歷程](../storage-format-history/component-flux-v3.md)；轉換操作見 [Flux 升級指南](../flux-migration.md)，套用前另查[逐檔備份位置](../parameter-upgrades.md#備份位置)。
