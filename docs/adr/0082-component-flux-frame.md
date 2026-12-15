---
status: accepted
date: 2026-10-27
---

# 0082 — Component flux frame

## Component 保存 offset 與 signed periods

**規則。** Component 的 offset 是所有儀器輸出為零時的 reduced flux，以 Φ₀ 為單位，不做 mod 1。各儀器只保存一個有限非零的 signed period，單位是儀器原生單位／Φ₀。正向換算是 offset 加上各儀器的值除以其 period；負 period 表示提高輸出會降低 flux。缺 period 或缺儀器值不貢獻，明寫無效值則報錯。Half／integer 由模型投影，不是每條線另外保存的錨點。

`flux_dev` 只指定主要或預設控制儀器，不參與公式，也不要求已校準。改名、註冊與 flux frame 共用的裝置名稱限制見 [ADR-0076〈未連線 device 改名〉](0076-device-activity-and-readback.md#未連線-device-改名)。文件只驗名稱語法；使用處才依自己的裝置資料查 membership，不新增 catalog。Component 欄位見 [Lab 的 Qubit flux frame](../../zcu_lab/components/README.md#qubit-flux-frame)，表單選用見[角色與引用](../../zcu_lab/components/README.md#角色與引用)。

**依據。** 使用者 2026-10-27 裁定零輸出 offset、各線獨立係數及預設儀器。以其他線的 integer 作錨點會讓第一條線無法獨立校準。Membership 與 detached device 的接線為 advisor 代裁，使用者未覆核。

## 量測 fluxdep writeback 與 app Export params 分開

**規則。** 量測 fluxdep 從擬合與同次 Run-start snapshot 提出 period 和 offset。Period 的大小可重校，原方向保留；被掃儀器的擬合位置取代其 snapshot 值，只扣一次。其他儀器以該次 snapshot 的值計入，不用目前 device cache 補。缺整份 snapshot 時無從還原其他線的貢獻；單台沒有觀察值不妨礙其餘值換算。量測端的拒絕與計算見 [Lab 的 fluxdep writeback 接縫](../../zcu_lab/v2/support/measure/README.md#fluxdep-writeback)。App 反解時，被掃儀器用該譜的資料軸，不用 snapshot 判斷。反解用的 acquisition snapshot 標量與單位由 [Device 的 `snapshot_scalar_values`](../../lib/zcu_tools/device/README.md#實驗控制與-acquisition-snapshot)取出，app 不自行解讀 driver settings。只有實際參與換算的其他儀器須比對單位，由 `analysis.flux` 檢查單位完全相同，不換算。詳見 [App 的 predictor 反解](../../lib/zcu_tools/gui/app/fluxdep/README.md#export_fluxdep_fit)。

獨立 fluxdep app 的 Export params 更新能量與選定 `flux_dev` 的 period，不改 component offset；當批資料的對齊只屬於該批的 predictor。多批量測之間可能發生 flux jump，單筆對齊不能用來決定目前的 component offset。[Fluxdep app 的 Export params](../../lib/zcu_tools/gui/app/fluxdep/README.md#entry-and-export)說明其結果與略過情形。

**依據。** 使用者 2026-10-27 指出跨批資料可能有 flux jump，不能套成一份共同 offset。Advisor 於 2026-10-27 代裁快照解讀、單位比對與被掃儀器使用掃描軸的分工（當時 ADR-0072〈Device snapshot 標量的解讀 owner〉，Git `257e8cc3a`）。使用者未覆核。

## Record 與分析

**規則。** 實驗作者配對同次 Run 快照與固定的 flux frame，把量測當時的證據寫進 record。接受提案不重讀 live point、aliases 或 device，也不拿新校準覆蓋當時的 frame。裝置改名不改歷史。RecordTable 保存 producer 證據，不負責 flux 物理；分析函式按顯式 flux、該列 frame、明傳 fallback 的順序取證據。Fallback 的儀器值須使用相符的單位，不暗中換算。格式、缺值與 fallback 檢查見 [RecordTable 的作者 flux 換算](../../lib/zcu_tools/resources/record_table/README.md#作者-flux-換算)，adapter 組裝輸入及缺 Run 快照時是否提案，見 [GUI、Workflow 與 Notebook 的 record policy](../../zcu_lab/v2/measure-authoring.md#record-policy)。

**依據。** 此分工沿用使用者 2026-10-25 裁定的中立 RecordWriteback，及 2026-10-27 對歷史資料對齊與目前 component 校準的區分。只保存儀器值，發生 flux jump 或重校後就無法還原該次 flux。

## Flux 數學與元件的分界

**規則。** `analysis.flux` 擁有正向計算、單儀器投影與 offset 反解，只收中立型別及 caller 提供的值與單位。不讀 component、alias、cache 或硬體。Lab provider 轉換 component，組合根把 `ComponentFluxContext` 注入 app，GUI、MCP、workflow 與模擬 startup 都用共用入口，不重算仿射式。模擬 predictor 與 `simulate.fluxonium.physical_fit` 只收 reduced flux 與能量。Workflow FrequencyModel 保留單儀器的 native alignment；caller 用 `analysis.flux` 投影輸入，並將 Fit 的 Φ₀ correction 換回 native bias。不另開接收 native input 的 analysis 或 simulate 入口。共用數學介面見 [analysis 的多儀器 flux 座標](../../lib/zcu_tools/analysis/README.md#多-device-flux-座標)。[ADR-0072〈可執行投影〉](0072-module-boundaries.md#可執行投影)的 C14、C16 禁止 framework 反向匯入 lab 定義。單儀器對齊與修正量反算見 [Workflow 的 `FrequencyModel`／`FrequencyTracker`](../../zcu_lab/workflows/common/frequency_tracking.py)。

**依據。** 使用者 2026-10-27 確認投影及反解工具介面，並授權 advisor 決定 provider 與 caller 責任。Advisor 2026-10-28 代裁以 reduced flux 交接，使用者未覆核；另一個 native 入口只會重複同一個換算。

## Component 文件版本與升級

[ADR-0090〈Component 文件版本與明確升級〉](0090-working-document-validation.md#component-文件版本與明確升級)定義長期升級的責任。舊線的參考點、保留 half 分支的方法與缺主來源時的處置見 [Component flux 格式歷程](../storage-format-history/component-flux-v3.md)；轉換操作見 [Flux 升級指南](../flux-migration.md)，套用前另查[逐檔備份位置](../parameter-upgrades.md#備份位置)。
