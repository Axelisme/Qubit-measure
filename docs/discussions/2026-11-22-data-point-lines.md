---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#呈現規範
  - ../../zcu_lab/v2/figure-style.md
  - 2026-11-22-presentation-rules.md
  - 2026-11-22-shared-presentation-facts.md
basis:
  repo:
    previous_rule: 9888a2df31f9691562c6c01f0deb8980fba1ad64
    verified_candidate: 53efb4dbc5a0fabb968198b53c067791344a66cc
  external: []
---

# 一維量測點有擬合就不連線，能估 shot SEM 就畫棒

## 結論

使用者 2026-11-22 裁定，Run 和 Analyze 的一維連續掃描全面套用同一規則：沒有擬合曲線就連接量測點，有擬合就只畫點和可用的誤差棒。Spectrum 有現成 shot 資料可估 SEM 時也畫棒，取消[原呈現規範](2026-11-22-presentation-rules.md)的峰位例外。類別軸不連線，IQ 散點與二維圖不套這條規則。[呈現指南 R8](../../zcu_lab/v2/figure-style.md#r8圖型對應資料)有線型規則；[ADR-0092〈能推導的誤差棒都畫〉](../adr/0092-experiment-figure-presentation.md#能推導的誤差棒都畫)有目前的資料要求。

## 為什麼 Run 和 Analyze 都改

Local Z、Conditional Phase 的 Live 只有點，趨勢難追；部分 Rabi Analyze 卻把量測點和密網格模型各連一條，難辨哪條是擬合。使用者希望在 two-tone spectrum、Rabi、Local Z 都能看出趨勢。只改 Live 能少動幾個 Analyze 呼叫點，但會留下模型和量測線混在一起；只修這幾族也會留著其他圖的問題。使用者的判準是：「如果拟合曲线本身就是连线的，那数据点就不用。但如果没有拟合曲线，那就要连线。」

Spectrum 沿用[共用 SEM 分工](2026-11-22-shared-presentation-facts.md)，由 analysis 用現成分類計數或 IQ 矩估計，實驗決定圖。只存平均的舊頻譜不能逆推單發散布。這次不為了畫棒新增取數統計，否則會牽動保存契約；只有平均值的圖留待各家族更新。

## Wrapped phase 只斷有疑義的線

−175° 和 +175° 都是真實估計值，直連卻會畫出假的穿零，讀者單看圖會以為跨過零點，違反 R0 的判讀要求。設計者代裁，相鄰代表值相差至少 180° 就不連；恰半圈兩個方向等長，不猜。缺值也斷開，原點與誤差棒保留。不靠 guide 解釋假線，不把整圖改成散點而丟掉其餘趨勢，也不延伸到 ±180° 製造可能被誤作 π crossing 的邊界點。改用 unwrapped 軸則會改變圖要回答的問題。

使用者同日覆核。例外用在 Conditional Phase、Heralded Conditional Phase 和 Local Z，不改 unwrap、π crossing 紅叉、擬合或寫回，不能用來從稀疏點判定真實相位路徑。原問答與離線圖未入庫；[Conditional Phase guide](../../zcu_lab/v2/two_qubit/conditional_phase/guide.md)提供操作員的判讀方法。Local Z 後來改畫累積相位，點放在最靠近直線的整圈上，只有缺值處斷線。
