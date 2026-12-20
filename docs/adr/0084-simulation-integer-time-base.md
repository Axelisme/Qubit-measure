---
status: accepted
---

# 0084 — 模擬 request 的整數時基

## 時間契約

Program 從 `soccfg` 取出 tProc 及已宣告 generator、ADC 用到的時鐘，交給 `zcu_tools.simulate.boundary.TimeBase`。`TimeBase` 不讀板卡設定，以各時鐘有理數頻率的最小公倍數作為該 request 的 tick 頻率。只用 tProc tick 會遺失其他時鐘的格點；以浮點微秒加總，即使固定 seed，也可能因運算順序得到不同取樣座標。只調整加總順序只能固定其中一條計算路徑。

Program 從[編譯快照建立 request](0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)，用同一時基填時間；消費端不從浮點微秒重組時間。額外宣告合法、但不參與既有事件的異質時鐘通道，可以改變 tick 大小。相同輸入與 seed 下，既有事件的物理時間與 I/Q 不變。[額外宣告 generator 的回歸案例](../../tests/simulators/single_fluxonium/environment/test_clock.py)比較 decimated backend 的 ADC trace 位元。測試手建 request 也要落在格點上。Planner 從 request 取得時基，template 不另存一份；會受時基影響的 plan 與 preparation 快取把它納入 key。

物理模組在整數域組好 ADC 網格。`TimeBase.ns` 換算浮點 ns，`TimeBase.exact_ns` 保留載波參考時刻的有理數 ns。消費端不自行換算 tick；演化 track 保留參考，不把載波相位外推到整發零點。[`TimeBase`](../../lib/zcu_tools/simulate/boundary.py) 定義精確範圍與超界行為；[模擬取數的數值契約](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)說明 drive 與 readout 如何保留原編譯格點。一般 pulse 不重對齊 2 ns：只重對齊 drive 會移動它相對於 readout 的起點，也可能改變長度，這種對齊不代表硬體的跨時鐘或播放延遲。FTF 的 2 ns 是[快磁通的局部數值格點](../../lib/zcu_tools/simulators/ftf/environment/README.md#flux-pulses)，其端點契約是用精確時間就近取格，平手取偶數。物理模型的頻率、時間與衰減率單位見 [ADR-0071〈共用單位契約〉](0071-coherence-units.md#共用單位契約)。

**依據。** 使用者 2026-10-31 裁定採用整數 request。這項裁定只改時間表示。平移不變性、整數 DDS 相位、ADC 相對動力學與首樣點是否對齊 ADC 時鐘留待另外決定。

### 模擬 round 時長

編譯後的整輪物理時長只供模擬 binding 使用。加總不受單一 request 的整數或 ns 捨入範圍限制，避免長取數因總時長而失敗。逐點時長、relax delay 與 reps 的計算見 [Program Simulation〈Round pacing〉](../../lib/zcu_tools/program/v2/simulation/README.md#round-pacing)。一般估時仍由 Program 的 `shot_time_s` 負責，不依賴模擬時基。這個時長供 binding 的[輪間補等](../../lib/zcu_tools/program/v2/simulation/README.md#round-pacing)與[完成輪次的時鐘補時](../../lib/zcu_tools/program/v2/simulation/README.md#completed-round-credit)使用。

**依據。** Advisor 2026-10-31 代裁計算契約；使用者 2026-11-23 覆核將 owner 移入模擬子包的代裁，保留原公式。mixin 與一般 Program 的分界見 [ADR-0072〈真實 acquire 與模擬邊界〉](0072-module-boundaries.md#真實-acquire-與模擬邊界)。

### 原生 QICK shot 時長下界

原生模擬單點時長取兩者中較大者：實際執行到的編譯 shot 結尾，或跨時鐘換算後涵蓋完整 pulse、ADC 視窗與 body 再加一次量化 relax 的時長。QICK 未發出尾段 delay 時不另加 relax。分支跳過晚到的 pulse 不會截短仍執行的尾段；較晚結束的 ADC 視窗也不截到編譯結尾。這是模擬物理時長的下界，不是牆鐘門檻，不改單輪公式、repo 擴展路徑或實機編譯。Frontend 把 relax 留在獨立欄位，讓 round helper 合計一次；見[編譯時長如何區分 body 和 relax](../../lib/zcu_tools/program/v2/simulation/README.md#round-pacing)及[`include_shot_tail` 如何扣除已另記的 relax](../../lib/zcu_tools/program/v2/simulation/_compiled_output.py)。

**依據。** 使用者 2026-12-04 裁定以使用體感相近為準，未設定量時長門檻，見[原生 QICK 為何使用時長下界](../discussions/2026-12-04-native-qick-simulation-boundary.md#怎麼讓原生-program-接入)。

## 取捨與範圍

時基表示取樣座標，不負責猜 ADC 頻率。Frontend 使用具名設定及保有同一來源的修改或 sweep 所指定的物理頻率。若讀出窗起點只剩沒有具名來源的 ADC 頻率字，編譯時拒絕：同一頻率字可能對應多個物理頻率，不能從字值選出作者的意思。視窗中的等值更新不另解出新的物理頻率。見 [compiled frontend 的頻率來源及錯誤契約](../../lib/zcu_tools/program/v2/simulation/README.md#compiled-request-builder)。

**依據。** 使用者 2026-11-21 裁定，見 [為何不在 ADC 用 DDS 同餘類猜頻率](../discussions/2026-11-21-raw-adc-word-reject.md)。
