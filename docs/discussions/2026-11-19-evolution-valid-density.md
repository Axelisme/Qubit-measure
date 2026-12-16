---
date: 2026-11-19
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-18-short-dop853-dp54.md
basis:
  repo:
    control: d45e87637975cbbfffa566a8888635dbebe28834
    first_bad: f7e610d7f6fe01931b40ab1616859a95958a613e
    fix_merge: 5f9b658b266204b22e6dce42053f00e0c14eb627
---

# Evolution 輸出合法 density

## 結論

2026-11-19，使用者裁定由 `Engine.evolve` 修正回傳給讀出的 density。修正量不超過該次演化的精度預算時，才採用投影後的合法 density；超過就回報數值失敗。這項修正涵蓋 CPU 和 OpenCL 的輸出，不動同一次 evolve 內部的 prefix。當時的修正落在 `Engine.evolve`；2026-12-07 的 `65a025b02` 才將其移到 `zcu_tools.simulate.routing.evolve`。現行條文見 [ADR-0078〈Evolution 輸出合法 density〉](../adr/0078-evolution-module-boundary.md#evolution-輸出合法-density)。

## 為什麼由 Engine 修

當日 FTF 離線模擬的雙 qubit heralded 實驗都以 `initial density must be positive and trace one` 失敗。同一判別案例在 `d45e87637` 通過，下一個 commit `f7e610d7f` 是第一個失敗版本，首次把 DP5(4) 用在短 CPU row。[短列效能驗收](2026-11-18-short-dop853-dp54.md)用的是後續另做排程校準的 `62844ad96`，不是首壞版本的量測。

診斷案例先把 density 投影為 rank-one 純態，再讓 F1、F2 同時播放 50 ns 高 gain ramp。現行 [FTF cavity 程式](../../lib/zcu_tools/simulators/ftf/environment/cavity.py)可查投影和後段演化的交接，不含這次診斷的輸入。診斷這一段時，CPU DP5(4) 回傳的矩陣仍為 Hermitian，trace 為 1，但最小特徵值是 −2.4e−6。純態在合法 density 的邊界上，積分誤差足以讓原為零的特徵值變成負數。當時的密度元素誤差目標是 `2e-3`；DP5(4) 符合這項驗收，但下一段延續演化要求輸入的最小特徵值不低於 −1e−8。下一段拒收是正確的；原驗收沒有檢查這個合法性條件。

放寬下一段的檢查會把負 population 交給讀出抽樣，讓下游各自處理。這是放寬後的風險；本文沒有記當時抽樣是否已出現負機率。只把純態起始的段換回 DOP853 也不能保證積分誤差小於 `1e-8`。整體撤回 DP5(4) 則會失去短列 CPU 加速。

## 驗證範圍

修正合入 `5f9b658b2`。當時兩個 FTF 重現案例各量一次，投影約占各自 evolve 總時間的 0.05%–0.09%；沒有量更大的 density batch。OpenCL DP5(4) warmup 診斷曾得到 −4.6e−5 至 −7.8e−5 的最小特徵值；預算內由同一輸出修正處理，未另驗實際取數的 OpenCL 路徑。原始工作檔未入庫，本文沒有記診斷與耗時各用哪個 commit。查[現行容差、輸出投影與失敗條件](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)。實作見 [`zcu_tools.simulate.routing.evolve` 的輸出](../../lib/zcu_tools/simulate/routing.py)與 [density 檢查和投影](../../lib/zcu_tools/simulate/evolution/_validation.py)。
