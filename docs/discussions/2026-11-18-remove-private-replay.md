---
date: 2026-11-18
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0084-simulation-integer-time-base.md
  - ../adr/retired/0077-numerical-plans-and-replay.md
basis:
  repo:
    main: d45e87637975cbbfffa566a8888635dbebe28834
    candidate: c6f6582f75f241a6745b4881f8757473eefd9548
---

# 移除 private replay

## 結論

2026-11-18，使用者裁定移除 FTF 與 single-fluxonium 的 private replay，沒有保留讀取或轉換舊 archive 的入口。除錯改讀當次的 debug capture manifest，不再要求逐位重算。

## 問題

當時兩個環境有各自的 `replay_round`。Archive 保存已量化的控制、模型與有效設定、版本，以及各輪的裝置快照與可交還數值模組的 opaque 收據，不存 IQ 或 density。`d45e87637` 的 FTF replay 測試把重算後的 state counts 和通道總和逐位比對，也另驗整合取數重算出的 raw shots。

開發動態維度時，replay 須保存每次選到的維度。它還一度要求求解使用一致的形狀，使啟動 pilot 的門檻從 8 條 timeline 提到 16 條。[動態維度的前置成本取捨](2026-11-18-ftf-dynamic-dimension.md)記使用者後來否決 16 條且不保留 pilot 解的方案。數值改動也得更新 replay 版本與 metadata。檢查 `d45e87637` 時，這個入口約有 560 行程式和 740 行專用測試，GUI 與 `zcu_lab/` 都未呼叫。

使用者認為資訊應直接寫在可開關的 debug dump 裡。若還得重跑額外算法才查得到，就該補 dump，不該讓優化配合舊存檔。只刪 FTF 可讓 FTF 求解不必遷就 replay，卻會留下 single-fluxonium 用的共用模組與版本核對。凍結 replay、讓用了新優化的 round 回報不支援，雖不必立刻改存檔，仍得逐一判斷數值改動會不會破壞舊 archive。[退役 ADR-0077](../adr/retired/0077-numerical-plans-and-replay.md)移除的是 Engine 的 numerical planner 與 checked plan replay，不是這套環境取數的 archive；相同的是都不為重算保留舊入口。

## 改用哪份資料

候選 `c6f6582f7`（測試核對 FTF 脫離 acquire 的 round 仍發布實錄，且 telemetry 指回該檔） 的 manifest 記錄 Engine 輸入與各列實際 route；此次只補除錯所需的 acquire 與 round 資訊，包括成敗、seed／sequence、每輪 DC、model identity 和有效設定。現行欄位分見 [Routing JSONL extras 的所選維度與 pilot 診斷](../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)、[Engine capture 的 sampled RWA 抽查](../../lib/zcu_tools/simulate/evolution/README.md#engine-capture)兩組資料不由這次移除設定欄位契約。

現行入口見 [模擬器 debug capture 的啟用和讀取方式](../../lib/zcu_tools/simulators/README.md#debug-capture)。除錯資料的模組歸屬見 [ADR-0072〈模組定位〉](../adr/0072-module-boundaries.md)。另見 [ADR-0078〈優化優先於周邊約定；除錯靠 dump，不靠重算〉](../adr/0078-evolution-module-boundary.md)的現行優化原則，及 [ADR-0084〈取捨與範圍〉](../adr/0084-simulation-integer-time-base.md)的舊 request 格式相容性取捨。原始工作檔未入庫。
