---
date: 2026-12-04
status: active
superseded_by: null
related:
  - 2026-11-23-program-simulation-mixin.md
  - 2026-11-20-timeline-forward-jumps.md
basis:
  repo:
    discovery: 43b169fed855682a99f863c81bb4f3d117f6a0d6
    reviewed_changes: ddd459471a804dbc41d5327abe216ccf6e051815
  external:
    qick: "0.2.436"
---
# 原生 QICK 使用同一條模擬路徑

## 結論

2026-12-04，使用者要求模擬功能能獨立使用，接受要求安裝 `zcu-tools`，也同意兩個接點：外部腳本使用環境工廠，Program 作者加 simulation mixin。本次沒有另拆套件。原生 QICK 與 repo 擴展共用編譯資料流，Experiment、Run 與前端不辨認模擬來源。

## 怎麼讓原生 Program 接入

當時 repo 的 Program 已能透過 mixin 分流取數，原生 `AveragerProgramV2` 尚無完整接法。組裝方可重用 `zcu-tools` 的板子 loader 與模型工廠，不必先建立 Experiment 或 GUI。同一個 Notebook 可能跨 cell 使用環境，由呼叫者決定何時關閉。見 [ADR-0097〈獨立模擬的組裝與清理〉](../adr/0097-simulation-environment.md#獨立模擬的組裝與清理)。

使用者先提出共用編譯資料流。原生路徑欠缺編譯結構證據時，由該結構的 owner 補記。另寫 request builder 或重播作者呼叫都會再次解讀 QICK 已解出的時序與波形，可能讓兩條路徑分岔，因此未採用。見 [ADR-0083〈原生 QICK 與 repo 擴展共用編譯紀錄〉](../adr/0083-program-macros-and-timelines.md#原生-qick-與-repo-擴展共用編譯紀錄)、[Program 只經 mixin 接入模擬的先例](2026-11-23-program-simulation-mixin.md)和[具名往後跳轉的標記與拒收範圍](2026-11-20-timeline-forward-jumps.md#第一版跳轉的範圍與代裁)。

使用者也同意把已執行的原生 shot 尾段當作時長下界。比較保留實際脈衝和 ADC 視窗，沒有要求跨時鐘量化之後仍貼齊尾段；強求相等可能截短 ADC 視窗，或讓模擬計時與取樣時序分用兩套規則。換算由 [ADR-0084〈原生 QICK shot 時長下界〉](../adr/0084-simulation-integer-time-base.md#原生-qick-shot-時長下界)說明。本文沒有記時鐘設定和前後差值，不把這項接受當成定量驗收。

## 怎麼交接模擬來源

當時 Experiment 有辨認模擬 SoC 的路徑，GUI 與遠端狀態也會傳模擬旗標。旗標是自述，既不是實機證明，也不是實驗判斷工作點所需的資料。使用者要求刪去 `simulation_id`，並同意改由啟動方提供成功安裝後的 session log 路徑，讓接手者比對程序及最後一次安裝，核對 YAML 來源。不保留旗標、不改名放入 Run，也不開按 port 查日誌的新遠端通道，以免讓量測框架又得判定模擬來源。見 [ADR-0069〈實驗與 Run 不解析模擬來源〉](../adr/0069-experiment-core-and-frontends.md#實驗與-run-不解析模擬來源)與 [ADR-0067〈SoC 連線與模擬來源〉](../adr/0067-gui-application.md#soc-連線與模擬來源)。

這次沒有承諾未驗過的 QICK 版本相容。無法取得可對上目前 SoC 的日誌時，不從連線結果猜來源。看哪些紀錄才能核對目前來源，見[模擬環境操作指南](../../zcu_lab/simulation_envs/README.md#查核目前的模擬來源)。原始問答未入庫。
