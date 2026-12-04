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

這次採用已安裝的 `zcu-tools`，不另拆套件。組裝方用環境工廠，Program 作者加 mixin。原生 QICK 與 repo 擴展共用編譯資料流；Experiment 與前端不辨認模擬來源。現行規則見 [ADR-0072](../adr/0072-module-boundaries.md#獨立模擬的組裝與清理)、[ADR-0083](../adr/0083-program-macros-and-timelines.md#原生-qick-與-repo-擴展共用編譯紀錄)、[ADR-0084](../adr/0084-simulation-integer-time-base.md#原生-qick-shot-時長下界)、[ADR-0069](../adr/0069-experiment-core-and-frontends.md#實驗與-run-不解析模擬來源) 與 [ADR-0067](../adr/0067-gui-application.md#soc-連線與模擬來源)。

## 問題

當時的 Program 已能在 mixin 內分流取數，但原生 `AveragerProgramV2` 要如何取得同樣的模擬資料，尚無完整的接入方式。Experiment 另有辨認模擬 SoC 的路徑，GUI 與遠端狀態也傳遞模擬旗標。這些資訊不是實驗判斷工作點所需的資料，也不能證明當前接了實機。

## 考慮過的選項與比較

- 組裝端可重用 `zcu-tools` 內的板子 loader 與模型工廠。這讓外部腳本不用建立 Experiment 或 GUI。環境留給呼叫者關閉，因為同一個 Notebook 會跨 cells 使用它。
- 原生 QICK 與 repo 擴展可以共用編譯紀錄。遵循[模擬只經 mixin 接入的先例](2026-11-23-program-simulation-mixin.md)與[具名往後跳轉的限制](2026-11-20-timeline-forward-jumps.md)。原生路徑缺少編譯結構證據時，在其擁有者補記；不在 request builder 增加第二套時序解讀。
- 來源記在成功安裝後的 session log。啟動方提供路徑，讓接手者核對程序和最近一次安裝。這保留操作交接所需的 YAML 來源，不把來源當成 Run 資料或模型真值。
- 將已執行的原生 shot 尾段當下界。比較時保留實際脈衝和 ADC 視窗，不要求不同時鐘量化後仍精確貼齊編譯尾段。

## 被否決的選項與理由

- 另拆安裝套件。使用者要求能單獨使用，不要求單獨發佈。
- 另寫原生 request builder，或重播 Program 作者的呼叫。兩者都會重新解讀 QICK 已解出的時序與波形，讓原生和擴展行為可能分岔。
- 保留模擬旗標、改名放入 Run，或新增按 port 查日誌的遠端通道。旗標是自述，不是實機證明；這些做法又會把來源判定帶回量測框架。
- 強制短到與編譯尾段精確相等。跨時鐘換算時會需要截短完整 ADC 視窗，或把實際取樣時序和模擬計時拆成兩套規則。

## 留下的問題

沒有對未驗過的 QICK 版本承諾相容。若接手時拿不到可對上目前 SoC 的日誌，不從連線結果猜來源。

## 依據

2026-12-04，使用者說「我可以要求安裝zcu-tools，但模擬功能應該要能單獨使用。」「你建議的兩個接觸點我同意。」使用者先提出共用編譯資料流，並要求「實驗不要再解析模擬資訊，刪掉simulation_id資訊。」對以 session log 交接來源答「好，可以」，對原生 shot 時長下界答「可以，對人體感差不多就好」。原始問答未入庫；各項裁決的適用邊界與原話見上列 ADR。
