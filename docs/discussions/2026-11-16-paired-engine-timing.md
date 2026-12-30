---
date: 2026-11-16
status: superseded
superseded_by: ../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
basis:
  repo_commit: c82f24522e8009defb7567a17abffe677a85821e
  external_sources:
    - Numba 0.65.1, numba/core/dispatcher.py, accessed 2026-11-17
---

# 成對 Engine 計時的 process、身份與統計

## 結論

成對比較採單一入口 `tools.paired_benchmark`。使用者 2026-11-16 確認了區塊比值、median／IQR、校準與最終比較共用估計量，以及兩側共用 telemetry 模式。Designer 另定四項 clock 判定如何合併；同日也定了 process 邊界、first 每 child 一筆。這些方法選擇不記為使用者追認。

## 為什麼 warm 留在同一個 process，first／cold 不留

[Numba 0.65.1 dispatcher](https://github.com/numba/numba/blob/0.65.1/numba/core/dispatcher.py) 先找 process 內已有的 signature，沒有才載入 disk cache 或編譯。因此在長駐 process 換 Engine 或 session，量到的是已載入部分機器碼後的新 session，不能代表第一次 evolve。另用不同 disk-cache 狀態比較兩版，也會把編譯或讀取成本混進版本差異。在首次 import 模擬器的 Numba 工具前設定快取根，見[機器碼快取命名規則](../../lib/zcu_tools/simulate/README.md#numba-machine-code-cache)。較早的[首 acquisition 快取對照](../../lib/zcu_tools/simulate/README.md#measured-performance)有快取命中的秒數與不含 import 的範圍，不是此次驗收。

當時 controller 直接管 child，不另加一層轉送或清理。Warm 每側保留一個 child；first 先每側用一個丟棄的同 workload child 暖 disk cache，再逐筆開新 child，讀取同側既有 namespace；cold 每筆用全新空 Numba cache parent，結束即清理。先前否決每筆新 child，是怕 warm 重建、啟動成本難以排除；這次只有 first／cold 每筆新開，且啟動和 import 都在 timer 外。Spawn 到 ready 沒有判定用它，所以不另計。當時也沒有 caller 要量已暖機 child 內的新 session。三種情境只近似 GUI 連續 acquire、已有 disk cache 的首次 acquire、升級後空快取的首次 acquire；GUI 有常駐 Engine，首次計時不含 GUI 建構。

First 每 child 只呼叫一次既有 `SampleRunner(mode="first")`。[Pareto 首筆超過 60 秒時補 warm 的規則](2026-11-16-shared-simulator-measurement.md#為何只共用計時)沒有搬來：無人讀這份補量，失敗卻會連成功的 first 一併變成失敗，還多一次超過 60 秒的 evolve。既有 runner 量完會關掉 session，不能不改 API 而在同一 session 補量；也不該複製 60 秒門檻。若日後有 caller 要第一筆昂貴樣本後的 warm，再考慮由共用 owner 提供操作，讓成對工具與 `measure_modes` 共用。

## 兩側得先證明輸入相同

握手核對工具協定、physical 解碼版本、`SCENE_CACHE_VERSION` 與有序逐筆身份。兩側各從 codec 讀，共用快取或顯式覆寫都要查。Metadata hash 不能省：`companions` 和 `companions_by_target` 影響白名單，`expected_routes` 影響歸因。Physical hash 只比內容；若 reader 把 ns 改成 µs 卻未升版，相同 hash 也可能量錯。`SEGMENT_NUMERIC_VERSION` 管數值結果相容性，若用它當握手門檻，會拒絕本來就要比較的演算法改動，因此只留它作 provenance。

當時 index 和目錄由 `SCENE_CACHE_VERSION` 管，單筆容器另用字面 1，physical 內沒有版本欄。方案讓兩個格式版次先保持 1，不把版本寫進被雜湊的 payload，因此不改 bytes、hash 或 reference key，也不作遷移。當時定由升格式版次的 owner 在同一改動讓 producer 重建場景、重解受影響的參考。[ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接) 說明現行 codec 責任；[原凍結討論保留下來的 codec 與 solver-free 交接理由](2026-11-16-frozen-simulator-inputs.md) 記保留 key 與 solver-free 交接的理由。

## Telemetry 不能只開一側

ABBA 區塊取兩筆 candidate 的總秒數除以兩筆 baseline 的總秒數，再對 wall 與 process 分別取 median 和線性 IQR。兩側各執行 off/off 與 off/on 校準；有兩側和兩種 clock，共四個 overhead median。四項都在各自 noise IQR 內才兩側一起開 telemetry。任一項超出就兩側都關，另外跑同座標、空 history 診斷，不能把診斷當原樣本的 family 分解。

校準若採另一種估計量，噪聲基準就不再與速度比值對應。只檢查 wall 可能漏掉不對稱的 CPU 觀測成本；只檢查 process 會漏掉如同步 I/O 的 wall 開銷。兩側各選模式也會讓版本差混入記錄成本。

## 當時未做的驗收

正式實測還得先讓兩側有同一份入庫工具，再用同版量 noise floor、在獨占執行中跑診斷。這是實驗前置，不是握手另比工具原始碼的條件。CLI、K 與成本需先凍結並取得授權。Synthetic 協定測試不代表完成吞吐量或冷快取重建驗收。

握手、ABBA、clock 校準與 timer 邊界記在當時的工具說明（工具已刪除，見後記）；[ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接) 記責任；[共用計時討論](2026-11-16-shared-simulator-measurement.md) 說明為什麼 session、history 和 clock 不由成對 controller 重做；比值的零總和處理另見[樣本值域與正總和的取捨](2026-11-16-measurement-sample-durations.md)。原設計工作檔未入庫；上列 Numba 原始碼版本取自當時 lockfile，11-17 重讀。

## 後記（2026-12-30）

`tools.paired_benchmark` 已刪除，由[比較算法和版本](../../tools/simulation-benchmark.md#比較算法和版本)的單一命令接替。每個版本仍在自己的程序裡跑，也仍以正序加倒序抵消漂移。計時的演化一律不開選路統計，另跑一次取統計，所以不再需要 telemetry 校準。`first` 和 `cold` 模式沒有保留。
