---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md#執行裝置與取消
  - ../adr/0083-program-macros-and-timelines.md
  - ../adr/0066-operation-lifecycle.md
  - 2026-11-21-ftf-stop-checkpoints.md
  - ../../lib/zcu_tools/program/v2/simulation/README.md
  - ../../lib/zcu_tools/program/v2/simulation/soc.py
  - ../../lib/zcu_tools/program/v2/simulation/mixin.py
  - ../../lib/zcu_tools/program/v2/simulation/binding.py
  - ../../lib/zcu_tools/program/v2/simulation/result.py
  - ../../lib/zcu_tools/simulate/adc/README.md
  - ../../lib/zcu_tools/simulate/adc/raw.py
  - ../../lib/zcu_tools/simulate/adc/_path_sampling.py
  - ../../lib/zcu_tools/simulators/ftf/environment/README.md#cooperative-stop
  - ../../lib/zcu_tools/simulators/README.md
basis:
  - "本 repo main 1bb899d61b38479fac11a92d5cc33d90dfe28088；既有 raw telemetry 基準 f05b15d9fb61f89f3b5c50271a7876d19d8908c7；EarlyStop owner 候選 4e6432abcc2f7883822f50617737880308826418"
  - "QICK 0.2.436，repo 以 pyproject.toml 與 uv.lock 固定版本"
---

# 當輪必需 raw 的取消檢查與發佈

## 結論

2026-11-21，designer 決定 integrated round 若需要 raw，SoC 須在 raw 抽樣、驗證和最後一次取消查詢都成功後，才入帳、發布並前移輪次。支援合作式取消的 source 只在該次呼叫借用查詢。這是依授權代裁，使用者在 2026-11-22 覆核接受。這不表示 5 秒放點目標已達成。[ADR-0094〈Integrated raw〉](../adr/0094-simulation-readout.md#integrated-raw)與 [ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)記責任邊界。

## 為什麼要改發佈順序

當時 `SimulationSoc.run_round()` 驗證 compact statistics 後，就替換 source 與 buffers、前移 index，`SimulationBinding` 也已入帳。Program 的 `SimulationAcquireMixin` 隨後才在原 backend catch 之外做 required raw。只補 `Cancelled` catch 無法撤回新輪；清空還會丟掉上一輪。若 QICK 的 `start_readout()` 先發布，`poll_data()` 才同步抽樣，Stop 或 raw 錯誤也會留下未成功交付的輪。

原診斷用 `chain/amp_rabi` 首 gain −0.3，`gain.expts=1`、100 reps、1 round、seed 123，只把 `low-snr.yaml` 副本的 `projection_weight_floor` 從 `1e-9` 改為 `1e-5`。一點含 554 outcomes、24 states、1 ADC、16 reads、每窗 304 samples。改前該輪 materialize 5.032161 秒，兩次取消查詢間隔 5.035913 秒，首個 event 4.940485 秒。沒有送 Stop；執行 commit `0aeff3a658` 與另量的修後局部間隔見歷史版本 Git `15f1ba46a:docs/adr/0078-evolution-module-boundary.md`〈FTF Stop 用合作式檢查點，設計上 5 秒內〉，原始收據未入庫。放點目標見 [ADR-0097](../adr/0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)。這只定位查詢盲區，不代表 51 點首輪、floor `1e-9` 或 GUI retained-cache。Low-snr 的 DC bias 也與 FTF-demo 不同。

## 選定的交付邊界

Program 按輪明示 `require_raw`，另定 optional `CancellableRawShots.materialize_cancellable(reps, avg_level, *, cancel=...)`。ADC 結構符合介面，不 import Program，也不留 query。只實作兩參數 `RawShots.materialize` 的 source 仍可用，由 SoC 在同步呼叫前後查詢。若一律替簽名加 `cancel=None`，white-noise、Six wrapper 等也得遷移，否則收到新 keyword 就會拋 `TypeError`。這能少一個 optional protocol，但靠捕捉 `TypeError` 回退可能把 source 自己的錯誤當作相容性問題。

SoC 先驗證並 detach compact result，再抽與驗 raw、建立 transport buffers，然後做最後一次 Stop 查詢。通過才入帳、發布、前移 index。Binding 保留 snapshot／execute／pacing 的計時窗，raw 驗證與抽樣不計入 physical clock credit。若在最後查詢前或當下觀察到 Stop，或先遇到 `Cancelled`、raw 錯誤，就保留上一完成輪，不交出當輪。Program 取得獨立可寫副本，不共用 SoC buffer，也不重抽。

QICK `start_readout()` 同樣明示需要 transport raw，成功才可 poll。QICK 簽名、ADC/channel 次序和 poll 格式不改。直接 `run_round()` 與 statistics-only 路徑仍 compact；完成輪的 getter（含 round hook 內）照舊 lazy。把 query 留在 adapter/source 會污染晚取 raw；一律 eager 則破壞 statistics-only 捷徑。拆成即時與延遲兩種 source，又要重複管理身分與輸入壽命。Raw telemetry 仍只計一次，含 acquire 內失敗的 materialize，不計下游 shot processing；成功的 deferred getter 可按原 acquire identity 補充紀錄。見 [simulation 的 transport raw、Stop 與提交](../../lib/zcu_tools/program/v2/simulation/README.md#numeric-contract-and-extension-points)、[完成輪的時鐘補時](../../lib/zcu_tools/program/v2/simulation/README.md#completed-round-credit)與 [raw 計時投影](../../lib/zcu_tools/program/v2/simulation/README.md#raw-materialization-timing)。共用欄位見 [acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)。ADC 內的查詢位置見 [Integrated raw shots](../../lib/zcu_tools/simulate/adc/README.md#integrated-raw-shots)。

## 沒有擴大的契約

Stop 若在最後查詢通過後才到，不再查一次；已發佈的輪不回滾。Processor 或 hook 失敗照常傳出。把 catch 擴到 processor 可能把真錯誤當成 Stop。若把 transport、clock、processor、hook 和 aggregate 全做成 pending transaction，就要加 stage／commit API 或 callback，重定義直接呼叫者、getter 與 QICK adapter 的可見提交點，而 reducer 的副作用未必能撤回。若有既有 caller 需要再另做設計與驗證。零輪仍由 `EarlyStopMixin` 收尾，不交 SoC 判定，[先前 Stop 討論](2026-11-21-ftf-stop-checkpoints.md)記其用法。此決定沿用 [ADR-0066 的取消與錯誤區別](../adr/0066-operation-lifecycle.md#取消與互動)，與 [ADR-0072 的封閉 simulate 子模組](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)；query 與 `Cancelled` 留在 `simulate.boundary`。

上面的改前單點沒有量新查詢點的間隔或開銷；檢查點也不中斷單一同步步驟。若需靠加速算法、調 RNG 批次或改啟動等待達成放點目標，要另裁定。沒有操作實機；實機與 decimated Stop 行為不變。
