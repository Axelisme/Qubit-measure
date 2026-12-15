---
date: 2026-11-18
status: active
superseded_by: null
related:
  - ../adr/0069-experiment-core-and-frontends.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0097-simulation-environment.md
  - 2026-10-16-ftf-simulation-speedup.md
  - 2026-11-17-dop853-speed-route-summary.md
basis:
  repo:
    main: 9171e9234645049674d8721b04b555296c01ae00
    integration: ddb9ba02c77e6204042f9375bbfd50105682ff42
    paired_measurement: 544af11bf874cd66625719a5b962feedf093abcb
  external:
    pyopencl: 2026.1.5
    intel_arc_linux_opencl_driver: 26.40.40196
---

# `dop853` 的 OpenCL GPU backend

## 結論

2026-11-18，使用者選擇在 Windows 和 Linux 提供可選的 OpenCL backend。`dop853` 合格且可獨立演化的 timeline 段成批送到支援 FP64 的 GPU，批內每條 timeline 當次就緒的積分段用一個 work-group；沒有套件或合格裝置，預設走原 CPU 路徑，結果逐位不變。使用者也選擇 GUI 背景做 CPU 準備與 GPU 預編譯。當時另定 private replay 綁錄製裝置；該項設計已由[移除 private replay、改讀 debug capture](2026-11-18-remove-private-replay.md)取代。

在 `544af11bf` 的獨占驗收中，Intel Arc 跑 d=32 的 `simultaneous_drive` 24 點、7 workers，CPU 與 `auto` 在同次量測交錯跑三組 ABBA。整次 `Engine.evolve` 的 CPU／`auto` wall 中位比為 5.677 倍，IQR 5.527–5.751，高於 2 倍門檻，不含冷編譯。這是後於[延期的 14 組 GPU 比較](2026-11-17-dop853-speed-route-summary.md)的另一個工作負載。`auto` 將 24 個 `dop853` row 交給 GPU，24 個 `t4` 尾段留在 CPU。三組的完整 density 最大元素差都是 `9.04e-6`；這是 backend 差異，不是對獨立參考的誤差。後者的預算仍為 `2e-3`。

## 為何重試 GPU

FTF 的 sub-GHz 成形雙 tone 掃描要積分完整驅動。單 worker、直接呼叫工廠的 `simultaneous_drive` 盤點為 9.438 秒，獨立的 `dop853` rows 合計 9.394 秒；成形脈衝每 100 ns 約有 825–885 個 accepted steps。每次 DOP853 trial 算 12 次 RHS，含 d×d 複數矩陣乘。CPU 已重用工作空間，當時未分項量矩陣乘秒數。常數雙 tone 的對照走 `multitone_rwa`，沒有這個瓶頸。是否加入 GPU 依賴，用相同掃描、family 和 worker 數的熱跑配對判斷，冷編譯另量。八核機 GUI 原就用 7 workers，不能用上述單 worker 總秒數算 GUI 加速。

[先前不採 GPU](2026-10-16-ftf-simulation-speedup.md)比的是 host 反覆派發小矩陣運算。這次不用等待通用 benchmark，而是在目標掃描直接驗收。做法讓整段積分留在裝置內，每個 work-group 保存該段的積分狀態，組內平行算 RHS。排程按維度和模型收集已就緒、尚未完成的列。原型的長 dispatch 偶發失敗，無法指向某個逾時門檻，因此改用批次實測時間，把一次 dispatch 的目標設在約 0.1 秒，不要求使用者改 OS 逾時設定。

## 裝置選擇與數值邊界

OpenCL 可在兩個目標平台共用 kernel，Intel Arc 原型已算過所需的 FP64 相位；[pyopencl 2026.1.5](https://pypi.org/project/pyopencl/2026.1.5/) 有兩者的 wheel，但不帶 driver。CUDA／CuPy 的 CUDA 路徑與 ROCm 不支援目標 Intel Arc。[JAX](https://docs.jax.dev/en/latest/installation.html) 的 Intel 路徑當時仍是 Linux 實驗支援，SYCL／dpctl 能接 Intel 裝置，但未找到兩平台都符合 FP64 的驗證。Vulkan 不保證 FP64，也仍有 driver 的長工作限制。

使用者採用預設自動、也能明示 CPU 或 OpenCL 的具名參數，不用環境變數藏選擇。全自動不能鎖 CPU 作量測或逐位對照，只接受明示則不會自動選用 GPU。明示 `opencl` 就要求可用裝置。[JAX 的平台設定](https://docs.jax.dev/en/latest/config_options.html#jax-platforms)是類比：未指定可退 CPU，指定的平台若初始化失敗就報錯。GPU 沒有另成 family 或新增通用 registry，因為積分方法沒變，既有白名單與同 family 配對入口得保留；也不新增 `zcu_tools` 內部的依賴邊。當時 `auto` 到首個合格列才載入套件，試算固定案例和 CPU 比對，並按裝置、driver、kernel 版本在磁碟保存探測結果。找不到裝置會記下理由並回 CPU；某個維度編譯不過只讓那個維度走 CPU，執行中出錯則回報，不用 CPU 重算掩蓋。查現行參數、探測與失敗處理見 [Evolution GPU backend](../../lib/zcu_tools/simulate/evolution/README.md#gpu-backend)及 [ADR-0078〈執行裝置與取消〉](../adr/0078-evolution-module-boundary.md#執行裝置與取消)。

原型 d=32、5 µs 單樣本，全 FP32 對參考差 `1.688e-3`，接近 `2e-3`；全 FP64 花 13.10 秒。每步起點的 interaction-frame phasor 改用 FP64，步內其餘用 FP32，單樣本花 3.75 秒、差 `5.201e-5`，與全 FP64 同級；10 µs 也量到同級誤差。實際掃描曾因 FP32 的 trace 和 Hermiticity 過不了下一段檢查，改在交出前對稱化並歸一，不放寬檢查。

首版按結構認列，不從 knot 振幅猜 Gaussian 或加跨模組包絡標籤。前者可能誤判，兩者都沒有比結構條件提供更好的誤差證據。Knot 數和時長影響步數及重啟積分次數。精度矩陣加入同結構的非 Gaussian 及 960 knots、1 µs 案例；此角落 GPU 對 CPU 多出的差為 `1.9e-7`，低於半個預算。兩個上限 960 knots 和 10 µs 同時使用未實測。CPU DP5(4) 省 RHS，但同容差誤差較大；當時沒有證據可代替 GPU 的收益，留給[另案的短列 CPU 與同裝置 GPU 配對校準](2026-11-18-short-dop853-dp54.md)。

## 當時未採並行 CPU 和 GPU

用同批量測估得 CPU 約 8.2 row/s、GPU 約 52 row/s。若把相同類型的 24 列拆開，假設兩邊同時算完，GPU 工作可由約 0.46 秒降到 0.40 秒。約 13% 是估出的上限，不是實測；拆開可能縮小批次，也須估兩邊工作量。使用者另問 GPU 忙時能否讓 CPU 做其他獨立演化，與拆同種列不同。當時先做完就緒 GPU 批次，再把續段交 CPU。同條 timeline 的下一段要等前段 density，其他已就緒工作的 CPU／GPU 重疊未實作。一次 24 點掃描的 GPU 批次期間曾有 3,233 worker-ms CPU 閒置；重疊排程待用混合負載量測，確認有多少 CPU 工作能同時開始。

## 當時的 replay 與暖機決定

GPU 與 CPU 不逐位相同；版本檢查若不看裝置，純 CPU 機器可能把 GPU 錄製默默算成不同的結果。使用者當時選擇 CPU 錄製鎖 CPU，GPU 錄製則匹配裝置、driver、OpenCL kernel 與 pyopencl，不符就報錯。若改用重算機預設，把 CPU 錄製搬到有 GPU 的機器可能被誤拒；只查套件版本既不能保證逐位重現，也辨認不了裝置或 driver 差異；錄製一律走 CPU 會失去加速且改變 acquire 路徑；搬到 CPU 改用容差則放棄逐位契約。就算 GPU 身分相同，冷編譯若算進成本、或改用不同 worker 數，仍可能改變選路。設計者未經覆核的代裁，以 acquire 內容、worker 數和裝置決定選路，估熱 build 成本，重用錄製時的 worker 數，不記逐列路由，也不重建 Engine 的暖機歷史。另存逐列裝置要為一次性冷編譯擴充介面與記錄。這些是已移除的 replay 限制。

GUI 暖機原代裁只做 GPU，理由誤讀了 2026-10-20 由 agent 寫入的 ADR-0069「GUI 不預編譯」，它並非使用者裁決。只做 GPU 預編譯會讓第一筆 acquire 仍付 CPU 準備的代價。使用者希望模擬執行速度一致，選擇 `warmup=True` 在背景依序做 23 項 CPU 準備和 GPU 預編譯，沒有另加 `"gpu"` 模式。Notebook 維持 `True`，直接叫 `ftf()` 預設 `False`。當時工廠不等準備，acquire 在 admission 之後、消耗 sequence 之前等待。現行責任見 [ADR-0097〈GUI simulation workers〉](../adr/0097-simulation-environment.md#gui-simulation-workers)和 [FTF startup preparation](../../lib/zcu_tools/simulators/ftf/environment/README.md#startup-preparation)。

## 留下的問題

- 當時尚未在 Windows 或其他 OpenCL driver 上跑過，Linux Intel Arc 的量測不能代替平台驗收。當時混合精度已試換 DP5(4)，但未取得公平配對；後續見[短列的同裝置比較](2026-11-18-short-dop853-dp54.md)。
- Intel Arc、d=24、7 workers，冷快取非獨占、每組一筆。第一筆 acquire 不預編譯為 22.3 秒；工廠返回即取數為 76.9 秒，內有 74.5 秒在等；等 ready 再取數為 3.3 秒，那次背景準備共 104.7 秒，CPU 94.3 秒、GPU 10.4 秒。負載不同，只能說明等待位置與量級。熱啟動及是否只等本次用到的項目仍待量。
- d=32 獨立冷 build 只量 `pyopencl.Program.build`，不含偵測與自檢。前次 production 在空 simulator cache、停 driver cache 時為 0.258 秒；重跑保留 driver cache 為 0.284 秒，未證實命中；停用為 0.360 秒。全冷研究原型約 2.3 秒，程式不同於 production，不能當成同組對照。
- `multitone_gate` GPU 建表原型的相位 quarter defect，FP32 和混合精度各為 `1.06e-3`、`9.37e-5`，都高於相位驗證門檻 `1.9e-7`。不在 `dop853` 放行範圍。

調查以 `9171e9234` 為起點，整合為 `ddb9ba02c`。原始收據未入庫；獨占驗收以外，本文沒有記原型、盤點、冷 build 及暖機各自的量測 commit。
