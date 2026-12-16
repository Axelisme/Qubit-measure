# 模擬器背景編譯驗收紀錄

**讀者：** framework-dev、agent。查閱 Colab 首次 Run 的輸入與逐列結果，辨認哪些簽名只做過直接編譯。

## Colab 的暖機與首次 Run

2026-12-15 在同一台 Colab CPU High-RAM 主機量測 `3dfdfff2fa373195125e6c958c3eeefd5e064a6e`。主機是 AMD EPYC 7B12，8 vCPU、約 51 GiB RAM。軟體為 Linux x86-64、Python 3.13.11、Numba 0.65.1、llvmlite 0.47.0、NumPy 2.4.6、SciPy 1.17.1、QICK 0.2.436 與 PyQt6 6.11.0。這是 CPU 歷史樣本，未測 OpenCL 或實體儀器，不代表後續版本。

從 `env.start_warmup()` 到 `env.wait_warmup()` 返回 `ready`，空快取用 317.72 s。另一個新進程使用冷暖機產物的複本，用 8.66 s 返回 `ready`，399 個快取檔案的雜湊與修改時間都不變。計時不含環境組裝或第一次 Run。這兩筆測量各涵蓋一次四個環境共用的 CPU 編譯工作，不是四個環境各自的啟動時間。

每列用新 Python 進程，獨立複製同一份只由冷暖機寫出的 Numba 與模擬器快取。Headless Controller 每列派送一次 Run，等到完成事件才計入。FTF 用 `ftf-demo:initial`、[curated 場景清單](../../tools/data/experiment_wall_time/case-inputs.json)與 1 個 worker。其餘環境用 7 個 worker、合成工作點與 scalar Form。這三個環境的掃描用 8 reps、1 round 和 5 點，six 的 `onetone/range_find` 用 15 點。其 `singleshot/ge` 每個 cloud 取 16 shots。四個環境都設 `time_scale=0`。

從 Run 進程首次匯入 repo 模組前開始，數該進程的全部 `numba:compile` 開始事件，包含原生 `@njit`，不只數 WARNING。背景編譯子進程的事件不計入。23 列都完成，共 27 次 acquire。

| 環境 | Run adapter | 成功 acquire | Numba 編譯事件 |
| --- | --- | ---: | ---: |
| FTF | `onetone/freq` | 1 | 0 |
| FTF | `twotone/freq` | 1 | 0 |
| FTF | `twotone/rabi/amp_rabi` | 1 | 0 |
| FTF | `twotone/time_domain/t1` | 1 | 0 |
| FTF | `twotone/time_domain/t2echo` | 1 | 0 |
| FTF | `singleshot/ge` | 2 | 0 |
| FTF | `readout_chain_t1` | 1 | 0 |
| FTF | `two_qubit/chevron` | 1 | 0 |
| single | `onetone/freq` | 1 | 0 |
| single | `twotone/freq` | 1 | 0 |
| single | `twotone/rabi/amp_rabi` | 1 | 0 |
| single | `twotone/time_domain/t1` | 1 | 0 |
| single | `singleshot/ge` | 2 | 0 |
| integer | `onetone/freq` | 1 | 0 |
| integer | `twotone/freq` | 1 | 0 |
| integer | `twotone/rabi/amp_rabi` | 1 | 0 |
| integer | `twotone/time_domain/t1` | 1 | 0 |
| integer | `singleshot/ge` | 2 | 0 |
| six | `onetone/range_find` | 1 | 0 |
| six | `twotone/freq` | 1 | 0 |
| six | `twotone/rabi/amp_rabi` | 1 | 0 |
| six | `twotone/time_domain/t1` | 1 | 0 |
| six | `singleshot/ge` | 2 | 0 |

先前的 `ced5e116c4c5d7de01b206a6f7c0ed3c5f9184d6` 在同一組 FTF Rabi、T1、T2 echo 和 chevron 的首次 Run 各有 3 個事件。補上 `sample_values` 的可寫、連續一維時間向量簽名後，這四列不再編譯插值函式與它的兩個陣列配置函式。

## 直接編譯與 Run 的簽名覆蓋

本機編譯探針以各組宣告的參數型別直接編譯，不執行數值函式。右欄來自上一節 Colab 版本的 acquire telemetry。它記錄選到的演化 family，沒有記錄每次呼叫的簽名。原始工作日誌未入庫。

| 預編譯目標 | 本機直接編譯 | Colab Run 觀察 |
| --- | --- | --- |
| ADC／FTF 腔場 | `36a4ed8d8`，23 組成功，含 `_draw_flat_integrals` 的 2-grid 簽名。 | `readout_chain_t1` 完成 31 點、10 rounds，未分辨是否走到 2-grid 簽名。 |
| DOP853／共用 | `d7fb0a49f` 的整合紀錄，60 組成功，含 5 組 lab tail、內聯 `_add_interaction_transfer` 和未找到產品呼叫端的 `hamiltonian`。 | Chevron 選用 CPU `dop853`，未分辨是否走到 lab tail 或該內聯 helper。 |
| RWA／gate | `393da4bdeeef6c5a5ce113495afb93e9330e1768`，60 組成功，含 `_single_unitaries` 四段的兩種 edge layout，以及 C-order 空 edge 的 3 組。 | 選用 `single_tone_rwa` 與 `single_tone_gate`，未分辨四段或空 edge 簽名。 |
| Floquet 週期 | `74225ed37`，54 組成功。`_advance_power` 的 `literal(1)` 只是編譯特化，不能走到長週期 power 分支。 | FTF twotone 選用 `floquet_period`，未分辨長週期 power 分支。 |
| Dyson／Floquet K0 | `ced5e116c4c5d7de01b206a6f7c0ed3c5f9184d6`，33 組成功。當時的空快取 CPU 測試也觀察到全部 33 組編譯事件。 | `dyson` 只有拒絕紀錄，兩音 `floquet` 未成為選用 family。未分辨個別 helper 是否執行。 |
