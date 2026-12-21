**讀者：** framework-dev、agent。核對 Evolution 精度、FTF 數值與取數接縫。

# 模擬精度與取數測試

先按[測試選集](README.md#執行測試套件)選 marker。跑精度矩陣或補參考解前，先確認[執行環境與授權](../tools/README.md#重計算執行器)。

## Evolution 精度矩陣

新增 family 或改 guard 時，加一個代表輸入；有數值 guard 時再加一個剛在邊界內的輸入。[模擬器維護流程](../lib/zcu_tools/simulate/maintenance.md)說明何時跑矩陣與其他量測。

在 worktree 執行，先把 `<log-dir>` 換成 task scratch 中已建立的輸出目錄：

```bash
uv run --directory "$PWD" --no-sync -- \
  python tools/run_heavy.py --log <log-dir>/accuracy.log 1800 -- \
  pytest --rootdir "$PWD" -c "$PWD/pyproject.toml" \
  tests/simulate/evolution/contract/test_accuracy_matrix.py \
  -n 4 --dist=worksteal -m 'sim and not requires_opencl' --durations=0 \
  > <log-dir>/accuracy-receipt.json
```

有 GPU 的 lane 改用 `-m requires_opencl`。矩陣用 telemetry 驗實際執行的 family、OpenCL row 及 tableau。`tight-budget` 用小於 `1e-3` 的 budget 驗 GPU 保留 DOP853。GPU 與 CPU 的最大 density 差須低於 `1e-3`。另驗 trace 誤差 ≤ `1e-8`、Hermiticity 誤差 ≤ `1e-10`，因為元素誤差合格不代表[交接 density 合法](../docs/discussions/2026-11-19-evolution-valid-density.md)。CPU DP5(4) 案例明定 `backend="cpu"`，用獨立 interaction-frame 解比完整 density；合成 960-knot 雙 tone 重建代表輸入的形狀，不需要原始 FTF 工作負載或共用快取，見 [DP5(4) 的驗證範圍](../docs/discussions/2026-11-18-short-dop853-dp54.md)。

[矩陣](simulate/evolution/contract/test_accuracy_matrix.py)以 `routing.evolve(..., families=(family,))` 固定候選，再查 `paths.segments_by_kernel` 確認真正走到。代表案例另用預設選路驗空／暖歷史。只量通過 guard 的路徑；精度拒收後能跑完的 fallback 不充作該 family 的觀察。多段案例每個參與 family 都記同一條 timeline 的最終誤差，不把它當局部段誤差。Dispatch 比價與共用建構看[共同選路](simulate/evolution/contract/test_shared_multitone_routing.py)，RWA 邊界看 [inventory guard](simulate/evolution/contract/test_routing_boundaries.py)與[分群拒收](simulate/evolution/contract/test_sampled_rwa_groups.py)，GPU fallback 和釋放看 [OpenCL 選路](simulate/evolution/contract/test_opencl_routing_boundaries.py)。

- **參考解收斂。** 用獨立的 full-Hamiltonian Lindblad 解，兩次 `rtol/atol` 為 `2e-10/2e-12` 與 `2e-12/2e-14`。兩解完整 density 最大絕對差不超過 `2e-6` 才可當參考。固定 DC 類案例也檢查兩種參考解在此限內一致。[`interaction_reference`](simulate/evolution/contract/interaction_reference.py)用靜態 H0 的精確旋轉座標，保留完整 drive 與 bath，不做 RWA；適合 lab-frame 成本太高的單一 schedule level 輸入。它拒絕 continuous flux waveform 或同 shot 多個 level，不 import production kernel、dispatch 或 Engine。
- **被測輸出。** [ADR-0096 的封套與取捨](../docs/adr/0096-simulation-validation.md#歷史控制與精度驗收)說明為何不以上一版輸出當真值，以及何時能改門檻。矩陣 summary 按 case/family 觀察記最大完整 density 誤差、最大參考收斂差與最差案例；不同 history 分別計次。`PASS` 表示誤差 ≤ `2e-3`，`FAIL` 保留超標值，`NOT EXERCISED` 用 `-` 而不是 `0`。OpenCL DOP853 另計實際走 GPU 的案例。已知超標用 strict xfail，summary 仍列 `FAIL`；未走到預期 family 或參考未收斂直接失敗。`single_tone_gate` 的 diagonal 邊界內案例及邊界外 fallback 另用 `1e-3` 的指定 budget 判定；summary 的通用門檻不取代該斷言。新超標回報使用者，不放寬門檻。

參考解先在每個 worker 的 session 內共用。仍太慢時用本機 hash cache，key 含完整物理輸入、兩級容差、參考程式碼及 runtime 版本，收斂後才寫；刪 `.pytest_cache` 會重算。首次重算仍無法接受，才請使用者核准入庫並用 hash 驗輸入與版本。`single_tone_sideband` 是唯一具名的 30 s 例外：雙容差 lab-frame 解需涵蓋 18 態 joint dressed 模型的驅動與 ringdown，縮短會改變驗收軸。Worksteal 分到不同 workers 時各算一次。以後的長案例依上述共用、快取、核准的順序處理，不新增具名例外。

共用場景用[凍結 index 與參考交接](../tools/data/family_pareto/README.md#owner-與用途)。測試在 `tmp_path` 由公開 `write_frozen_index`、`write_scene_record` 建最小資料，不填共用快取。[Reference producer](simulate/evolution/contract/family_pareto_reference_producer.py)可從指定 index 重建或補 miss。求解前先取得成本授權，依當次 heavy runner 與鎖規則；換成獲准的 cache 路徑再執行：

```bash
uv run --directory "$PWD" --no-sync -- python -m tests.simulate.evolution.contract.family_pareto_reference_producer \
  --converged tools/data/family_pareto/frozen-synthetic.index.json \
  --interaction tools/data/family_pareto/frozen-real.index.json \
  --scene-cache /absolute/scene-cache --cache /path/to/approved/reference-cache
```

`--converged` 與 `--interaction` 明示各 index 使用的 solver，可重複指定。只做一列用 `--scenario NAME`，仍須授權。選列須唯一，缺 payload 不補建；遇不支援的模型也不換 solver。參考容器與交接責任見 [ADR-0096〈凍結數值輸入與參考解交接〉](../docs/adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。

## FTF numeric and acquisition tests

依 [ADR-0096 的分層](../docs/adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)選接縫。配置與固定座標模型歸 [FTF config](simulators/ftf/config/) 與 [FTF physics](simulators/ftf/physics/)；共用 bath、source、evolution 與 ADC 數值歸 [`tests/simulate/`](simulate/)。[FTF environment](simulators/ftf/environment/) 從公開 acquire 驗 timeline、讀出與 ADC 交接，注入不演化的 Engine 回答。查[維度與 basis 交接](simulators/ftf/environment/test_dynamic_dimension.py)或[投影讀出到 ADC](simulators/ftf/environment/test_projective_readout.py)的接縫時，從各自的 owner 開始。重複讀出用固定 `builder.repeat(...)`，經編譯得到每 shot 次數，再驗實際 trigger count。

跨 FTF、single、six 的 [capture lifecycle](simulators/test_capture.py)也用不演化的 Engine；出版與 codec 歸 [capture writer](simulate/evolution/test_capture_writer.py)。資料交接或固定 IQ parity 不代替完整 density 驗收。
