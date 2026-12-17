**讀者：** framework-dev。重現兩段 T1 擬合的參考輸入、估計值與標準誤。

# 讀出鏈 T1 參考資料

[測試](../test_readout_chain_t1.py)以等待時間、49 維總和與兩種計數呼叫 [`fit_readout_chain_t1`](../../../lib/zcu_tools/analysis/readout_chain_t1.py)。檔案不包含單發 IQ。

## 精確期望和

[`exact.json`](exact.json) 每點 10 輪，每輪 800 個區塊，熱 e 布居 0.28，鬆弛率 0.06 µs⁻¹。讀出中心是 `0.31+0.24j`、`1.17-0.63j`，讀中 `ge`、`eg` 速率是 0.16、0.08，讀後翻轉機率是 0.07、0.06，IQ 雜訊功率 0.37。從具細緻平衡的矩陣 `Q = 0.06 * (thermal - I)` 取 `expm(wait * Q)`，按取數順序傳遞每輪的布居，不抽樣。

- `ordinary`：讀出鏈研究原型 `finite49.finite_sums` 加總，初始布居等於熱布居；等待為 0 到 60 µs，間隔 5 µs。
- `irregular`：使用 `a2412263c` 的 `finite_sums` 加總，初始布居為 `[0.43, 0.57]`；等待依序為 `[16, 72, 2, 16, 3.5, 40, 7]` µs。這讓測試涵蓋輪首布居與熱布居不同的情形。

[`exact_three.json`](exact_three.json) 用讀出鏈研究原型 `finite49.finite_sums` 加總三態的期望和。兩例皆為每點 10 輪，每輪 800 個區塊。來源態順序 f、g、e，熱布居 `[0.17, 0.57, 0.26]`。讀出輸入為：

```python fragment
centers = [-0.8 + 0.4j, 0.62 - 0.45j, 1.0 + 1.3j]
generator = [[-0.07, 0.03, 0.04], [0.04, -0.09, 0.05], [0.02, 0.06, -0.08]]
flip = [[0.97, 0.02, 0.01], [0.015, 0.955, 0.03], [0.025, 0.01, 0.965]]
noise_power = 0.08
```

每對態的速率和為 `k_ab`，設 `Q[a,b] = k_ab * p_b / (p_a + p_b)`，以各列和為零決定對角線。把每個 `expm(wait * Q)`、輪首布居和區塊數交給 `finite49.finite_sums`，按取數順序加總，不重排等待點。

- `ordinary`：取自 `a2412263c`。fg、fe、ge 的速率和依序為 0.031、0.046、0.022 µs⁻¹，等待為 0 到 60 µs，間隔 5 µs。輪首等於熱布居。
- `irregular`：fg、fe、ge 的速率和依序為 0.031、0.046、0.0688 µs⁻¹，等待依序為 `[15, 60, 2, 15, 7.25, 41, 8, 23, 37, 54]` µs。輪首布居為 `[0.25, 0.46, 0.29]`。T1b 的相關振幅較小但壽命較長。

## 抽樣與數值參考

場景用讀出鏈研究原型 `scenes.build`；以 `sampling.sample_chain(scene.readout, schedule, seed)` 生成 `sums`、`blocks`、`pairs`，連同場景等待 `waits` 存成 NPZ。原型在固定 `a2412263c` 的 checkout 以隔離的 `TWO_STAGE50V2` 環境執行。

| 檔案 | 場景、調整與 NumPy 種子 |
| --- | --- |
| [`sampled.npz`](sampled.npz) | `null:t1`；`[0x46494733, 0, 0]` |
| [`sampled_three.npz`](sampled_three.npz) | `f:t1:e_outer:0.85`；`[0x46494733, 1, 0]` |
| [`misfit.npz`](misfit.npz) | `wrong:t1_quasiparticle:0.5`，生存機率為 `exp(0.5*(exp(-wait/10)-1)-wait/T1)`；`[0x46494733, 2, 0]` |
| [`weak0.npz`](weak0.npz) | `null:t1`，將生存機率改為 `exp(-wait/1e7)`，保留原掃描與熱 e 布居；`[0x53504545, 17, 0]` |
| [`nonconverged.npz`](nonconverged.npz) | `null:t1`，取等待索引 `[0, 1, 4, 8, 12, 20, 30]`，每點 3 輪，每輪 16 區塊；`[0x4E434F4E, 44]` |

[`reference.json`](reference.json) 是 `sampled.npz` 的獨立參考。用原型 `flow.stage_one(sums, 2)` 取得自由轉移與加權導數，再把這些結果交給 `curve.second_stage(scene.model, schedule, x, jacobian)`。`flow.quantities` 提供回報量及其梯度 `g`；從第二段共變異數 `C` 取 `sqrt(gᵀ C g)`。對衰減率取倒數得到 T1，以 `T1²` 乘衰減率的標準誤。JSON 每列依序為估計值與一個標準誤，T1 以 µs、布居用比例。

[`reference_three.json`](reference_three.json) 使用同一流程，先跑 `flow.stage_one(sums, 2)` 比對檢測線，再以 `flow.stage_one(sums, 3)` 與三態的 `curve.second_stage` 求解。用 `fit39.run(("f:t1:e_outer:0.85", 0))` 的 `out` 取得兩個壽命與三個熱布居的估計及標準誤。
