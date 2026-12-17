**讀者：** framework-dev、agent。選擇兩態 T1、多能階衰減模、單向率或 Purcell 計算入口。

# Fluxonium coherence

## Pair 與 manifold

| 需要的量 | 入口 |
| --- | --- |
| 指定兩態回到平衡的 T1 | [`calculate_eff_t1_fast`／`calculate_eff_t1_vs_flux_fast`](coherence_fast.py)。以 `i, j` 選態；不含經其他能階的 cascade。T2 與逐點 Q 若要兩態的平衡率，也用這個入口。 |
| π pulse 後的多能階布居衰減 | [`calculate_manifold_t1_vs_flux_fast`](manifold.py)。用最低 `qub_dim` 態的所有雙向率；以 Gibbs 布居交換 0、1 為初態，觀察 `1-p0(t)`。 |
| 用既有 eigenpairs 或 spectrum data，或要指定方向 | [`calculate_eff_t1_with`／`calculate_eff_t1_vs_flux_with`](coherence.py) 包裝 scqubits；需單向率時使用 slow helper 的 `total=False`。 |
| 演化用的多能階方向率 | [`calculate_directional_loss_rates`](rates.py) 計算 constant Q 與 quasiparticle 損耗。 |
| 讀出腔造成的損耗 | [Purcell 入口](../README.md#coherence--t1-與-purcell)區分兩態 T1、單向 escape 與 dressed 多能階率。不自動加入 manifold 計算。 |

兩個 fast sweep 共用[五種 loss channels 與溫度契約](coherence_fast.py)：溫度用 K，scalar 支援零溫；逐點陣列須一維、與 flux 等長、全為正且有限。溫度無效時在 eigensolve 前拋 `ValueError`；不讀檔或內插溫度。Fast pair 固定 `total=True`，不支援的 channel／options 直接拒絕。

Manifold 由方向率 `R[target,source]` 建 `Q=R-diag(R.sum(axis=0))` 推進 column population，純退相干不進 Q。熱激發與 cascade 可使 manifold 比 0↔1 pair 衰減快；只保留兩態時，唯一衰減模的 T1 等於 pair。兩種 T1 的使用範圍見 [ADR-0071〈Pair lifetime 與 manifold model T1〉](../../../../../docs/adr/0071-coherence-units.md#pair-lifetime-與-manifold-model-t1)；[〈共用單位契約〉](../../../../../docs/adr/0071-coherence-units.md#共用單位契約)區分時間、頻率和方向率。

## 回傳的模

[`calculate_manifold_t1_vs_flux_fast`](manifold.py) 依輸入 flux 順序回 `list[list[Mode]]`。`Mode` 含正衰減時間 `t1_ns` 與扣除平衡值後的 signed real `amplitude`。每點的非平衡振幅歸一到總和 1，按 signed amplitude 降序，保留零振幅與負振幅，不合併近簡併模。單一模的振幅可大於 1。函式不選主模；需要 model T1 時見 [Notebook 選模與非單指數診斷](../../../notebook/analysis/t1_curve/README.md#manifold-forward-與非單指數診斷)。

本徵值相對 generator spectral scale 不超過 100 machine epsilon 時視為平衡模。零損耗回空清單；本徵值或振幅的虛部超過各自尺度的 `1e-10` 時拋 `ValueError`，容差內取實部。這些容差不驗證 oscillator cutoff 或 retained manifold 是否收斂。驗絕對單位時應比 SI LC energy lifetime 和 raw scqubits，不能只比 fast／slow；半通量點附近遇到因 parity 消失的矩陣元，應比接近零的率，不以巨大 T1 的相對差判斷。
