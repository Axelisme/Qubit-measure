# 演化場景庫同版基線

**讀者：** framework-dev、agent。查閱後續各批量測所用的演化基線。

Colab 量測使用乾淨 commit `9265320aa0c5d5f3abd903366216bbd97bb2bc65`，tree `f096b862e8d2aff05ec6b1d32a5037e905a3be28`。
兩台 Colab CPU High-RAM VM 按列分片。每台 VM 串行量測各列的 17 個 family，使用單 native thread 和 `OPENBLAS_CORETYPE=Haswell`。
分片耗時 A：1330.1 s、B：3387.2 s，含 smoke 和參考解檢查。兩台 VM 均已確認刪除。
兩台冷 checkout 未指定場景時均找到 11 筆參考解，分別耗時 4.3 s、6.6 s。參考解最大粗細末態密度差 5.41e-10，上限 `2e-6`。

11 列皆完成，共 187 格。19 格合格，4 格誤差超限，1 格超時，163 格拒絕。

每格只允許一個 family。完整序列的最大末態密度誤差上限為 `2e-3`。跑完但超限的格子記 `over_limit`，保留誤差與耗時。單次 evolve 超過 300 s 記 `timeout`。拒絕與超時的格子沒有正式計時樣本。
`guard_or_precondition` 指檢查拒絕，`not_candidate` 指該 family 不適用。列狀態標出超時與精度失敗。這次沒有未跑的列。

| 演化場景與摘要 | 列狀態 | `qualified` | `over_limit` | `timeout` | `guard_or_precondition` | `not_candidate` | 分片 | 牆鐘 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| [idle_coherence](idle_coherence.md) · [JSON](idle_coherence.json) | 通過 | 1 | 0 | 0 | 0 | 16 | B | 57.7 |
| [feature_single_shaped_long](feature_single_shaped_long.md) · [JSON](feature_single_shaped_long.json) | 通過 | 2 | 0 | 0 | 3 | 12 | B | 475.6 |
| [feature_single_plateau_long](feature_single_plateau_long.md) · [JSON](feature_single_plateau_long.json) | 通過 | 3 | 0 | 0 | 1 | 13 | B | 248.0 |
| [feature_single_plateau_biased](feature_single_plateau_biased.md) · [JSON](feature_single_plateau_biased.json) | 通過 | 3 | 0 | 0 | 1 | 13 | A | 242.1 |
| [feature_single_shaped_phase_order](feature_single_shaped_phase_order.md) · [JSON](feature_single_shaped_phase_order.json) | 通過 | 3 | 0 | 0 | 2 | 12 | B | 992.8 |
| [feature_single_slow_constant](feature_single_slow_constant.md) · [JSON](feature_single_slow_constant.json) | 精度失敗 | 1 | 1 | 0 | 0 | 15 | A | 255.0 |
| [feature_integer_constant_pair](feature_integer_constant_pair.md) · [JSON](feature_integer_constant_pair.json) | 超時 | 1 | 0 | 1 | 2 | 13 | B | 545.1 |
| [feature_integer_shaped_overlap](feature_integer_shaped_overlap.md) · [JSON](feature_integer_shaped_overlap.json) | 精度失敗 | 1 | 1 | 0 | 2 | 13 | A | 328.7 |
| [feature_ftf_mixed_shaped](feature_ftf_mixed_shaped.md) · [JSON](feature_ftf_mixed_shaped.json) | 通過 | 2 | 0 | 0 | 2 | 13 | B | 1054.0 |
| [b2-ftf-q2-constant](b2-ftf-q2-constant.md) · [JSON](b2-ftf-q2-constant.json) | 精度失敗 | 1 | 1 | 0 | 2 | 13 | A | 116.3 |
| [b2-ftf-overlap-sampled](b2-ftf-overlap-sampled.md) · [JSON](b2-ftf-overlap-sampled.json) | 精度失敗 | 1 | 1 | 0 | 2 | 13 | A | 366.6 |

本庫沒有合格格子的 family：`adiabatic_map`、`flux_dop853`、`slow_envelope`、`dyson`、`single_tone_gate`、`gate_cache`、`common_frame`、`multitone_rwa`、`floquet`。
缺少合格格子不代表 family 在其他場景不適用。

| 其他層 | 狀態 |
| --- | --- |
| 讀出轉移 | 未建，屬 map 票 09 |
| ADC 取樣 | 未建，屬 map 票 09 |
