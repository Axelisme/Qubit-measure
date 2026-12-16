**讀者：** framework-dev、agent。由 SQUID transmon 參數查躍遷頻率，或從量測頻率反推磁通偏移。

# SQUID transmon 預測

用 [`TransmonParams.build_predictor()`](predict.py) 或 `TransmonPredictor((EJmax, EC, d))` 建立數值模型。`EJmax`、`EC` 用 GHz，`d` 是 `[0, 1]` 的 junction asymmetry。`None` 表示未知，`missing()` 列出缺項；建立模型需要完整、有效的輸入。儀器座標先經 [`analysis.flux`](../../analysis/flux.py) 換成以 Φ₀ 計的 reduced flux，predictor 不讀寫元件或檔案。單位見 [ADR-0071〈共用單位契約〉](../../../../docs/adr/0071-coherence-units.md#共用單位契約)，分工見 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)。

## 能譜與查詢

模型以 `scqubits.TunableTransmon` 在 `ng=0`、電荷態 `n=-30…30` 對角化 `H=4EC n²−EJ(φ) cos(phase)`，不用大 EJ 近似。`EJ(φ)=EJmax * sqrt(cos²(πφ) + d² sin²(πφ))`。因此 `d=0` 在半通量點給出自由轉子 `4EC n²`，含 ±n 簡併；`d=1` 的能譜不隨磁通變化。

[`predict_freq` 與 `predict_frequencies_mhz`](predict.py) 回 MHz，接受 `0 <= from <= to <= 20` 的整數躍遷，不提供矩陣元。批次回 `(fluxs, frequencies)`，列依躍遷順序，欄保留輸入磁通順序、重複值與未折疊的座標。無效輸入拋 `PredictorInputError`；非有限能譜與求解失敗直接傳回，不換求解器。

## Calibration

Transmon 與 fluxonium 共用 [`Predictor.calculate_offset_correction`](../predictor.py) 的結果契約。傳入已含目前 offset 的 reduced flux、量到的 MHz 與 `from < to` 的躍遷；docstring 列如何用最小修正更新 offset、不可達時的 `clamped` 結果，以及掃描格點和頻率容差。常數能譜的修正為零。[`calibrate_spectrum`](../_calibration.py) 用精確能譜細化內部極值、相切根與一般根，修正量細化容差為 `1e-13` Φ₀。窄於分支發現格距的結構可能需要更高解析度。
