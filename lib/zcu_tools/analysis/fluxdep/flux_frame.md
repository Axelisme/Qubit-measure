**讀者：** framework-dev、lab-author。從已對齊的譜推導 predictor 座標並規劃 component period。

# 跨譜座標

單張譜的點如何換算 flux，見[逐譜校準](README.md#per-spectrum-calibration)。

## 推導 predictor flux frame

[`derive_flux_frame`](flux_frame.py) 按傳入順序處理已對齊譜，並推導整批共同的 signed periods 與 predictor offset。呼叫端依全部譜的 flux jump 標記分段，再用各張已對齊譜的 half、period、儀器、原生單位與 acquisition snapshot 建立 `FrameScan`。函式不讀 fit 或檔案。

```python
from zcu_tools.analysis.fluxdep.flux_frame import FrameScan, derive_flux_frame

derived = derive_flux_frame([
    FrameScan("A", "coil", "mA", 1.0, 10.0, {"local": {"value": 0.2, "unit": "V"}}, 0),
    FrameScan("B", "local", "V", 0.1, 1.0, {"coil": {"value": 0.0, "unit": "mA"}}, 0),
])
assert derived.relative_direction("coil", "local") == -1
```

同段的兩張譜約束出 0.4 Φ₀、coil −10 mA/Φ₀ 及 local +1 V/Φ₀。即使單台方向不唯一，一對儀器在所有自洽解裡相對方向相同，仍可定出該對的相對方向。結果的 warnings 區分缺快照、方向不確定與無自洽解。最後一張參與方程的譜決定 offset，約化到 0–0.5 Φ₀。方程容差、約化時何時翻號，以及整份快照缺失和個別值缺失如何分別處理，見 [`derive_flux_frame` 的 docstring](flux_frame.py)。

## 規劃 component period

[`plan_period_writeback`](flux_frame.py) 把結果換算到 component 已有的方向，回傳需要更新的 period 及警告，不碰 I/O。方向裁定與例外見 [ADR-0082〈量測 writeback 與獨立分析匯出〉](../../../../docs/adr/0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)；參照順序、無效輸入和回傳單位見 docstring。
