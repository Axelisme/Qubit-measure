**讀者：** lab-author、framework-dev。選用 Qiskit Metal 的幾何元件，建構並匯出平面電路。

# 電路設計

- [`fillet_q.py`](fillet_q.py) 提供帶圓角焊盤的 qubit。
- [`round_tee.py`](round_tee.py) 提供 T 形耦合元件。
- [`self_define.py`](self_define.py) 提供 Cross 等幾何元件。

[平面電路 Notebook](../../../../notebook_md/circuit_design/R59_C1,1_3Q.md) 示範建構電路、匯出 GDS 與設定 HFSS／Q3D；[耦合長度 Notebook](../../../../notebook_md/circuit_design/utils.md) 從目標頻率與線寬估算長度。執行範例請在 [Python 3.12 的設計環境](../../../../README.md#執行環境)安裝 [`design` extra](../../../../pyproject.toml)。GDS、模擬專案和結果是呼叫端的輸出，不放在模組目錄，也不隨模組搬移。

此流程與[模型候選評估](../analysis/design/README.md)各自獨立。Notebook 與框架計算的定位見 [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位)。
