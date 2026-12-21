**讀者：** framework-dev。核對有限段期望和的輸入、生成方式與比較值。

# 讀出鏈模型參考值

[`finite_sums.json`](finite_sums.json) 保存兩態、三態各一組未縮放與一組弱躍遷。弱躍遷是案例名稱：窗內速率與窗後翻轉率一同縮放，兩態乘 10⁻³，三態乘 10⁻⁴。三態有非零 f 熱布居，任兩個態之間的正、反熱躍遷率都非零。各案使用複數 IQ 中心和圓形 Gaussian 雜訊，直接計算期望值，不抽樣。

每組的 `sums` 為 `(3, 49)`：三個依序量測的點，等待時間依序為 0、0.7、9.0 µs。每列沿用 [`readout_chain_round_sums` 的 49 維欄位順序](../../../lib/zcu_tools/analysis/readout_chain/stats.py)。計算包括每輪首點重設及點間布居傳遞。[模型測試](../test_readout_chain_model.py)從 JSON 重建輸入，以相對容差 10⁻¹⁰、絕對容差 0 比對全部 49 維。

## 生成方式

下列腳本讀「讀出鏈後續」研究的原型，第一個參數是原型根目錄，第二個是輸出 JSON。`27/fs/finite49.py` 算有限段期望和，並經 `21/fit_free.py` 載入會加入 bundle 匯入路徑的 `21/new_start.py`。Bundle 的 `19/colab-bundle/stage1/model49.py` 用完整 Van Loan 矩陣指數算窗內動差。測試不載入這些未入庫的原型。

```python fragment
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm


def main(map_scratch, output):
    sys.path.insert(0, str(map_scratch / "27/fs"))
    from finite49 import finite_sums
    from model49 import _operators
    from scene import Readout

    configurations = (
        ("two_mixing", [0.72, 0.28], [0.012], 1.0, 97, 3, 0.37),
        ("two_weak", [0.85, 0.15], [0.002], 1e-3, 8000, 5, 0.11),
        ("three_mixing", [0.68, 0.24, 0.08], [0.008, 0.003, 0.005], 1.0, 75, 4, 0.25),
        ("three_weak", [0.52, 0.18, 0.30], [0.006, 0.004, 0.003], 1e-4, 8000, 2, 0.08),
    )
    results = {}
    for label, p, conductance, scale, length, rounds, noise in configurations:
        p = np.asarray(p)
        n = len(p)
        centers = np.array([0.31 + 0.24j, 1.17 - 0.63j, 0.79 + 0.91j])[:n]
        generator = scale * np.array([[0.0, 0.16, 0.01], [0.08, 0.0, 0.09],
                                      [0.03, 0.17, 0.0]])[:n, :n]
        np.fill_diagonal(generator, -generator.sum(axis=1))
        flip = scale * np.array([[0.0, 0.07, 0.02], [0.06, 0.0, 0.10],
                                 [0.01, 0.05, 0.0]])[:n, :n]
        np.fill_diagonal(flip, 1 - flip.sum(axis=1))
        wait_generator = np.zeros((n, n))
        left, right = np.triu_indices(n, 1)
        wait_generator[left, right] = conductance / p[left]
        wait_generator[right, left] = conductance / p[right]
        np.fill_diagonal(wait_generator, -wait_generator.sum(axis=1))
        transitions = np.stack([expm(wait_generator * t) for t in (0.0, 0.7, 9.0)])
        scene = SimpleNamespace(kind="t1", initial=None, blocks_per_segment=length, rounds=rounds)
        prepared = SimpleNamespace(drives=transitions, initial=p, scene=scene)
        operators, _ = _operators(Readout(centers, generator, flip, noise), False)
        results[label] = {
            "centers": np.column_stack((centers.real, centers.imag)).tolist(),
            "generator": generator.tolist(),
            "flip": flip.tolist(),
            "noise_power": noise,
            "between_pairs": transitions.tolist(),
            "initial": p.tolist(),
            "length": length,
            "rounds": rounds,
            "sums": finite_sums(prepared, operators).tolist(),
        }
    with output.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(results, separators=(",", ":"), indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
```
