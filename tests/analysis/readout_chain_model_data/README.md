# 讀出鏈模型參考值

**讀者：** framework-dev。核對有限段期望和的參考資料來源。

`finite_sums.json` 保存四組案例的輸入與原型輸出。每個案例有三個依序量測的點，首點的等待時間為零。兩態、三態各有正常與弱躍遷兩組；弱躍遷將窗內速率和窗後翻轉率都縮小：兩態乘以 10⁻³，三態乘以 10⁻⁴。三態有非零 f 熱布居及雙向熱激發。中心為複數，含圓形 Gaussian 雜訊。每列按量測統計的 49 維順序保存，含每輪第一點重設和點間布居傳遞。

下列是產生參考值時所用的完整腳本與參數。原型來源是「讀出鏈後續」研究中的 `27/fs/finite49.py` 和 `19/colab-bundle/stage1/model49.py`，其中窗內動差以完整的 Van Loan 矩陣指數計算。第一個腳本參數是該研究原型的 scratch 根目錄，第二個是輸出 JSON。這段只記錄生成過程；執行測試只需版本庫內的 JSON，不執行原型。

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
