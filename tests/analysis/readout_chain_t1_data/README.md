# 兩態 T1 擬合的參考資料

**讀者：** framework-dev。核對擬合、區間與誤差棒的參考值來源。

`exact.json` 保存三組兩態模型的有限段期望和。每組有 13 個等待點、每點每輪 800 個區塊，共 10 輪。熱 e 布居為 0.28。三組的弛豫率分別為 0.06、9.8、0.001 µs⁻¹。IQ 中心、讀中速率、讀後翻轉機率與雜訊功率三組相同。

`reference.json` 保存 ordinary 場景的 T1 與 p_e 雙側端點。端點用讀出鏈後續研究的 `26/proto/profiles.py` 求解，期望和則用該研究後來加入的有限段模型。區間約束在真值的長程共變異數下白化，因為這組資料沒有抽樣雜訊，兩步擬合的最適參數都是真值。參考求解的 IQ 箱界以 ±6 取代，四個端點都不碰箱界。第二個腳本另固定各個光滑目標值，用 SciPy 最小平方求其它參數，再對 ΔJ=0.999 和 1.001 取根。測試由這兩個根驗證準則差，不需要取得擬合器內部的參數向量。

Plot 參考值用研究原型的單窗動差組熱起點讀對，並用中心差分把 49 維共變異數傳到固定 IQ 軸上的相關。三個採樣位置是首點、中點、末點。參考資料不含抽樣種子，所有輸入都是精確期望和。

以下是生成時的腳本。第一個參數都是該研究的原型根目錄，後續參數是讀寫 JSON 的路徑。腳本只記錄生成過程，測試只讀本目錄的資料，不載入研究原型。

## 生成精確期望和

```python fragment
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(sys.argv[1]) / "27/fs"))
from finite49 import finite_sums
from model49 import _operators
from scene import Readout

centers = np.array([0.31 + 0.24j, 1.17 - 0.63j])
generator = np.array([[-0.16, 0.16], [0.08, -0.08]])
flip = np.array([[0.93, 0.07], [0.06, 0.94]])
noise = 0.37
cases = {}
for name, excited, rate, step, length, rounds in [
    ("ordinary", 0.28, 0.06, 5.0, 800, 10),
    ("fast", 0.28, 9.8, 0.03, 800, 10),
    ("long", 0.28, 0.001, 3.0, 800, 10),
]:
    p = np.array([1 - excited, excited])
    q = rate * (np.tile(p, (2, 1)) - np.eye(2))
    waits = step * np.arange(13)
    scene = SimpleNamespace(kind="t1", initial=None, blocks_per_segment=length, rounds=rounds)
    prepared = SimpleNamespace(drives=expm(waits[:, None, None] * q), initial=p, scene=scene)
    operators, _ = _operators(Readout(centers, generator, flip, noise), False)
    cases[name] = dict(
        waits=waits.tolist(), blocks=length*rounds, pairs=(length-1)*rounds,
        sums=finite_sums(prepared, operators).tolist(),
    )
chunks = []
for name, case in cases.items():
    rows = ",\n".join(f"      {json.dumps(row)}" for row in case.pop("sums"))
    metadata = ",\n".join(f"    {json.dumps(key)}: {json.dumps(val)}" for key, val in case.items())
    chunks.append(f'  "{name}": {{\n{metadata},\n    "sums": [\n{rows}\n    ]\n  }}')
Path(sys.argv[2]).write_text("{\n" + ",\n".join(chunks) + "\n}\n")
```

## 生成端點和圖的參考值

```python fragment
"""Evaluate the map's SQCQP endpoints and independently bracket Delta J = 1."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit, logit

root, data_path, output = map(Path, sys.argv[1:])
sys.path[:0] = [str(root / x) for x in ("26/proto", "27/fs")]
from profiles import End, endpoint
from finite49 import finite_sums
from fit49 import MOMENTS, _whiten
from model49 import Model49, _operators, window_moments
from scene import Readout, Scene
from stats49 import PAIR_MASK

data = json.loads(data_path.read_text())["ordinary"]
waits = np.asarray(data["waits"])
blocks = np.full(len(waits), data["blocks"])
pairs = np.full(len(waits), data["pairs"])
counts = np.where(PAIR_MASK, pairs[:, None], blocks[:, None])
observed = np.asarray(data["sums"])
scene_spec = SimpleNamespace(kind="t1", initial=None, blocks_per_segment=800, rounds=10)
physical = Scene("t1", 2, waits, 800, 10, 0.37)
x0 = np.array([.31, .24, 1.17, -.63, .16, .08, .07, .06, logit(.28), .006])
theta = np.r_[x0[:9], np.log(0.06 * .72 * .28)]
weights, _ = _whiten(theta, physical, counts, blocks)

class Reference:
    n, common = 2, 8
    x = x0
    lo = np.r_[np.full(4, -6.), 0., 0., 1e-12, 1e-12, np.log(1e-12), 1e-12]
    hi = np.r_[np.full(4, 6.), 5., 5., .45, .45, -np.log(1e-12), 1.]
    fit = SimpleNamespace(j=0.)

    def residual(self, x):
        p = expit([-x[8], x[8]])
        q = 10 * x[9] * (p - np.eye(2))
        read = Readout(
            x[:4:2] + 1j*x[1:4:2],
            np.array([[-x[4], x[4]], [x[5], -x[5]]]),
            np.array([[1-x[6], x[6]], [x[7], 1-x[7]]]),
            0.37,
        )
        prepared = SimpleNamespace(drives=expm(waits[:, None, None]*q), initial=p, scene=scene_spec)
        sums = finite_sums(prepared, _operators(read, False)[0])
        means = ((sums-observed)/counts)[:, MOMENTS]
        return (weights @ means[..., None]).ravel()

    def jac(self, x, r):
        return approx_derivative(self.residual, x, f0=r, method="3-point")

    def joint(self, x):
        r = self.residual(x)
        return r, self.jac(x, r)

    def values(self, x):
        return dict(t1_us=1/(10*x[9]), p_e=expit(x[8]))

    def jet(self, x, key, *, second):
        value = self.values(x)[key]
        gradient = np.zeros_like(x)
        gradient[9 if key == "t1_us" else 8] = -10*value**2 if key == "t1_us" else value*(1-value)
        return value, gradient, None

    def domain(self, key, _):
        return (0., 10*waits.max()) if key == "t1_us" else (0., 1.)

    def swapped(self, x, key):
        return False

ref = Reference()
r, j = ref.joint(x0)
ref.fit.j = float(r @ r)
out = {}
for key, index in (("t1_us", 9), ("p_e", 8)):
    data = []
    for side in (-1, 1):
        work = {}
        end = endpoint(ref, key, side, 1., End(x=x0, r=r, a=j), work)
        free = np.arange(len(x0)) != index

        def criterion(value):
            x = end.x.copy()
            x[index] = 1/(10*value) if key == "t1_us" else logit(value)

            def residual(z):
                x[free] = z
                return ref.residual(x)

            ans = least_squares(residual, end.x[free], bounds=(ref.lo[free], ref.hi[free]),
                                gtol=1e-10, ftol=1e-11, xtol=1e-11)
            if not ans.success:
                raise RuntimeError(ans.message)
            return 2*ans.cost - ref.fit.j

        estimate = ref.values(x0)[key]
        extent = end.c - estimate
        bracket = sorted([estimate + .95*extent, estimate + 1.05*extent])
        band = sorted(brentq(lambda v: criterion(v)-delta, *bracket, xtol=1e-12) for delta in (.999, 1.001))
        print(key, side, end.c, work["delta_j"], band)
        data.append(dict(reference=float(end.c), delta_j=work["delta_j"], band=band))
    out[key] = data
# Independently evaluate the plotted amplitude and its sampling errors.
means = observed / counts
a, b = means[:,36] + 1j*means[:,37], means[:,40] + 1j*means[:,41]
within = means[:,22] + 1j*means[:,23]
angle = np.angle(blocks @ (within-a*b))/2
rotation = np.exp(-1j*angle)
read = Readout(np.array([.31+.24j, 1.17-.63j]), np.array([[-.16,.16],[.08,-.08]]),
               np.array([[.93,.07],[.06,.94]]), .37)
mom = window_moments(read, 2)
transition = mom[0,0].real
projected = (rotation*mom[1,0]).real
square = ((rotation**2*mom[2,0]).real + mom[1,1].real)/2
pair = (transition @ projected + projected @ transition)/2
pair_square = (transition @ square + 2*projected @ projected + square @ transition)/4
p = np.array([.72,.28])
first = p @ pair
m = first.sum()
amplitude = ((first - m*(p @ transition @ transition)) @ pair).sum() / ((p @ pair_square).sum()-m*m)

def correlation(row):
    z = lambda k: row[k] + 1j*row[k+1]
    m = ((z(36)+z(40))*rotation/2).real
    cross = (row[4] + (z(6)*rotation**2).real)/2
    second = ((row[44]+4*row[20])/4 + ((z(38)+z(42)+2*z(22))*rotation**2/4).real)/2
    return (cross-m*m)/(second-m*m)

cov = Model49(theta, physical).long_run_covariances()
cov = cov*blocks[:,None,None]/(counts[:,:,None]*counts[:,None,:])
derivative = np.stack([approx_derivative(correlation, row, method="3-point").ravel() for row in means])
raw = np.array([correlation(row) for row in means])
relaxed = amplitude * np.exp(-.06*waits)
errors = np.sqrt(np.einsum("pi,pij,pj->p", derivative, cov, derivative))*np.abs(relaxed/raw)
out["plot"] = dict(amplitude=amplitude, samples=[0, 6, 12], errors=errors[[0,6,12]].tolist())
print(out["plot"])
output.write_text(json.dumps(out, indent=2)+"\n")
```
