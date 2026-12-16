**讀者：** framework-dev。核對 T1 擬合、區間及誤差棒的參考資料來源。

# 讀出鏈 T1 擬合的參考資料

[擬合測試](../test_readout_chain_t1.py)只讀本目錄的 JSON 與 NPZ，不載入研究原型，也不重跑抽樣模擬。[分析庫的讀出鏈說明](../../../lib/zcu_tools/analysis/README.md#49-維讀出鏈統計)定義兩態 J 的檢測線、重試起點、時間常數排序及區間的準則差。

## 兩態的精確期望和與端點

[`exact.json`](exact.json) 保存 `ordinary`、`fast`、`long` 的有限段期望和。三組皆為 `(13, 49)`，每點 10 輪、每輪 800 個區塊。熱 e 布居為 0.28，弛豫率依序為 0.06、9.8、0.001 µs⁻¹，IQ 中心、讀中速率、讀後翻轉率與雜訊功率相同。輸入直接算期望和，不抽樣，沒有種子。兩步擬合的最適參數都是真值。

[`reference.json`](reference.json) 保存 `ordinary` 的 T1 與 p_e 雙側端點。期望和用有限段模型，端點用讀出鏈後續研究的 `26/proto/profiles.py`。權重固定在真值：零等待用從熱布居開始的一輪有限段共變異數，逐塊累加；正等待用長程共變異數。IQ 箱界改為 ±6，四個端點均未碰箱界。腳本逐一固定光滑目標值，用 SciPy 最小平方求其餘參數，再求 ΔJ = 0.999 與 1.001 的根。測試以這個區間檢查端點，不需擬合器的內部參數；端點也不得偏離原型值超過點估到原型端點距離的 1%。

圖的參考值用原型的單窗動差組熱起點讀對，再以中心差分將 49 維共變異數傳到固定 IQ 軸上的相關。測試比較振幅與首點、中點、末點的誤差棒。這些生成腳本接收原型根目錄與 JSON 路徑；端點腳本先讀期望和，再寫參考值。

## 抽樣回歸資料

以下 NPZ 的 `sums` 均為 `(31, 49)`，`blocks`、`pairs` 各為 `(31,)`。等待軸從 0 到 75 µs，每隔 2.5 µs；每點 6 輪，每輪 8,000 個區塊。兩態檔另存 `waits`；三態檔的等待軸由測試重建。檔案只保存統計和與計數，不含單發 IQ。

| 檔案 | 研究場景與抽樣種子 |
| --- | --- |
| [`two_state_false_crossing.npz`](two_state_false_crossing.npz) | T-B pe05 ×0.1 第 26 份，13158813503063989134 |
| [`two_state_retry_204.npz`](two_state_retry_204.npz)、[`two_state_retry_294.npz`](two_state_retry_294.npz) | T-A pe05，第 204 或 294 份。NumPy `SeedSequence` 輸入為 `[1413629507, 539365907, 13, replicate]` |
| [`off_x0.1_06.npz`](off_x0.1_06.npz) | 讀出鏈後續研究的 T-C-off-x0.1 第 6 份，15580349737037617738，原樣取自凍結累加和 |

- **零等待誤升三態。** 全用長程權重時，J₂ = 1950.99，高過檢測線 1651.728。零等待改用有限段權重後，J₂ = 1494.43，回報兩態。以加入重試前的 Git `56cd72614` 在獨立 checkout 呼叫 `fit_readout_chain_t1`，取得 J₂、T1（µs）及 p_e 的點估與雙側端點。測試用相對容差 10⁻⁹ 核對這組參考值。只取第 2–31 點時，對照 J₂ = 1441.091，T1 點估及端點為 49.9638、49.3090、50.6316 µs。
- **未收斂與暖起點重試。** 第 204 份原兩步均未收斂，J₂ = 46,132.78，超過 1651.728。全段重試兩步收斂，J₂ = 1482.92，回報兩態。第 294 份原第一步未收斂，J₂ = 1491.38。重試第一步仍未收斂，即使第二步收斂，也保留原估計與旗標。
- **三態區間找到更低的 J。** 修法試驗的原擬合為 J = 2071.8502505、p_e 下端 0.00313775。從區間試步的最低 J 出發，以原第二步權重與參數範圍精修，再重算區間，得到 J = 1365.7219136、p_e 下端 0.24837052。測試以這組重新定基準的結果驗收。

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
from model49 import Model49, _basis, _operators, window_moments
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
read = Readout(np.array([.31+.24j, 1.17-.63j]), np.array([[-.16,.16],[.08,-.08]]),
               np.array([[.93,.07],[.06,.94]]), .37)
p = np.array([.72,.28])


def finite_covariance(read, p, length):
    # Sum by start block, carrying the joint first moment of the disjoint
    # earlier rewards and the state at the current block. No matrix doubling.
    _, left, right, collect = _basis()
    block, joint = _operators(read, True)
    head, tail = block[left], block[right]
    single = collect * (~PAIR_MASK)[:, None]
    reward = head @ tail
    same = (joint[left[:, None], left] @ joint[right[:, None], right]).sum(-1)
    neighbor = (head[:, None] @ joint[right[:, None], left] @ tail).sum(-1)
    first = np.einsum("fa,aij->fij", collect, reward)
    previous = np.zeros_like(p)
    lagged = np.zeros((49, len(p)))
    mean = np.zeros(49)
    second = np.zeros((49, 49))
    for i in range(length):
        # For the final block drop paired terms. The remaining constant right
        # factors sum over an unused transition, which preserves total mass.
        select = single if i == length - 1 else collect
        current = select @ reward.sum(-1)
        mean += current @ p
        forward = collect @ (neighbor @ previous) @ select.T + lagged @ current.T
        second += select @ (same @ p) @ select.T + forward + forward.T
        lagged = lagged @ block[0] + previous @ first
        previous, p = p, p @ block[0]
    return second - np.outer(mean, mean)


cov0 = finite_covariance(read, p, length=800)[np.ix_(MOMENTS, MOMENTS)]
n0 = counts[0, MOMENTS]
cov0 = 10 * cov0 / np.outer(n0, n0)
sigma0 = np.sqrt(np.diag(cov0))
eig = np.linalg.eigvalsh(cov0 / np.outer(sigma0, sigma0))
assert eig[0] > 1e-9 * eig[-1]  # floor inactive for this fixture
weights[0] = np.linalg.solve(np.linalg.cholesky(cov0), np.eye(len(cov0)))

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
mom = window_moments(read, 2)
transition = mom[0,0].real
projected = (rotation*mom[1,0]).real
square = ((rotation**2*mom[2,0]).real + mom[1,1].real)/2
pair = (transition @ projected + projected @ transition)/2
pair_square = (transition @ square + 2*projected @ projected + square @ transition)/4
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

## 三態參考值

[`exact_three.json`](exact_three.json) 保存 `ordinary`、`tied`、`weak`、`swapped` 的有限段期望和。各組為 `(13, 49)`，每點 10 輪，每輪 800 個區塊，沒有抽樣。來源態順序為 f、g、e。`ordinary` 核對標籤，`tied` 核對 e/f 警告。`weak` 的熱 f 布居為 0，讀出仍會把布居移到 f；慢模態約 714 µs，掃描只到 48 µs。`swapped` 的兩個振幅接近，至少一個判定端點的振幅排序與點估相反。

[`reference_three.json`](reference_three.json) 保存 `ordinary` 的 10 個端點，分屬 T1、第二個弛豫時間及 g/e/f 熱布居的雙側區間。第一個腳本用有限段模型產生和。第二個腳本用原型 SQCQP 求端點，並在固定目標值下獨立求最小 J，取 ΔJ = 0.999 和 1.001 的根。原型白化參數的 conductance 順序為 ge、ef、gf，而腳本局部使用 ge、gf、ef，送入白化前換序。參考的箱界只把 IQ 改為 ±6，端點均不貼 IQ 箱界。

兩個腳本都以原型根目錄和輸出 JSON 為參數。端點腳本另在中間接收前一個腳本產生的 JSON。下列片段記錄參考值的產生方式，測試只讀已入庫的 JSON。

### 生成三態精確期望和

```python fragment
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

root, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / "27/fs"))
from finite49 import finite_sums
from model49 import _operators
from scene import Readout

centers = np.array([-0.8 + 0.4j, 0.62 - 0.45j, 1.0 + 1.3j])
generator = np.array([[-0.07, 0.03, 0.04], [0.04, -0.09, 0.05], [0.02, 0.06, -0.08]])
flip = np.array([[0.97, 0.02, 0.01], [0.015, 0.955, 0.03], [0.025, 0.01, 0.965]])
noise = 0.08
left, right = np.triu_indices(3, k=1)
cases = {}
for name, p, rates, step, points, length, rounds in [
    ("ordinary", [.17, .57, .26], [.031, .046, .022], 5., 13, 800, 10),
    ("tied", [.2, .6, .2], [.031, .046, .022], 5., 13, 800, 10),
    ("weak", [0., .5, .5], [.011, .013, .0014], 4., 13, 800, 10),
    ("swapped", [.17, .57, .26], [.031, .046, .0688], 5., 13, 800, 10),
]:
    p = np.array(p)
    q = np.zeros((3, 3))
    q[left, right] = rates * p[right] / (p[left] + p[right])
    q[right, left] = rates * p[left] / (p[left] + p[right])
    q -= np.diag(q.sum(axis=1))
    waits = step * np.arange(points)
    scene = SimpleNamespace(kind="t1", initial=None, blocks_per_segment=length, rounds=rounds)
    prepared = SimpleNamespace(drives=expm(waits[:, None, None] * q), initial=p, scene=scene)
    if name == "weak":
        g = np.array([[0., .016, .023], [.1, 0., .026], [.09, .032, 0.]])
        f = np.array([[0., .012, .017], [.2, 0., .021], [.184, .032, 0.]])
        readout = Readout(centers, g - np.diag(g.sum(1)), f + np.diag(1 - f.sum(1)), .06)
    else:
        readout = Readout(centers, generator, flip, noise)
    operators, _ = _operators(readout, False)
    cases[name] = dict(
        waits=waits.tolist(), blocks=length * rounds, pairs=(length - 1) * rounds,
        sums=finite_sums(prepared, operators).tolist(),
    )
output.write_text(json.dumps(cases) + "\n")
```

### 生成三態端點

```python fragment
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.special import softmax

root, data, output = map(Path, sys.argv[1:])
sys.path[:0] = [str(root / x) for x in ("26/proto", "27/fs")]
from profiles import End, endpoint
from finite49 import finite_sums
from fit49 import MOMENTS, _whiten
from model49 import _operators
from scene import Readout, Scene
from stats49 import PAIR_MASK

case = json.loads(data.read_text())["ordinary"]
waits = np.asarray(case["waits"])
blocks = np.full(len(waits), case["blocks"])
pairs = np.full(len(waits), case["pairs"])
counts = np.where(PAIR_MASK, pairs[:, None], blocks[:, None])
observed = np.asarray(case["sums"])
scene = SimpleNamespace(kind="t1", initial=None, blocks_per_segment=800, rounds=10)
left, right = np.triu_indices(3, k=1)
off = np.where(~np.eye(3, dtype=bool))

# Permute to g/e/f at the reference optimum; keep indices fixed along a profile.
order = [1, 2, 0]
p0 = np.array([.57, .26, .17])
rates = np.array([.022, .031, .046])
centers = np.array([-.8, .4, .62, -.45, 1., 1.3]).reshape(3, 2)[order].ravel()
g = np.array([[-.07,.03,.04],[.04,-.09,.05],[.02,.06,-.08]])[np.ix_(order, order)]
f = np.array([[.97,.02,.01],[.015,.955,.03],[.025,.01,.965]])[np.ix_(order, order)]
x0 = np.r_[centers, g[off], f[off], np.log(p0[1:]/p0[0]), rates/10]
k0 = rates * p0[left] * p0[right] / (p0[left] + p0[right])
physical = Scene("t1", 3, waits, 800, 10, .08)
weights, _ = _whiten(np.r_[x0[:20], np.log(k0[[0, 2, 1]])], physical, counts, blocks)

def wait(x):
    p = softmax(np.r_[0., x[18:20]])
    q = np.zeros((3, 3))
    q[left, right] = 10*x[20:] * p[right] / (p[left] + p[right])
    q[right, left] = 10*x[20:] * p[left] / (p[left] + p[right])
    return p, q - np.diag(q.sum(axis=1))

class Reference:
    n, common = 3, 18
    x = x0
    lo = np.r_[np.full(6, -6.), np.zeros(6), np.full(6, 1e-12), np.full(2, np.log(1e-12)), np.full(3, 1e-12)]
    hi = np.r_[np.full(6, 6.), np.full(6, 5.), np.full(6, .45), np.full(2, -np.log(1e-12)), np.ones(3)]
    fit = SimpleNamespace(j=0.)

    def residual(self, x):
        p, q = wait(x)
        g, f = np.zeros((3, 3)), np.zeros((3, 3))
        g[off], f[off] = x[6:12], x[12:18]
        read = Readout(x[:6:2]+1j*x[1:6:2], g-np.diag(g.sum(1)),
                       f+np.diag(1-f.sum(1)), .08)
        prepared = SimpleNamespace(drives=expm(waits[:,None,None]*q), initial=p, scene=scene)
        sums = finite_sums(prepared, _operators(read, False)[0])
        means = ((sums-observed)/counts)[:, MOMENTS]
        return (weights @ means[...,None]).ravel()

    def jac(self, x, r):
        return approx_derivative(self.residual, x, f0=r, method="3-point")

    def joint(self, x):
        r = self.residual(x)
        return r, self.jac(x, r)

    def values(self, x):
        p, q = wait(x)
        eig = np.linalg.eigvalsh(np.sqrt(p[:,None]/p) * q)
        return dict(t1_us=-1/eig[1], t1b_us=-1/eig[0], g=p[0], e=p[1], f=p[2])

    def jet(self, x, key, *, second):
        value = lambda v: self.values(v)[key]
        return value(x), approx_derivative(value, x, method="3-point").ravel(), None

    def domain(self, key, _):
        return (0., 10*waits.max()) if key.endswith("_us") else (0., 1.)

ref = Reference()
r, jac = ref.joint(x0)
ref.fit.j = float(r@r)
assert ref.fit.j < 1e-16
out = {}
for key in ref.values(x0):
    out[key] = []
    for side in (-1, 1):
        work = {}
        end = endpoint(ref, key, side, 1., End(x=x0, r=r, a=jac), work)
        assert end, work
        # Recover the nearby independent constrained optimum with a residual
        # penalty on the target. Verify that the constraint error is negligible.
        scale = abs(end.c-ref.values(x0)[key])
        def criterion(value):
            def residual(z):
                return np.r_[ref.residual(z), 1e4*(ref.values(z)[key]-value)/scale]
            ans = least_squares(residual, end.x, bounds=(ref.lo, ref.hi),
                                gtol=1e-9, ftol=1e-10, xtol=1e-12)
            assert ans.success and abs(ref.values(ans.x)[key]-value) < 1e-7*scale
            rr = ref.residual(ans.x)
            return rr@rr - ref.fit.j

        bracket = sorted((end.c-.02*scale, end.c+.02*scale))
        band = sorted(brentq(lambda v: criterion(v)-target, *bracket, xtol=1e-13)
                      for target in (.999, 1.001))
        out[key].append(dict(reference=end.c, delta_j=work["delta_j"], band=band))
output.write_text(json.dumps(out, indent=2)+"\n")
```
