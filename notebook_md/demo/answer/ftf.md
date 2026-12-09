---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
  kernelspec:
    display_name: zcu-tools
    language: python
    name: python3
---

# 原生 QICK：FTF 雙路 mux readout 標準答案

**讀者：** lab-author。用原生 QICK Program 在 FTF 模擬器發兩個 tone，分開讀出兩路 IQ。

這一頁可以直接執行。要練習時，開啟[練習版](../ftf.md)；也可以只把這裡的 `_initialize()` 和 `_body()` 貼回練習版。

## 開啟 notebook

請在 repo root 開終端機。若尚未安裝工作站的 `client` 依賴，先執行 `uv sync --directory "$PWD" --locked --no-dev --extra client`。裝好後可離線執行，不用裝 Qt、開量測 GUI、建立 entry 或連實體儀器。

```shell
uv run --directory "$PWD" --no-sync -- jupytext --to ipynb notebook_md/demo/answer/ftf.md
```

用 notebook 編輯器開啟同目錄生成的 `ftf.ipynb`，選 repo 的 `.venv` Python kernel，從第一格開始執行。Kernel 的工作目錄要在此 repo 內，例如 repo root 或 notebook 所在的目錄。程式會往上找 preset，不必手動改路徑。

也可以不開 notebook 編輯器。在 repo root 用 Bash 執行下列命令。Jupytext 會把答案的 Python cells 轉成腳本，直接執行，不生成 `.ipynb`：

```shell
(
  set -o pipefail
  uv run --directory "$PWD" --no-sync -- jupytext --to py:percent --output - notebook_md/demo/answer/ftf.md |
    uv run --directory "$PWD" --no-sync -- python -
)
```

## 接線與參數

[板子 preset](../../../zcu_lab/simulation_envs/profiles/qick_216_v2.yaml) 的 gen7 是 mux generator。它把兩個 tone 送到 FTF 的同一條 resonator readout 線。PFB readout 2 和 3 共用一個 ADC，各自解調同一訊號中的一個頻帶。

| Tone 索引 | 頻率（MHz） | Readout channel | 對應 resonator |
| --- | ---: | ---: | --- |
| 0 | 7189.961400071605 | 2 | R1 |
| 1 | 7079.652710129052 | 3 | R2 |

參數取自 [MG12 範本](../../../zcu_lab/simulation_envs/FTF/entry-library.yaml)，程式不載入 entry。Gen7 使用 NQZ 1，mixer 頻率是 7135 MHz。QICK v2 的 tone 與解調頻率填絕對頻率，不用先扣掉 mixer。每個 tone 的 gain 為 0.03，是正規化 DAC 振幅；phase 為 0°。

每次 repetition 在 `_body()` 的 `t=0` 播一個 4.17 µs 的 mux pulse。在 `t=1.17` 同時觸發兩路，各積分 3 µs。QICK 的時間與長度參數用 µs。

```python
from pathlib import Path

from qick.asm_v2 import AveragerProgramV2

from zcu_tools.program import load_soccfg
from zcu_tools.program.v2.simulation import SimulationAcquireMixin
from zcu_tools.simulators.ftf.config import load_ftf
from zcu_tools.simulators.ftf.environment import ftf

cwd = Path.cwd()
for directory in (cwd, *cwd.parents):
    presets = directory / "zcu_lab" / "simulation_envs"
    if (presets / "FTF" / "default.yaml").is_file():
        break
else:
    raise FileNotFoundError("請在此 repo 的根目錄或其子目錄執行 notebook。")

settings = load_ftf(presets / "FTF" / "default.yaml").with_telemetry(enabled=False)
soccfg = load_soccfg(presets / "profiles" / "qick_216_v2.yaml")

cfg = {
    "gen_ch": 7,
    "nqz": 1,
    "mixer_freq": 7135.0,
    "tone_freqs": [7189.961400071605, 7079.652710129052],
    "tone_gains": [0.03, 0.03],
    "tone_phases": [0.0, 0.0],
    "ro_chs": [2, 3],
    "ro_length": 3.0,
    "pulse_length": 4.17,
    "trig_offset": 1.17,
}
```

## Program

`SimulationAcquireMixin` 放在 `AveragerProgramV2` 前面，讓同一套 QICK 宣告、排程與 `acquire()` 能用模擬 SoC 取數。

`_initialize()` 依表格順序宣告兩路解調頻率，用第一個 readout 作為 gen7 的頻率對齊參考。`_body()` 播放一次 pulse，用同一個 `trigger()` 觸發兩路。

Pulse 的 `mask=[0, 1]` 選的是兩個 **tone 索引**；`trigger()` 的 `ros=[2, 3]` 才是 readout channel 編號。

```python
class DualMuxReadout(SimulationAcquireMixin, AveragerProgramV2):
    def _initialize(self, cfg):
        self.declare_gen(
            ch=cfg["gen_ch"],
            nqz=cfg["nqz"],
            mixer_freq=cfg["mixer_freq"],
            mux_freqs=cfg["tone_freqs"],
            mux_gains=cfg["tone_gains"],
            mux_phases=cfg["tone_phases"],
            ro_ch=cfg["ro_chs"][0],
        )
        for ro_ch, freq in zip(cfg["ro_chs"], cfg["tone_freqs"], strict=True):
            self.declare_readout(
                ch=ro_ch, length=cfg["ro_length"], freq=freq, gen_ch=cfg["gen_ch"]
            )
        self.add_pulse(
            ch=cfg["gen_ch"],
            name="mux_readout",
            style="const",
            length=cfg["pulse_length"],
            mask=[0, 1],
        )

    def _body(self, cfg):
        self.pulse(ch=cfg["gen_ch"], name="mux_readout", t=0)
        self.trigger(ros=cfg["ro_chs"], t=cfg["trig_offset"])
```

## 取數與清理

取數只跑一輪，平均該輪的 64 次 repetition。`final_delay` 為 2 µs。模擬只讀 Git 內的 `FTF/default.yaml` 和板子 preset，不改本機的 `ftf.yaml`。程式在記憶體內關閉 telemetry，並用 `time_scale=0` 停用模擬等候時間，不改 pulse 或積分窗。

取數後不再需要環境。即使 Program 編譯或取數失敗，`finally` 也會關閉模擬引擎和環境建立的 FakeDevice。

```python
env = ftf(settings, soccfg=soccfg, time_scale=0)
try:
    program = DualMuxReadout(env.soccfg, reps=64, final_delay=2.0, cfg=cfg)
    averaged_iq = program.acquire(env.soc, rounds=1, progress=False)
finally:
    try:
        env.close()
    finally:
        env.devices.close_all_devices()
```

## 讀取兩路 IQ

`acquire()` 按 readout **宣告順序**回傳陣列，所以第一筆對應 2，第二筆對應 3。每筆都是 `(1, 2)`，只有一列，因為每次 repetition 只觸發一次，64 次結果已平均。兩欄依序為 I、Q。

```python
for ro_ch, iq in zip(cfg["ro_chs"], averaged_iq, strict=True):
    i, q = iq[0]
    print(f"Readout {ro_ch}: shape={iq.shape}, I={i:.5f}, Q={q:.5f}")
```

應看到 `Readout 2: shape=(1, 2)` 與 `Readout 3: shape=(1, 2)`，每行各有一對 I、Q。兩筆是同一條線的兩個解調結果，不是兩條獨立的 ADC 線。只開一個 tone 仍可觸發並收到兩路資料，未開的 tone 也不保證對應的 IQ 為零。這些數值只供練習，不是實機校準值。
