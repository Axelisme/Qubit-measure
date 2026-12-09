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

**讀者：** lab-author。用原生 QICK 在 FTF 模擬器取雙路 single-shot I/Q。

這份答案不用修改；也可以只把 `_initialize()` 和 `_body()` 貼回[練習版](../ftf.md)。
選 repo 的 `.venv` Python kernel，按 **Run All**。還沒轉成 `.ipynb`？見 [FTF 開啟步驟](../../README.md#開啟-ftf-notebook)。

```python
from pathlib import Path

import matplotlib.pyplot as plt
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

板子 preset 的 gen7 把兩個 tone 送到 FTF 的同一條 readout 線。PFB readout 2、3 共用一個 ADC，分別解調 R1、R2 的頻帶。

QICK 的 tone 與解調頻率用絕對頻率，單位是 MHz，不扣 mixer 頻率。Gain 是正規化 DAC 振幅，相位用度，時間用 µs。每個 shot 在 `t=0` 播放 4.17 µs 的 pulse，在 `t=1.17` 同時觸發兩路，各積分 3 µs。

`SimulationAcquireMixin` 讓原生 QICK Program 能向模擬 SoC 取數。`_initialize()` 按 `cfg["ro_chs"]` 的順序宣告兩路，用第一路做 gen7 的頻率對齊參考。Pulse 的 `mask=[0, 1]` 選 **tone 索引**，`trigger()` 的 `ros=[2, 3]` 才是 readout channel 編號。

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

一輪取 256 個 shots。`acquire()` 的回傳值是平均 IQ；這裡在關閉環境前用 `get_raw()` 取出逐 shot 資料。即使編譯或取數失敗，`finally` 仍會關閉模擬引擎與 FakeDevice。

```python
env = ftf(settings, soccfg=soccfg, time_scale=0)
try:
    program = DualMuxReadout(env.soccfg, reps=256, final_delay=2.0, cfg=cfg)
    program.acquire(env.soc, rounds=1, progress=False)
    raw_iq = program.get_raw()
finally:
    try:
        env.close()
    finally:
        env.devices.close_all_devices()
```

## 兩路 single-shot I/Q

`get_raw()` 按宣告順序回傳 Readout 2、3 的資料。每路形狀為 `(256, 1, 2)`，依序是 shot、觸發、I/Q。每個 shot 只觸發一次，所以取 `[:, 0, :]`。將積分和除以積分窗的樣本數，得到每個 shot 在積分窗內的平均 I/Q，單位是 ADC counts。

```python
fig, axes = plt.subplots(
    1, 2, figsize=(9, 4), sharex=True, sharey=True, layout="constrained"
)
for ax, ro_ch, iq in zip(axes, cfg["ro_chs"], raw_iq, strict=True):
    n_samples = program.us2cycles(cfg["ro_length"], ro_ch=ro_ch)
    i, q = (iq[:, 0, :] / n_samples).T
    ax.scatter(i, q, s=12, alpha=0.6)
    ax.set(title=f"Readout {ro_ch}", xlabel="I (ADC counts)", aspect="equal")

axes[0].set_ylabel("Q (ADC counts)")
plt.show()
```

每張圖有 256 個點，每點是一個 shot。兩圖共用座標範圍，方便比較點雲的中心和散布。這些點是模擬結果，不是實機校準值。
