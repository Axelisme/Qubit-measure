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

**讀者：** lab-author。用原生 QICK 在 FTF 模擬器做雙路 mux 取數，掃其中一路的接收解調相位。

選 repo 的 `.venv` Python kernel，按 **Run All**。也可以只把 `_initialize()` 和 `_body()` 貼回[練習版](../ftf.md)。
還沒轉成 `.ipynb`？見 [FTF 開啟步驟](../../README.md#開啟-ftf-notebook)。

## 1. 載入環境

載入 FTF 模擬 preset 和 `qick_216_v2` 板子 preset。

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
```

## 2. 定義 Program

按 `cfg["ro_chs"]` 的順序宣告兩路 readout。`declare_gen()` 的 `ro_ch` 用第一路做頻率對齊。Pulse 的 `mask=[0, 1]` 選 **tone 索引**，不是 readout channel 編號。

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
                ch=ro_ch,
                length=cfg["ro_length"],
                freq=freq,
                gen_ch=cfg["gen_ch"],
                phase=cfg["readout_phase"] if ro_ch == cfg["sweep_readout"] else 0.0,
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

## 3. 設定參數

預設掃 Readout 2。把 `readout_ch` 改為 `3` 可切換到 Readout 3，也可調整 `reps` 改變每個相位的 shot 數。改完後從這格跑到畫圖。繪圖的顏色與中心連線依賴固定的 `phases` 順序：0°、90°、180°、270°、360°。

gen7 把兩個 tone 送到 FTF 的同一條 readout 線。PFB readout 2、3 共用一個 ADC，分別解調 R1、R2 的頻帶。Tone 與解調頻率填絕對頻率，單位是 MHz，不扣 mixer 頻率。Gain 是正規化 DAC 振幅，相位用度，時間用 µs。

每個 shot 在 `t=0` 播放 4.17 µs 的 pulse。`trig_offset` 是從 pulse 開始到兩路同時觸發的時間，預設 1.17 µs。`ro_length` 是每路的積分時間，預設 3 µs。

```python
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

readout_ch = 2  # Change to 3 to sweep Readout 3 instead.
phases = (0, 90, 180, 270, 360)
reps = 16_384
```

## 4. 掃相位取數

每個相位各建一個 Program，取一輪 `reps` 個 shots，預設為 16,384。只改選定 readout 的解調相位，另一路固定為 0°，發射相位不變。

`get_raw()` 按宣告順序回傳兩路的積分和，只保留選定的那一路。即使編譯或取數失敗，`finally` 仍會呼叫 `env.close()`，釋放模擬引擎並關閉所有 FakeDevice。

```python
readout_index = cfg["ro_chs"].index(readout_ch)
raw_by_phase = {}
env = ftf(settings, soccfg=soccfg, time_scale=0)
try:
    for phase in phases:
        phase_cfg = {**cfg, "sweep_readout": readout_ch, "readout_phase": phase}
        program = DualMuxReadout(
            env.soccfg, reps=reps, final_delay=2.0, cfg=phase_cfg
        )
        program.acquire(env.soc, rounds=1, progress=False)
        raw_by_phase[phase] = program.get_raw()[readout_index]
finally:
    env.close()
```

## 5. 畫 I/Q 散點與中心

每個相位的 raw I/Q 形狀是 `(reps, 1, 2)`，依序是 shot、觸發、I/Q。預設每個相位有 16,384 個 shots。取 `[:, 0, :]` 選出每個 shot 唯一一次觸發的積分和，再除以積分窗的樣本數。圖上的 I/Q 是窗內平均值，單位為 ADC counts。

```python
n_samples = program.us2cycles(cfg["ro_length"], ro_ch=readout_ch)
iq_by_phase = {phase: raw[:, 0, :] / n_samples for phase, raw in raw_by_phase.items()}
centers = np.array([iq_by_phase[phase].mean(axis=0) for phase in phases])

shown_shots = min(256, len(iq_by_phase[phases[0]]))
colors = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple")
fig, (cloud_ax, center_ax) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")

for phase, color, center in zip(phases, colors, centers, strict=True):
    shots = iq_by_phase[phase][:shown_shots]
    face = "none" if phase == 360 else color
    cloud_ax.scatter(
        shots[:, 0],
        shots[:, 1],
        s=12,
        alpha=0.5,
        facecolors=face,
        edgecolors=color,
        label=f"{phase}°",
    )
    center_ax.scatter(
        *center,
        s=100 if phase == 360 else 48,
        facecolors=face,
        edgecolors=color,
        zorder=3,
    )

square = centers[[0, 1, 2, 3, 0]]
center_ax.plot(square[:, 0], square[:, 1], color="0.6", zorder=1)
for ax in (cloud_ax, center_ax):
    ax.scatter(0, 0, marker="+", color="black", s=80, zorder=4, label="Origin")
    ax.set(xlabel="I (ADC counts)", ylabel="Q (ADC counts)", aspect="equal")

cloud_ax.set_title(f"Readout {readout_ch}: {shown_shots} shots per phase")
center_ax.set_title("Measured centers (zoomed)")
fig.legend(*cloud_ax.get_legend_handles_labels(), loc="outside lower center", ncols=6)
plt.show()
```

左圖每個相位從第一個 shot 畫起，至多顯示 256 個 shots。右圖用各相位的全部 shots 計算中心，再放大中心所在的區域。黑色十字是原點，兩圖都用等比例座標。

0°、90°、180°、270° 的中心連成近似正方形。正方形是中心的排列，不是點雲的外形。360° 和 0° 的解調相位相同，空心的 360° 標記應落在 0° 實心標記附近，兩次取數的雜訊仍可能不同。圖上沒有對 shot 做事後旋轉。這些點不作為實機或 g/e 態的校準值。
