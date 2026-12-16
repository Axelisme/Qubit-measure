**讀者：** lab-author、framework-dev。建立只產生白噪音 IQ 的離線環境。

# 白噪音環境

在 repo root 載入 [profile.yaml](profile.yaml) 作編譯設定，並明填雜訊與接線。這個範例只建立 `env`，不連硬體，也不模擬脈衝的物理響應。

```python
from pathlib import Path

from zcu_tools.program import load_soccfg
from zcu_tools.simulators.environment import white_noise

profile_path = Path("zcu_lab/simulation_envs/white_noise/profile.yaml")
soccfg = load_soccfg(profile_path)
env = white_noise(soccfg, std_adc=1.0, seed=27, routes="all")
```

[`white_noise` 工廠](../../../lib/zcu_tools/simulators/environment.py) 說明 sample 單位、seed 和 `routes` 的填法。接下來要編譯 timeline 並取得 IQ，見 [Program simulation〈Build and own an environment〉](../../../lib/zcu_tools/program/v2/simulation/README.md#build-and-own-an-environment)。工廠、呼叫端和 GUI 的責任見 [ADR-0097〈獨立模擬的組裝與清理〉](../../../docs/adr/0097-simulation-environment.md#獨立模擬的組裝與清理)。
