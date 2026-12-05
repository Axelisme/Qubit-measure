# White-noise environment

**Last updated:** 2026-12-04

**Readers:** lab-author, framework-dev. Build an explicit Gaussian-noise environment without physical models or hardware.

`profile.yaml` supplies two ordinary generators and one ADC. Load it with
`program.load_soccfg`, then supply every white-noise argument:

```python
from pathlib import Path

from zcu_tools.program import load_soccfg
from zcu_tools.simulators.environment import white_noise

profile_path = Path("zcu_lab/simulation_envs/white_noise/profile.yaml")
soccfg = load_soccfg(profile_path)
env = white_noise(soccfg, std_adc=1.0, seed=27, routes="all")
```

`std_adc` is the nonnegative per-sample I/Q standard deviation. An integer seed
reproduces a call sequence; `None` chooses a random root once. `routes="all"`
connects every generator to every ADC. Supply a tuple of `(generator, ADC)` pairs
to model only explicit connections instead. No pulse response is modeled.
After acquisition has finished, call `env.close()`. It has no backend resources
to release. Call `env.devices.close_all_devices()` separately. The board profile
sets compile capabilities; loading it does not connect to hardware.
