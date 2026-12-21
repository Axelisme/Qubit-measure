**讀者：** framework-dev、agent。判讀讀出校準的光子數上限與收斂證據。

# Fock 讀出限制

## Fock 讀出校準

[`readout_fock_limits.py`](readout_fock_limits.py) 比每個能態的 Poisson 加權 Fock 拉移和 dispersive 拉移。這是設計環境時用的工具，應該只收參數：設計者解析環境設定，再把參數交給它分析。使用者 2026-12-15 裁定工具本身不讀 `simulation_envs`，[ADR-0072 的依賴規則](../docs/adr/0072-module-boundaries.md#使用者空間的依賴原則)也不為它開例外。程式還沒照這個裁定改，現在仍從 caller 指名的 `$envs` 目錄讀該環境的 `default.yaml`；新工具不要仿照。需核准後在 Colab 跑校準。使用 [機制目錄的 `n_crit,k` 與 `c_k`](../lib/zcu_tools/simulators/README.md#dispersive-readout-photon-limit) 判讀各能態，避免用其他能態的光子數替代。

自身拉移誤差超過腔 linewidth 的 5% 即失準。JSON 的 crossing 若沒有 `bracket_low_photons`，表示第一點已失準，只得到上限。掃到上限仍沒有 crossing 則檢查 `lower_bound` 與收斂；下界不是 crossing。兩個配置須各自夾住 crossing，或同達上限且峰值和兩配置差仍有裕度。看 N／2N 或 W／2W 證據；exit 0 不表示收斂。分段光子窗只驗該段，前段要另有證據；[掃描收據](_readout_fock_sweep.py)的 `window_cutoff_check` 和 `window_sampling` 可查 halo 與寬窗抽樣覆蓋。
