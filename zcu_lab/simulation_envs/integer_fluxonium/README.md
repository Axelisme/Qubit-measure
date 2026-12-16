**讀者：** operator、lab-author、agent。啟動零磁通的離線環境，量得 Pump 與 Stokes 的載波再準備高能態。

# Integer-fluxonium 模擬環境

這個範例用單顆 fluxonium、兩條 charge drive 和一條 cavity readout。沒有 fast-flux、coupler 或 mux。模型以 Mencia 2024 Device D 為電路起點；[default.yaml](default.yaml) 和[欄位指南](field-guide.md#circuit-bath-and-routing)列出設定及單位，不是實機校準。編譯用板子通道與時脈查[共用板子 profile](../profiles/qick_216_v2.yaml)。支援機制見 [ADR-0086](../../../docs/adr/0086-simulator-charter.md)，startup 與模型檔的分工見 [ADR-0097](../../../docs/adr/0097-simulation-environment.md)。

## 啟動與 entry

1. 初次使用時在 repo root 複製工作副本。只修改副本，再重啟 GUI 讀入設定。

   ```bash
   cp zcu_lab/simulation_envs/integer_fluxonium/default.yaml zcu_lab/simulation_envs/integer_fluxonium/integer_fluxonium.yaml
   ```

2. 用可信的 [startup.py](startup.py) 開啟新 Measure GUI。建議指定獨立、既存的專案根目錄。不要拿其他環境的 entry 當校準，也不與硬體量測共用資料。

   ```bash
   uv run --directory . --no-sync -- python -m apps.measure \
     --project-root /absolute/path/to/existing-project \
     --script zcu_lab/simulation_envs/integer_fluxonium/startup.py
   ```

3. 確認選到 `integer-fluxonium-demo/initial`，並用[來源查核步驟](../README.md#查核目前的模擬來源)核對模擬 SoC。首次建立 [entry template](entry-template.yaml) 的 Q1、R1 與 `flux_bias`，不含 pulse library；既有 entry 保留修改與 aliases。不完整的 entry 或無效設定會報錯，缺本機 YAML 不讀 preset。

Q1 的 wiring 指向第一條 charge drive；第二條要在需要它的表單明填。比對 [preset 接線](default.yaml) 和 [readout 參考設定](field-guide.md#readout-settings-and-five-checks) 後，將經審閱的讀出填入表單或存為 `R1.module.readout` 所指的模組。[通用 Readout 範本](../../README.md#新建-module-的範本)有自己的長度和 trigger margin，不讀模型 YAML。啟動的資源交接依 [ADR-0064](../../../docs/adr/0064-process-startup.md)，舊元件文件須[明確升級](../../../docs/parameter-upgrades.md)。

## 量躍遷與準備高能態

1. 開 `twotone/freq`，填自選掃頻範圍並審閱讀出、平均與 timing。`Q1.freq` 初始留空，Frequency Start／Stop 還未有效，不會用模型補頻率。
2. 將 Init Pulse 留在 None，從基態分別量 0–1 和 0–3。以量得的 0–3 頻率，用 amplitude 或 length Rabi 校準 π03；保存審閱過的 pulse 或保留其設定。
3. 回到 `twotone/freq`，以 library pulse 或 Inline 填 Init Pulse 的 π03，固定其載波，再掃 Probe Pulse 找 3–2。序列依序做 reset、π03、probe、readout。
4. 用量得的 0–3、3–2 作 Pump、Stokes，不把它們寫回代表 0–1 的 `Q1.freq`。Raman 中心用光譜估計 0–2 splitting。

擬合及寫回見 [Twotone spectroscopy guide](../../v2/twotone/freq/guide.md)。換來源後用 Defaults 重取初值，須先保留未保存的表單設定；Refresh 保留已填輸入，見 [Measure 表單契約](../../v2/gui-contracts.md)。表單可見不表示 cfg 有效或準備脈衝已校準。不要用模型頻譜選搜尋範圍，見 [ADR-0097〈每輪輸入〉](../../../docs/adr/0097-simulation-environment.md#每輪輸入)。

## 三態參考與後續量測

| 入口 | 用途 |
| --- | --- |
| [Qutrit population](../../v2/singleshot/qutrit_population/guide.md) | 取得 g/e/f 參考，分析並 Apply centroid3 讀出校準。 |
| [STIRAP delay](../../v2/twotone/stirap/delay/guide.md) | 掃 Stokes lead。 |
| [STIRAP amplitude](../../v2/twotone/stirap/amplitude/guide.md) | 掃 Pump × Stokes signed gain。 |
| [STIRAP detuning](../../v2/twotone/stirap/detuning/guide.md) | 掃 Pump × Stokes 相對載波頻偏。 |
| [Raman](../../v2/twotone/raman_gf/guide.md) | 掃取樣 envelope 的雙光子頻率、area 或兩者。 |

Apply 參考讀出後再開實驗或按 Defaults，讓下一次 Run 固定該校準。STIRAP／Raman 的 classified 與 corrected 結果及 MCP 入口見 [Recipes](../../recipes/README.md#讀出調參)。投影觸發與未配對腔驅動的限制見 [Single-fluxonium〈Complete timelines〉](../../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md#complete-timelines)。

[Field guide 的 basis 檢查](field-guide.md#shared-default-and-historical-reference-basis) 只驗證其記錄的控制與預算，不保證整張掃描網格、較強驅動或硬體 fidelity。[Envelope 變更說明](field-guide.md#envelope-amplitude-revision) 列出不可用目前刻度重現的歷史設定；不要直接把舊轉移率當成驗收結果。
