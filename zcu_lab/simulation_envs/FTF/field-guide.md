# FTF YAML v2 欄位指南

**讀者：** lab-author、framework-dev、agent。依 YAML 欄位、單位與模型限制設定 FTF 環境並對照 entry 接線。

本指南對照 [default.yaml](default.yaml) 與 [entry-template.yaml](entry-template.yaml)。啟動方式見 [環境 README](README.md)。下文解釋樣板的 YAML 欄位；可接受的完整欄位與驗證規則見 [simulators.ftf.config](../../../lib/zcu_tools/simulators/ftf/config/README.md) ，實際組裝與演化限制見 [FTF 契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md)。

樣板的 circuit energies、couplings 與 resonator frequencies 採用《FTF Architecture for Quantum Computing》第 5 章 Table 5.1 的 Device A。DC、微波、接收器與數值設定包含本機手動調整值，不能當作其他晶片的校準結果。樣板可執行，不代表截斷已收斂或模型適用於所有工作點。

## 目錄

- [先分清楚設定用途](#先分清楚設定用途)
- [文件結構與共通規則](#文件結構與共通規則)
- [Chip：物理電路與耦合](#chip物理電路與耦合)
- [Drift：跨 acquisition 損耗漂移](#drift跨-acquisition-損耗漂移)
- [Design：設計初猜](#design設計初猜)
- [DC bias：live 電源與靜態磁通掃描](#dc-biaslive-電源與靜態磁通掃描)
- [Drive lines：charge 與小訊號 flux 校準](#drive-linescharge-與小訊號-flux-校準)
- [Flux lines：序列內磁通校準與濾波](#flux-lines序列內磁通校準與濾波)
- [Readout：drive → 物理 resonators → ADC](#readoutdrive--物理-resonators--adc)
- [Numerics：native、local、system 與 solver](#numericsnativelocalsystem-與-solver)
- [Generator、ADC 與 entry 接線對照](#generatoradc-與-entry-接線對照)
- [採用 v2 與調參順序](#採用-v2-與調參順序)

## 先分清楚設定用途

- `chip` 描述 F1、coupler、F2 的物理參數。Flux noise 與耗散也是物理模型的一部分。
- `dc_bias` 設定 live DC 電源與靜態磁通工作點。`drive_lines` 透過 charge 或小訊號 flux 算符驅動迴路。`flux_lines` 另宣告序列內的磁通校準與濾波，`readout` 描述讀出訊號路徑。
- 可選的 `drift` 讓 `chip` 損耗在不同 acquisition 之間漂移，同一次 acquisition 內固定。它不放在 entry 內。
- 可選的 `design` 保存環境作者填的設計初猜，與物理真值分開，不參與模擬演化。
- `numerics` 決定基底維度、系統保留維度、solver 精度與亂數種子。它不描述晶片性質。

`DriveLine.operator: flux` 使用固定 DC 工作點的一階線性算符，限於小訊號。序列內改變磁通的 pulse 使用獨立的 `flux_lines`，不沿用這個線性算符。省略 `flux_lines` 時，DC bias、靜態磁通掃描、charge drive、小訊號 flux drive 與 readout 設定不變。使用未綁定的 generator 仍會失敗。

`chip` 的 flux-noise 與 flux-line loss 參數只描述物理雜訊與耗散，不建立 pulse 控制線。`flux_lines` 宣告從 generator gain 到各迴路 reduced flux 的轉換與濾波。數值接線與演化限制由 [FTF 契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md) 說明。

## 文件結構與共通規則

```yaml
format: zcu.ftf
version: 2
chip: # Physical circuits and couplings.
  # ...
drift: null # Optional acquisition-frozen loss drift; omitted/null disables it.
design: # Optional independent predictor guesses, keyed by entry qubit name.
  # ...
dc_bias: # Static offsets and live DC devices.
  # ...
drive_lines: # Named charge/small-signal flux drive lines; may be omitted or empty.
  # ...
flux_lines: {} # Optional f1/coupler/f2 fast-flux routes; empty disables all.
readout: # Pulse drive/ADC, two physical resonators and optional mux drive/ADCs.
  # ...
numerics: # Basis sizes, solver accuracy and root RNG seed.
  # ...
```

這是結構示意，不是可直接載入的完整文件。YAML key 順序不影響載入。表中的「必填」表示省略會報錯，沒有隱藏預設值。「有限數」排除 NaN 與正負無限大，可帶正負號，除非該列另有限制。整數欄位不可填小數、字串或布林值。所有 record 都拒絕未知欄位，錯誤會指出欄位路徑。

| 頂層欄位 | 用途與合法內容 | 必填／省略語意 |
| --- | --- | --- |
| `format` | 格式識別字串，只接受 `zcu.ftf`，無單位 | 必填 |
| `version` | 格式版本，只接受整數 `2`，無單位 | 必填；v1 不相容，字串 `"2"` 也不接受 |
| `chip` | 物理電路 record，見下一節 | 必填 |
| `drift` | 選填的 `f1`、`coupler`、`f2` 損耗漂移 record，見 [Drift](#drift跨-acquisition-損耗漂移) | 省略或 `null` 關閉 |
| `design` | entry qubit 名稱到完整標稱值的 map | 可省略或填 `{}`，不建立 predictor；不可填 `null` |
| `dc_bias` | 靜態磁通 offset 與具名電源 record | 必填 |
| `drive_lines` | 名稱到 charge/flux drive line 的 map | 可省略或填 `{}`，都停用 drive 控制；不可填 `null` |
| `flux_lines` | 選填的 `f1`、`coupler`、`f2` fast-flux routes | 省略或 `{}` 不宣告 pulsed flux；各迴路可省略或 `null`；頂層不可填 `null` |
| `readout` | `drive`、`resonators`、`adc` 與可選 `mux` | 必填，pulse drive／ADC object 與兩個 resonator 皆必填；mux 段另含 generator、刻度與 receiver list |
| `numerics` | `truncation`、`solver`、`seed` 與 `projection_weight_floor` | 必填 |

`dc_bias.sources` 與 `drive_lines` 的 map key 是非空字串名稱。前者成為 live device 名稱，後者識別微波線，兩類名稱不可重複。`f1_bias`、`coupler_bias`、`f2_bias`、`coil`、`f1_charge`、`f2_charge` 是樣板選用的名稱，不是新增的 YAML 欄位。

下表的接線與校準 map 都必須含 `f1`、`coupler`、`f2`，沒有作用也要明寫零。`drift` 與 `flux_lines` 不受此規則限制，可以只選部分迴路。這三個 key 指受影響的迴路，不是另外三條線。各 map 的單位由外層欄位決定：

| Map 路徑 | 每個迴路的內容 | 必填／省略語意 |
| --- | --- | --- |
| `dc_bias.offset_phi0` | 有限數，Phi/Phi0 | 三個值皆必填 |
| `dc_bias.sources.<name>.flux_per_unit` | 有限 signed Phi0/A 或 Phi0/V | 三個值皆必填 |
| `drive_lines.<name>.charge_drive_ghz_per_gain` | 每個迴路一筆 `{real: ..., imag: ...}`，GHz/gain | charge line 必填三筆 record 與所有分量 |
| `drive_lines.<name>.flux_drive_phi0_per_gain` | 每個迴路一筆 `{real: ..., imag: ...}`，Phi0/gain | flux line 必填三筆 record 與所有分量 |
| `readout.resonators.r1.charge_coefficients_ghz`、`r2` 的同名欄位 | 有限 signed GHz | 每個 resonator 的三個值皆必填 |

## Chip：物理電路與耦合

`chip.f1`、`chip.coupler`、`chip.f2` 都是必填 record。能量以 H/h 的 GHz 表示，不是 angular frequency，也不是 entry 常用的 MHz 頻率欄位。

### F1 與 F2

下表同時適用於 `chip.f1` 與 `chip.f2`。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `ej_ghz` | Josephson energy EJ/h | 有限數，GHz，> 0 | 必填 |
| `ec_ghz` | Charging energy EC/h | 有限數，GHz，> 0 | 必填 |
| `el_ghz` | Inductive energy EL/h | 有限數，GHz，> 0 | 必填 |
| `q_cap` | 電容損耗的 constant Q | 無因次，有限數，> 0 | 省略或 `null` 停用此損耗 |
| `q_ind` | 電感損耗的 constant Q | 無因次，有限數，> 0 | 省略或 `null` 停用此損耗 |
| `xqp` | Quasiparticle fraction；模型使用 gap 3.4e-4 eV | 無因次，有限數，≥ 0 | 省略為 0，停用此機制；不接受 `null` |
| `aphi` | 此迴路獨立的 flux-noise amplitude | Phi0/sqrt(Hz)，有限數，≥ 0 | 省略為 0，停用此 noise；不接受 `null` |

### Coupler

`chip.coupler` 是 fixed-theta SQUID 模型，不套用 fluxonium 的 `q_ind` 或 `xqp`。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `ejmax_ghz` | 最大 Josephson energy，EJ1 + EJ2 | 有限數，GHz，> 0 | 必填 |
| `ec_ghz` | Charging energy EC/h | 有限數，GHz，> 0 | 必填 |
| `asymmetry` | abs(EJ1 − EJ2)/(EJ1 + EJ2) | 無因次，有限數，0 ≤ 值 ≤ 1 | 必填 |
| `ng` | Offset charge，以 Cooper pair 數表示 | 無因次，有限 signed 數 | 省略為 0；不接受 `null` |
| `q_cap` | 電容損耗的 constant Q | 無因次，有限數，> 0 | 省略或 `null` 停用 |
| `resistance_ohm` | Charge-line real impedance，用於耗散 | Ohm，有限數，> 0 | 省略或 `null` 停用 |
| `flux_resistance_ohm` | Flux-line real impedance，用於耗散 | Ohm，有限數，> 0 | 與 `mutual_phi0_per_a` 成對提供數值；兩者皆未設定數值時停用，各自可省略或填 `null` |
| `mutual_phi0_per_a` | 該耗散模型使用的 signed mutual coupling | Phi0/A，有限數，可為 0 | 與 `flux_resistance_ohm` 成對提供，不能只填其中一個 |
| `aphi` | Coupler 獨立的 flux-noise amplitude | Phi0/sqrt(Hz)，有限數，≥ 0 | 省略為 0；不接受 `null` |

這裡的 flux-line loss 只描述耦合到環境的耗散，不會建立可播放 pulse 的控制線。

### 跨電路耦合與溫度

下列欄位直接放在 `chip`。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `g_f1_coupler_ghz` | F1 與 coupler 的 full-charge coupling | 有限 signed GHz | 必填，0 表示無此耦合 |
| `g_f2_coupler_ghz` | F2 與 coupler 的 full-charge coupling | 有限 signed GHz | 必填，0 表示無此耦合 |
| `g_f1_f2_ghz` | F1 與 F2 的 full-charge coupling | 有限 signed GHz | 必填，0 表示無此耦合 |
| `temperature_k` | 共通 bath temperature | 有限數，K，≥ 0 | 必填 |

耦合係數乘 `n_i * n_j` 的完整 charge operators，沒有依工作點的 `n01` 再正規化。填入 transition-level 的 g01 而不換算，會改變模型。

## Drift：跨 acquisition 損耗漂移

`default.yaml` 的頂層 `drift` 範例預設全部註解，不改變既有數值結果或取樣亂數。
要啟用時，先複製為工作副本 `ftf.yaml`，確認每個選取的 `chip.<loop>.<target>` 都大於 0，
再取消該區塊的註解並重啟環境。`q_cap: null` 或 `xqp`／`aphi` 為 0 的停用損耗不能直接選來漂移，載入時會報欄位路徑。
Entry 與 kickstart 範本不保存 `drift`。

| 迴路 record | 可選損耗 | 保持常數的損耗 |
| --- | --- | --- |
| `drift.f1`、`drift.f2` | `q_cap`、`xqp`、`aphi` | `q_ind`，以及未選取的損耗 |
| `drift.coupler` | `q_cap`、`aphi` | 未選取的損耗；`q_ind`、`xqp` 不是 SQUID 欄位，填入會報錯 |

每個選取的損耗填一筆 `{sigma: 0.1, tau_s: 300.0}`，兩欄皆必填。
`sigma` 是 ln(loss) 的穩態標準差，無因次，須為有限非負數。
`tau_s` 是相關時間，單位秒，須為有限正數。上例表示 log 標準差 0.1、相關時間 300 秒，不是 T1 或 T2。
Log-OU 的 log mean 是 `ln(chip 初值)`，不是線性損耗的平均值。

省略 `drift` 或設為 `null` 會關閉漂移。省略某個迴路、某個損耗或將它設為 `null`，只讓該項保持常數。
F1、coupler、F2 各自使用由 root seed 與迴路鍵派生的獨立 log-OU stream，不做共模漂移。
第一次 acquisition 使用 YAML 的 chip 初值。後續在 acquisition begin 依經過的 simulated seconds 更新，
整次 acquisition 的所有 points 與 rounds 共用同一組有效值，藉此改變模型的 T1／T2。
同一 seed 還需要相同的 simulated time 序列，才能重建同一漂移序列。

每個環境共用一個 `SimulationClock`。它使用 monotonic wall seconds 加不遞減 offset。
每個成功 round 補入 `max(0, unscaled physical seconds - elapsed wall seconds)`。
Elapsed wall seconds 包含 snapshot、計算與補等耗時，失敗或取消的 round 不補入差額。
`numerics.time_scale: 0` 只關閉補等，不停止 simulated physical time；acquisition 之間閒置也會推進時間。
重啟環境會建立新 session，從 chip 初值開始，不接續舊漂移。

啟用漂移後，每次 begin 都在 `~/.local/state/zcu-tools/simulation/ftf/<session>/truth.jsonl` 附加三行。
`qubit` 依序為 `f1`、`coupler`、`f2`，記錄 session UUID、simulated seconds、UTC wall time 與有效損耗。
Coupler 的 `q_ind`、`xqp` 為 JSON `null`。關閉漂移不寫真值 log；寫檔錯誤會傳出，並非 warning 後繼續。

用 `ftf(..., acquisition=FTFAcquisitionOptions(truth_log=...))` 更改真值 log 位置，不在 YAML 或 entry 加路徑。
開啟 `numerics.debug_capture` 也能在 manifest 看到當次有效設定，包括凍結的損耗。
真值 log 與 capture 不進一般 Run／GUI／MCP metadata。
見 [acquisition 契約](../../../lib/zcu_tools/simulators/ftf/environment/README.md#acquisition-clock-and-loss-drift)
及 [Debug capture](../../../lib/zcu_tools/simulators/ftf/environment/README.md#debug-capture)。

## Design：設計初猜

`design` 是作者填的設計初猜，不是真值或量測校準結果。不要從 `chip` 或
`dc_bias` 複製或推算初猜。每個 key 使用 entry-template 的 fluxonium qubit 名稱，
樣板為 `Q1`、`Q2`，不是 `f1`、`f2`。每筆須填齊以下欄位，載入不補值。

| 欄位 | 意義與單位 | 合法內容 |
| --- | --- | --- |
| `ej_ghz`、`ec_ghz`、`el_ghz` | 標稱 Josephson、charging、inductive energies，GHz | 有限正值 |
| `flux_unit` | 該 qubit 的 `flux_dev` device 原生單位 | `A` 或 `V`，須與 device 一致 |
| `flux_half` | 零 bias 時半磁通量子對應的 device value，單位同 `flux_unit` | 有限數 |
| `flux_period` | 每個磁通量子的 signed device-value 差，單位同 `flux_unit` | 有限非零數，可為負 |
| `flux_bias` | 加到 device value 的標稱偏移修正，單位同 `flux_unit` | 有限數，無修正也須明填 `0` |

Predictor 使用既有換算
`Phi/Phi0 = (device_value + flux_bias - flux_half) / flux_period + 0.5`。
Design schema 保留以上欄位。Startup 將能量交給 `FluxoniumParams`，其餘換成 predictor v2 的獨立 `flux`。
`offset = 0.5 + (flux_bias - flux_half) / flux_period`，不做 mod 1。
`period` 與 `unit` 以 entry-template 的實際 `flux_dev` 為鍵，不使用佔位名稱。
它以 resources writer 建立 entry 的 `predictors/<qubit>.json`，不覆寫已有檔案。
未知 qubit 或 device 單位不符在 startup 報錯，缺欄位在 `ftf()` 載入時報完整 field path。

省略 `design` 或填空 map 不影響環境組裝。Startup 顯示
「design 未提供，未建立 predictor」，不從真值建立 fallback，也不刪除舊檔。
MCP 透過 `predictor.list_files` 找檔，再用 `predictor.predict` 查初猜。
樣板的 `device_values={"f1_bias": 1.2e-3}` 表示 f1_bias 輸出 1.2 mA，不是 reduced flux。

## DC bias：live 電源與靜態磁通掃描

`dc_bias.offset_phi0` 與 `dc_bias.sources` 都必填。`sources` 是具名電源 map，schema 允許空 map，此時磁通只剩 offset。樣板建立三個 local 電源與共用的 `coil`。每個電源都能影響三個迴路。`coil` 供 MG12 的 global flux 表單掃描。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `offset_phi0.f1`、`.coupler`、`.f2` | 各迴路無電源貢獻時的 reduced-flux offset | Phi/Phi0，有限 signed 數，不限於 [0, 1] | 三個都必填 |
| `sources.<name>.unit` | 建立 device 時固定的輸出單位 | 字串 `A` 或 `V` | 必填，不能使用 mA 或 mV 字串代替 |
| `sources.<name>.limits` | 電源可用範圍，包含兩端 | 該 source unit，有限二元素 `[min, max]`，min < max | 必填 |
| `sources.<name>.initial` | 啟動時套用一次的電源值 | 該 source unit，有限數，必須在 limits 內 | 必填，不是每 round 重設值 |
| `sources.<name>.ramp_step` | Device ramp 的正步幅 | 該 source unit，有限數，> 0 | 必填，不是時間步長或 pulse duration |
| `sources.<name>.flux_per_unit.f1`、`.coupler`、`.f2` | 各迴路對此電源的 signed DC 校準 | unit 為 A 時是 Phi0/A，為 V 時是 Phi0/V；有限數 | 三個都必填，0 表示無作用；不另填校準 unit |

每 round 開始前，環境讀取 live DC snapshot，檢查單位與 limits，並固定該 round 的工作點。每個迴路的磁通為：

```text
loop_flux_phi0 = offset_phi0 + sum(live_source_value * flux_per_unit)
```

例如樣板的 `f1_bias` 是 A 單位。若把它設成 0.001 A，F1 增加 0.1282 Phi0，coupler 增加 0.002 Phi0，F2 減少 0.001 Phi0。其他 source 的貢獻再加上去。`f1_bias` 不是「只作用於 F1」的保證。

樣板電源的 limits 都是 `[-0.02, 0.02]` A，等於 ±20 mA。`ramp_step: 0.000001` A 等於 0.001 mA。一般靜態掃描改的是 live source 值，不必為每個點重寫 `initial`。同一 round 內的快速磁通波形不在這個介面內。

## Drive lines：charge 與小訊號 flux 校準

每一筆 `drive_lines.<name>` 代表一條獨立 generator 線。樣板有 `f1_charge` gen2 與 `f2_charge` gen3，均為 charge。每條線都要有不同名稱與不同 `gen_ch`，且不得占用 readout generator。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `gen_ch` | 綁定的 generator index | 無單位，整數 ≥ 0，整份文件中不得重複綁定 | 每條線必填 |
| `operator` | 選擇驅動算符 | `charge` 或 `flux` | 省略為 `charge`，不接受 null |
| `charge_drive_ghz_per_gain` | 三迴路的複數 charge 校準 map | 每筆含有限 signed `real`、`imag`，GHz/gain | charge line 必填，flux line 不可提供 |
| `flux_drive_phi0_per_gain` | 三迴路的複數 flux 校準 map | 每筆含有限 signed `real`、`imag`，Phi0/gain | flux line 必填，charge line 不可提供 |

校準 map 必含 `f1`、`coupler`、`f2`，不接受位置 list 或 amplitude/phase，也不接受 null。每條線只填所選 operator 的校準欄位，不可同時提供兩個。各迴路的獨立係數照舊表達串擾。

對一個迴路，令 `c = real + i*imag`，程式的 signed gain 為 `g`、complex envelope 為 `w`。驅動項是 `Re[c*g*w*exp(i carrier)] * O`，carrier 含程式的 frequency 與 phase。Charge 的 O 是完整電荷 n，不隱藏 n01 正規化或輸入 RWA 振幅因子。Flux 的 O 是 FTF 現用 Hamiltonian 的 ∂(H/h)/∂f，f = Phi/Phi0，單位 GHz/Phi0。Phi0/gain 係數乘此算符後仍為 GHz/gain。兩種 operator 都保留 `imag` 的符號，Y quadrature 使用負虛部。

Flux operator 在每 round 的 live DC 工作點用解析導數求值，經固定 local basis 與 retained joint basis 投影。Fluxonium 使用固定 oscillator 座標，H/h 的 Josephson 項是 `-EJ*cos(phi+2*pi*f)`，導數為 `2*pi*EJ*sin(phi+2*pi*f)`。非對稱 SQUID 使用 fixed theta，導數為 `pi*EJmax*[sin(pi*f)*cos(theta)+d*cos(pi*f)*sin(theta)]`。它不是單純相位算符，也不能在 asymmetry 非零時省略 SQUID 的 sin(theta) 項。

這是 DC 附近的小訊號線性近似，drive 期間不隨振幅重算 H(Phi(t)) 或 basis。大振幅 fast-flux 不屬於 `DriveLine` 的契約，另以 `flux_lines` 宣告。DC 校準仍由 `dc_bias.sources` 提供。

樣板的兩條 charge line 各對主迴路填 real 0.1、對 coupler 填 real 0.01、對另一 fluxonium 填 0，imag 全為 0，單位 GHz/gain。這些是模擬假設，不是實測校準。把某迴路兩個分量都填 0 才表示不驅動該迴路。Frequency、phase、signed gain 與 waveform 由 program 提供。

## Flux lines：序列內磁通校準與濾波

`flux_lines` 是固定迴路 record，接受 `f1`、`coupler`、`f2`，不是任意線路名稱的 map。
每個迴路最多一條線，省略或填 `null` 表示沒有該線。
省略整段或填 `{}` 不宣告 pulsed flux，頂層 `flux_lines: null` 會報錯。
Flux 線不可與另一 flux loop、任一 `drive_lines`、`readout.drive` 或可選的 `readout.mux` 共用 `gen_ch`。
載入失敗時，錯誤會列出兩端綁定與 channel，例如 `flux_lines.f1.gen_ch: channel 2 is also bound to drive_lines.mw.gen_ch`。
這項限制只檢查 generator 綁定，不要求 `FluxLine.name` 在整份文件中唯一。
未宣告 flux line 時，既有 drive／readout 驗證規則不變。

每條線沿用 single-fluxonium 的 `FluxLine`，欄位如下：

| 欄位 | 意義與單位 | 必填／省略語意 |
| --- | --- | --- |
| `name` | 非空線路名稱 | 必填 |
| `gen_ch` | 非負整數 generator index，無固定上限 | 必填，不可與另一 flux loop、drive line、pulse 或 mux readout 重複 |
| `flux_phi0_per_gain` | 有限 signed Phi0/gain | 必填，0 表示無磁通作用；不接受別名 `phi0_per_gain` |
| `delay_ns` | 有限非負線路延遲，ns | 省略為 0 |
| `tau_ns` | 有限非負 base response time，ns | 省略為 0，表示瞬時響應 |
| `distortion_terms` | 額外指數項的 list，每筆含 `amplitude` 與 `tau_ns` | 省略為空 list |
| `distortion_terms[].amplitude` | 有限 signed 無因次 step-response weight | 每筆必填，各項與總和不限制在 [0, 1] |
| `distortion_terms[].tau_ns` | 有限正衰減時間，ns | 每筆必填，不可為 0 |

延遲後的單位階躍響應為
`1 - (1 - sum(A)) * exp(-t/tau_ns) - sum(A * exp(-t/tau_k))`。
`tau_ns=0` 時，base exponential 在 t≥0 消失。
濾波不承接前一 shot 的記憶，也不從校準值推定增益適用範圍。

目前 FTF 不支援快磁通線的失真。`tau_ns` 留 0，`distortion_terms` 留空，快磁通只用恆幅方波。
載入器仍接受其他值，但結果不可信，而且很慢：

- 沒有微波時，連續變化的前緣不計非絕熱躍遷。從半磁通跳 0.08 Phi0、`tau_ns` 為 2 時，一階微擾估計單一前緣漏掉約 17%（F1）到 21%（F2）的躍遷。
- `3c8917c58` 以 40 ns cosine 升降沿跑 `fastflux/distortion/acc_phase`。表單預設 gain 1.0 因相位積分不收斂而失敗；gain 0.1 在 Colab CPU High-RAM 實測每點約 3.6 秒。

微波播放期間磁通跳變時沒有可用的算法，所以 `fastflux/distortion` 的三個實驗用方波也不能在 FTF 上 Run。
Single fluxonium 能跑失真，但有[速度與前緣誤差的限制](../single_fluxonium/field-guide.md#fast-flux-edge-limits)。
使用者 2026-12-17 裁定，原因是加入失真會讓 FTF 的 Run 太慢。

Program 提供 pulse envelope、gain 與時間，DC snapshot 仍由 `dc_bias` 決定。

標準 preset 啟用 F1/gen1 與 F2/gen4。Entry 範本把 Q1／Q2 的 `wiring.lo_flux_ch` 指向這兩個 generator。Coupler 預設只有 DC source，沒有序列內磁通線。

手寫 program 時指定相符的 generator。既有 entry 不會隨範本更新，請核對 [entry 接線](#generatoradc-與-entry-接線對照)。

連續 waveform 使用 2 ns DAC 格點與線性內插，pulse 端點各自取最近的 2 ns，平手取偶數。
Bath schedule 以每個區間中點相對 snapshot DC 的偏移量量化，間距為 `1e-3 Phi0`，平手取偶數。
小於 `5e-4 Phi0` 的偏移吸回 DC，相鄰相同 level 合併。
濾波尾以各來源、各 pole 的絕對權重總和判斷，低於每迴路 `5e-4 Phi0` 才補 terminal DC，不靠正負抵消提前截尾。
這項量化不會重建 DC 的固定投影，也不把連續 Hamiltonian 限成階梯。

沒有微波時，零 tau、無 distortion 的理想常數 baseband pulse 不附 continuous waveform，階躍走 `t4` 與 sudden 換基底。
濾波、時變 sampled envelope 或非零 flux carrier 會提供 continuous waveform，無微波的 motion rows 走 `adiabatic_map`，有微波的 continuous flux rows 走 `flux_dop853`。
沒有另外的 sudden／adiabatic 開關。
`adiabatic_map` 用各列量化 flux level 的浴計算布居弛豫、相干衰減與轉移，不建模非絕熱躍遷。
Ramp 和濾波尾能促成 reset，但不是固定 park 浴下的停留。固定 park row 走 `t4`，長停留可趨近 park Gibbs 布居。
自行建構 timeline 時保留 ramp-end 邊界，避免 constant hold 與 motion 合成同一 row。

Hamiltonian 支援時變 flux，但只在每 round DC 選定的 retained 子空間內使用 exact flux expansion。
大幅 excursion 必須另查 native、local 與 retained-level 收斂，不能用 density 合法或演化成功代替。
引擎不認證物理 adiabatic 條件，短 ramp 也不是該條件成立的證據。
終端 readout 仍固定使用 snapshot DC 模型，即使 flux tail 尚未回 DC 也不改變。
需要 DC 讀出時，須在 readout 前留足返程 settling。
兩態 reset 的 hold curve 與 sudden 對照見 [reset 範例及限制](../../../lib/zcu_tools/simulators/ftf/environment/README.md#reset-interpretation)，不是正式裝置 fidelity 認證。數值量於切換前的板子，切到 v2 後未重錄。
[固定 DC flux benchmark](../../../docs/discussions/2026-10-28-ftf-fixed-dc-flux-benchmark.md) 的結論為「未認證，僅界限」。
數值量於切換前的板子，切到 v2 後未重錄。
M16 只是最大成功執行尺寸，不是收斂 reference。M24 首點與 M32 reference 在 phase/gauge quadrature 失敗，其餘五個 M24 候選未執行。
這些結果不能認證 excursion 幅度可用區或裝置 reset fidelity。

## Readout：drive → 物理 resonators → ADC

Pulse 路徑由 `readout.drive` 提供 incident field，再由 `readout.adc` 轉成接收樣本。Mux 路徑由 `readout.mux` 提供 incident tones，再由 `readout.mux.adc` 的 receivers 接收。兩條路徑共用 `readout.resonators` 的兩個物理 resonators 與 reciprocal、co-located two-port line，不各建一份腔模型。

設定含 mux 段時，同一個 environment 可先後執行 pulse 與 mux program，不需更換 YAML 或重建環境。一個 program 只能選一種 readout 路徑。同時使用兩個 readout generator 會報錯並指出兩個 generator。ADC windows 必須使用所選路徑的 receivers。

Resonator 的頻率、full-charge coupling 與 linewidth 決定物理響應。ADC 的 gain、phase、offset 與 noise 決定接收模型。把 ADC gain 調大不會改變 resonator photon number、物理 linewidth 或另外設定的 ADC noise PSD。

FTF 在 terminal readout 使用該 DC 工作點的模型與 energy-basis populations。Terminal 起點是每個 point 的 readout generator 上最晚 active block 的起點，不是首個 ADC trigger 的下限。Planner 把觀察窗扣掉接收延遲後與裝置端的 blocks 配對，不移動實際 trigger 或投影時刻。早窗可只讀 offset 與 noise；布局放不下才拒絕。見 [ADR-0094〈ADC plan〉](../../../docs/adr/0094-simulation-readout.md#adc-plan)。

Pulse 模式有 active readout pulse 時，每點恰有一個 terminal pulse，由動態設定的 ADC 在指定頻率解調。Mux 的 tones 共用 terminal 起點與物理線路，不分配給個別 resonator；各 ADC 先依板子的 PFB 頻道選 carriers 再解調。同一 shot index 的 ADC 共用 joint-state 抽樣，各自加 receiver noise。模式限制見 [FTF〈Readout and sampling〉](../../../lib/zcu_tools/simulators/ftf/environment/README.md#readout-and-sampling)。

每次讀出都從真空起算。上一讀的殘場不帶入新讀出的腔場或 I/Q；上一讀結束後到下一讀之間的 MIST 仍可改變布居。續接規則見 [ADR-0094〈Projective chain〉](../../../docs/adr/0094-simulation-readout.md#projective-chain)。
若看到 [ADC 殘場警告](../../../lib/zcu_tools/simulate/adc/README.md#residual-field-between-reads)，延長 `post_delay` 讓腔場衰減。

### Cavity

Readout generator 上的非終端脈衝是腔驅動，必須在 terminal 起點前或恰好於該起點結束。跨越 terminal 起點的脈衝會引發 `ValueError`。腔驅動使用相同的 `input_per_gain` 換算，由 `simulate.adc` 求解線性、能階相依的複數腔場。每個聯合能階 s、resonator r 的光子數是 `n[s,r] = |alpha[s,r]|²`。Stark 能量頻移是 `sum_r chi[s,r] * n[s,r]`，單位 GHz。這裡的 chi 是模型的能階相依腔頻減裸腔頻，不是另外輸入的校準值。能階分支的輸出場差異產生 photon-shot-noise 去相位，包含共用線路的干涉與各腔的 internal loss。這份驅動去相位與殘餘 thermal-photon 去相位分開計算。

FTF 將腔驅動起迄加入演化切分，對每個最終 segment 使用平均 Stark 頻移與平均驅動去相位率。段內不逐時套用瞬時場。脈衝結束後保留 ringdown，不清空腔場。Readout 開始前的 charge/flux drive controls 仍會演化狀態，terminal readout 期間及之後的 drive controls 不納入讀出計算。

FTF 依序推進各 segment 的 density 與腔場。每段開始時，所有能階的條件場都繼承上一段主分支的段末場，再依各自能階演化。第一段從零場開始。主分支取段首 density 中 population 最大的能階，相同時取最低能量。這讓探測段保留 prepared 分支留下的腔場。疊加態只攜帶一個主分支的場是半古典近似。這個逐 segment 平均並繼承主分支場的模型，對疊加態與 finite qubit drive 不描述完整的 qubit 與腔場量子糾纏。

CKP 兩個 preparation 分支的腔中心分裂由 χ/κ 決定。κ ≫ χ 時，兩分支中心趨近。這個趨勢不保證有限探測強度下的擬合中心精度。

以下 CKP 比較的數值量於切換前的板子，切到 v2 後未重錄。
同條件的 CKP 與獨立兩能階 qubit × 兩腔 Fock 截斷 Lindblad 比較仍未通過。保存的掃描使用 1 mK、Φ=(0.44, 0.20, 0.49)Φ0、κ/(2π)=1.1 MHz、|χe−χg|≈0.418869 MHz。脈衝為名義 π 1 µs、prefill 1.5 µs、probe 4 µs，有限探測強度 ΩT=1.049885。掃描包含 25 個腔頻率、51 個 qubit 頻率與 g／e 兩種 preparation，每點 4096 reps、1 round。

以 finite estimator 擬合，Run 的 e−g 腔中心差為 −23.6374 kHz，同條件獨立 Lindblad 基準為 −134.5712 kHz。兩者相差 110.934 kHz，是原定 scaled SE 5.9727 kHz 的 18.57 倍。Fock 截斷與頻率網格的收斂變化均小於 local SE 2.8627 kHz，仍未達到中心差在誤差內一致的驗收條件。此次 Lorentzian 擬合所得的有效 κ 不等於 bare κ，且對 fit window 敏感，不能保證 κ 在 fit error 內與 bare 值一致。

此模型可用於半古典趨勢與量測流程驗證，不應把 finite-drive CKP 的中心精度視為完整 Lindblad 結果或校準依據。目前沒有已證明能保證通過此精度驗收的 χ/κ、驅動強度或脈衝時序數值適用界。

腔場響應採弱色散耦合。頻移與去相位本身不改變能階布居。有 ADC trigger 的讀出另依各態的腔內光子數估計量測誘發態轉移（MIST），並改變該次及後續讀出的起始布居。沒有 trigger 的探測音也計 MIST，不產生投影。在腔音或殘場所在的演化段結束時，轉移布居並降低相干。

若腔驅動的 Stark 頻移讓相鄰能階的能量順序反轉，FTF 保留原有能階順序，不中止 acquire。
兩次讀出之間，首個微波脈衝、磁通離開 DC、首個非零未觸發腔音、下一讀起點，取最早者為續算交界。交界前用固定跳躍率與 MIST 推進布居，不檢查 Stark 反序。交界後只在交給 Evolution 的段檢查。見 [FTF 投影鏈的續算交界](../../../lib/zcu_tools/simulators/ftf/environment/README.md#projective-chain-construction)。
Acquire 結束時，FTF 對每對反轉的能階彙整發出一則 `UserWarning`。警告內容見 [FTF Stark 反序警告](../../../lib/zcu_tools/simulators/ftf/environment/README.md#stark-反序警告)。
沒有出現這項警告，不代表模型在強驅動下仍適用，也不代表截斷或色散近似已通過驗證。

### Pulse drive

`readout.drive` 固定提供 pulse readout，使用 v6 generator／v2 ADC profile。`readout.drive.kind` 已移除，保留此欄位會在載入時報錯。Mux 改用獨立的 `readout.mux` 段，不在 drive 上切換 kind。

`readout.drive` 的兩個欄位都必填。樣板使用 gen0。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `gen_ch` | Pulse readout generator | 無單位，整數 ≥ 0，不可與 mux generator、任一 drive line 或 flux line 重複 | 必填 |
| `input_per_gain` | Program gain 到 incident amplitude 的轉換 | sqrt(photons/ns)/gain，有限 signed 數，可為 0 | 必填，沒有猜測值 |

Carrier、envelope 與 phase 由 program 提供。`input_per_gain` 是物理入射場的刻度，不是 ADC gain。

### Mux drive 與 receivers

`readout.mux` 可省略或設為 `null`，兩者都只關閉 mux，不影響 pulse 路徑。提供 object 時必須填齊下列三個欄位，欄位本身不接受 `null`。Mux 使用固定 mixmux8 generator／PFBv4 ADC profile。這些 profile 只提供離線編譯能力，不代表連接真機，也不提供 clock override。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `gen_ch` | Mux readout generator | 無單位，整數 ≥ 0，不可與 pulse generator、任一 drive line 或 flux line 重複 | Mux 段內必填 |
| `input_per_gain` | 每個 program tone gain 到 incident amplitude 的轉換 | sqrt(photons/ns)/gain，有限 signed 數，可為 0 | Mux 段內必填，不繼承 pulse 刻度 |
| `adc` | 可供 program tones 選用的 receivers | 1 至 8 個 receiver object 的 list，`ro_ch` 不重複且不得占用 pulse ADC | Mux 段內必填，單 receiver 也用 list |

樣板使用 mux gen7、PFB readout 2 與 3，與 pulse gen0／ADC0 同時存在。Program 可選 mux receivers 的子集，輸出順序沿 program tones，不沿 YAML receiver list。各 receiver 的欄位與單位見下方 ADC 段。

### Resonators

`readout.resonators` 必須恰好有 `r1`、`r2` 兩筆 record。下表適用於兩者。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `frequency_ghz` | Bare resonator frequency | 有限數，GHz，> 0 | 必填 |
| `charge_coefficients_ghz.f1`、`.coupler`、`.f2` | Resonator 對三迴路 full charge `n` 的耦合 | 有限 signed GHz，0 表示無該耦合 | 三個都必填，不是 g01，也沒有 bias-dependent n01 重正規化 |
| `kappa_external_mhz` | 與共用 readout line 的 external linewidth | kappa_external/(2*pi)，MHz，有限數，≥ 0 | 必填 |
| `kappa_internal_mhz` | Internal loss linewidth | kappa_internal/(2*pi)，MHz，有限數，≥ 0 | 必填 |
| `mismatch_phase_rad` | 此 resonator 散射項相對直通項的相位 | radians，有限 signed 數 | 省略為 0；不接受 `null` 或非有限值 |
| `thermal_occupation` | 殘餘 thermal photon occupation nth | 無因次，有限數，≥ 0 | 必填；`null` 時，以共通 temperature 與 bare frequency 計算 Bose occupation；明寫 0 才停用此 occupation |

每個 resonator 的 external + internal linewidth 都必須 > 0，且兩個 resonator 至少一個的 external linewidth > 0。轉成 photon decay rate 時使用 `2*pi*kappa_mhz/1000`，單位 1/ns；不要把 angular decay rate 直接填進 MHz 欄位。

`mismatch_phase_rad` 分別控制 r1、r2。微波 IQ 中，散射項乘 `exp(+i*phi)`，符號與 hanger 分析模型一致。零相位保留對稱線形，非零相位可產生不對稱線形。它不旋轉整個訊號，也不改 linewidth、shared-line damping 或量子演化。整體接收相位仍由 ADC 的 `phase_deg` 控制。

### ADC

`readout.adc` 固定是一個 pulse receiver object。`readout.mux.adc` 才是 mux receiver list。以下結構讓兩條路徑同時存在。

```yaml
readout:
  drive: {gen_ch: 0, input_per_gain: 10.0}
  resonators: # Preserve the existing physical r1/r2 values.
    # ...
  adc:
    ro_ch: 0
    gain: 100.0
    noise_psd_adc2_ns: 1.0
  mux:
    gen_ch: 7
    input_per_gain: 10.0
    adc:
      - ro_ch: 2
        gain: 100.0
        noise_psd_adc2_ns: 1.0
      - ro_ch: 3
        gain: 100.0
        noise_psd_adc2_ns: 1.0
```

這是結構示意，不是完整設定。物理 resonators 與 receiver 的延遲等值請保留 [default.yaml](default.yaml) 的設定。Tone 的頻率、gain、phase、播放長度與 ADC window 仍由 program 的 `MuxReadoutCfg` 提供。Raw 與 acquire 結果沿 program tone 的宣告順序排列。

每個 receiver 描述一個接收通道，不描述物理 resonator。下表同時適用於 pulse object 與每筆 mux receiver。

| 欄位 | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `ro_ch` | ADC readout index | 無單位，整數 ≥ 0 | 必填 |
| `gain` | 場到 ADC sample 的轉換 | ADC sample units / sqrt(photons/ns)，有限 signed 數，可為 0 | 必填，不縮放另加的 noise |
| `time_of_flight_ns` | 總讀取線延遲，同時決定波形抵達時間與 electronic-delay phase | ns，有限數，≥ 0 | 省略為 0；不接受 `null`、負數或非有限值 |
| `background` | 固定的頻率相依複數 transmission 背景 | Object；額外的 `extra_ripples`、`roughness`、`band_edges` 各欄位與單位見 [ADC 背景模型](../../../lib/zcu_tools/simulate/adc/README.md#readout-model) | 必填 period 與 pivot，不接受 `null`；零 depth／slope 且無額外項時為平背景 |
| `background.ripple_depth` | 駐波反射振幅 | 無單位，有限數，0 ≤ depth < 1 | 省略為 0 |
| `background.ripple_period_mhz` | 駐波頻率週期 | MHz，有限正數 | 必填 |
| `background.ripple_phase_deg` | 駐波相位 | degree，有限 signed 數 | 省略為 0 |
| `background.slope_db_per_ghz` | 振幅背景斜率 | dB/GHz，有限 signed 數 | 省略為 0 |
| `background.pivot_ghz` | 斜率因子為 1 的絕對頻率 | GHz，有限 signed 數 | 必填 |
| `phase_deg` | 額外的 receiver phase | degree，有限 signed 數 | 省略為 0；不接受 `null` |
| `offset_adc` | 每個 sample 的 I、Q offset | ADC sample units，有限二元素 `[I, Q]` | 省略為 `[0, 0]`；不接受 `null` |
| `noise_psd_adc2_ns` | I、Q 各自的雙邊白雜訊 PSD | ADC²·ns，有限非負數 | 必填；填 `0` 關閉接收雜訊；不接受矩陣 |

`time_of_flight_ns` 把物理輸出延後 τ，包含 lookback 的前導無訊號、ringup、ringdown 與 shaped envelope。它同時產生 `exp(-i*2*pi*f*τ)`，f 使用絕對 carrier frequency。τ = 400 ns 時，額外相位斜率約為 -2.513 rad/MHz。沒有獨立 edelay 旋鈕，也不需要為了此延遲修改 pulse 或 trigger metadata。

ADC 先延後物理場，再解調並取共軛，轉成微波分析的 I+iQ。每個 incident carrier 的線路響應先乘 `background` 的 B(f)，f 為該 carrier 的絕對頻率，再套 gain 與 `phase_deg`。各 carrier 相加後只加入一次 offset，最後加入 noise。前導無訊號區仍有 offset 與 noise。共軛與 receiver phase 只作用於訊號，不改變之後加入的 offset 或 noise。

`background` 的複數漣漪同時改變振幅與相位，斜率項在 `pivot_ghz` 為 1。它不影響腔內場、Stark shift 或 noise PSD。公式見 [ADC 契約](../../../lib/zcu_tools/simulate/adc/README.md)。背景固定，不會隨 round 漂移。

I 和 Q 的接收雜訊獨立，兩者變異數都是 PSD 除以取樣間隔。下式的 `I₂` 是 2×2 單位矩陣。

```text
Cov(sample) = (noise_psd_adc2_ns / dt_ns) × I₂
```

`dt_ns` 是 ADC output sample interval，以 ns 計，由 caller 的板子 YAML 決定。物理模型 YAML 不提供 ADC clock 或 `dt_ns` 欄位。提高 sample rate 會縮短 dt，單樣本白雜訊 variance 因此增加。`gain` 不縮放這份 noise；要改接收雜訊，直接改 PSD，而不是把 `input_per_gain` 或物理 linewidth 當成 noise 旋鈕。

## Numerics：native、local、system 與 solver

`numerics.truncation` 與 `numerics.solver` 都必填。截斷有三層，先在 native basis 建立單元件，再保留各自的 local levels，最後在耦合系統最多保留 `retained_levels` 個態。增加 system 維度不能補回先前已丟棄的 local 或 native states。

### Truncation

`numerics.truncation.f1`、`.coupler`、`.f2` 三筆 record 都必填。

| 路徑，相對於 `numerics.truncation` | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `f1.native_cutoff`、`f2.native_cutoff` | Fluxonium oscillator basis dimension | 無單位，整數 ≥ 2 | 各自必填 |
| `f1.levels`、`f2.levels` | 各 fluxonium 的 local retained dimension | 無單位，整數 ≥ 1，且 ≤ 各自 native_cutoff | 各自必填 |
| `coupler.charge_cutoff` | SQUID charge basis 的 ncut，charge states 為 −ncut 到 +ncut | 無單位，整數 ≥ 1，native dimension 是 2*ncut+1 | 必填，不是直接填 dimension |
| `coupler.levels` | Coupler 的 local retained dimension | 無單位，整數 ≥ 1，且 ≤ 2*charge_cutoff+1 | 必填 |
| `retained_levels` | 耦合系統演化維度的上限 | 無單位，整數 ≥ 1，且 ≤ f1.levels * coupler.levels * f2.levels | 必填 |

樣板是 native dimensions 24、17、24，local levels 各 4，因此 local product 是 64，再保留 24 個 system levels。這只說明維度關係。判斷收斂時，應分別增加 native、local、system 維度，並比較關心的頻率、matrix elements 或量測結果。

`retained_levels` 建立能量最低 M 個本徵態的上限基底。符合條件的 acquire 可以由 [pilot](../../../lib/zcu_tools/simulators/ftf/environment/README.md#dimension-selection) 選擇更小的前綴。排名超過 M 的態不在模擬基底內。CZ 的驅動從 |1,0,1⟩ 打到 |1,1,1⟩，所以 M 至少要等於 |1,1,1⟩ 的能量排名（從 1 起算）。排名超過 M 時模擬不會報錯，但掃不到 chevron。樣板電路的排名在整數磁通附近是 23 到 24，半磁通附近最高 12，中間磁通最高 28。換電路參數或工作點後，用 `JointModel` 的 `parent_vectors` 找出 |1,1,1⟩ 權重最大的本徵態，重算排名。

### Solver 與 seed

| 路徑，相對於 `numerics` | 用途 | 單位與合法範圍 | 必填／省略語意 |
| --- | --- | --- | --- |
| `solver.rtol` | DOP853 relative local error tolerance | 無因次，有限數，> 0 | 必填 |
| `solver.atol` | DOP853 absolute local error tolerance | Solver state 的數值尺度，有限數，> 0 | 必填 |
| `solver.max_step_ns` | 積分最大步長 | ns，有限數，> 0 | 必填 |
| `solver.bath_segment_ns` | 固定 bath 更新區間 | ns，有限數，> 0 | 必填；實際取最近的 2 ns，halfway ties to even，至少一個 2 ns tick |
| `projection_weight_floor` | 有控制的投影間隔，按控制開始時的來源能階布居判定；自由間隔不套門檻 | 無因次，有限數，0 ≤ floor < 1 | 必填；0 在有控制時不略過任何來源態 |
| `seed` | Root RNG seed | 無單位，整數 ≥ 0 | 必填；`null` 在環境啟動時產生一次 root seed，不是每 round 重新產生 |

每點的每次 projective 轉移獨立套用門檻。若來源能階目前的邊際機率低於門檻，FTF 跳過該轉移列的演化，改用 identity 列。
權重留在原能階，不移轉、不丟失，也不重新正規化。填 `0` 時連零權重的列都不因門檻跳過。

FTF 預設走分段引擎的快速算法，不是所有演化都逐步執行 DOP853。這些 solver 欄位控制需要數值積分的路徑，無法代替截斷或物理模型的適用性檢查。調小 tolerance、縮短 step 或 bath segment 之後，仍須比較輸出確認精度。明寫 seed 有助於固定抽樣身份；跨 dependency 或 RNG 版本不保證相同結果。

## Generator、ADC 與 entry 接線對照

所有 channel index 都從 0 開始。共用的 [qick_216_v2.yaml](../profiles/qick_216_v2.yaml) 擁有 generator／ADC 數量、時脈、DDS、firmware channel type 與 memory limits。Caller 以 `program.build_soccfg` 建立板子，再用 required `soccfg=` 交給 `ftf`。Runtime 不從模型接線的最大索引或綁定條數建立板子。

`gen_ch` 與 `ro_ch` 屬於不同索引空間，可以同為 0。每個 generator 只能綁一條 charge、flux 或 readout line。共用線上的兩個元件共用同一個綁定，不是再綁兩次。模型 YAML 擁有這些物理接線與校準，caller 要讓索引與所需型別符合獨立板子 YAML。索引通過模型 schema 不代表任意 pulse 都符合該板子的能力。

樣板使用 pulse gen0／ADC0、f1_charge gen2、f2_charge gen3，以及 mux gen7／PFB readout 2、3。共用板子 YAML 提供 8 個 generator 與 10 個 readout。Gen0–6 為 v6，gen7 為 mixmux8，dyn readout 0、1 與 gen7 共用 wave port，以 `tmux_ch` 區分。PFB readout 2–9 共用一個 ADC，decimation 為 2，所有 readout 使用 tport trigger。F1 與 F2 的快磁通線分別使用 gen1 和 gen4。這是 caller 的範例設定，不是 engine 的固定通道上限。更換接線時也要核對板子 YAML，不能只改模型 YAML。使用未綁定 generator 仍按既有行為拒絕。

[Entry 範本](entry-template.yaml) 的具體對照如下，entry 路徑以 `components` 下的元件為起點。

| 用途 | FTF YAML | Entry 欄位或引用 |
| --- | --- | --- |
| F1 live DC | `dc_bias.sources.f1_bias`，`unit: A` | `Q1.flux_dev: f1_bias`，`Q1.flux.period.f1_bias` |
| Coupler live DC | `dc_bias.sources.coupler_bias`，`unit: A` | `coupler.flux_dev: coupler_bias`，`coupler.flux.period.coupler_bias` |
| F2 live DC | `dc_bias.sources.f2_bias`，`unit: A` | `Q2.flux_dev: f2_bias`，`Q2.flux.period.f2_bias` |
| 共用 live DC | `dc_bias.sources.coil`，`unit: A` | `MG12.flux_dev: coil`，`Q1.flux.period.coil`、`Q2.flux.period.coil` |
| F1 fast flux | `flux_lines.f1.gen_ch: 1` | `Q1.wiring.lo_flux_ch: 1` |
| F2 fast flux | `flux_lines.f2.gen_ch: 4` | `Q2.wiring.lo_flux_ch: 4` |
| F1 charge line | `drive_lines.f1_charge.gen_ch: 2` | `Q1.wiring.ch: 2` |
| F2 charge line | `drive_lines.f2_charge.gen_ch: 3` | `Q2.wiring.ch: 3` |
| Pulse readout drive | `readout.drive.gen_ch: 0` | `R1.wiring.ch: 0`、`R2.wiring.ch: 0` |
| Pulse ADC | `readout.adc.ro_ch: 0` | `R1.wiring.ro_ch: 0`、`R2.wiring.ro_ch: 0` |
| Mux readout drive | `readout.mux.gen_ch: 7` | `MG12.wiring.gen_ch: 7` |
| Mux R1 receiver | `readout.mux.adc[0].ro_ch: 2` | Library 第一個 tone 與 `MG12.wiring.ro_ch[0]` 在範本均為 2，對應 R1 |
| Mux R2 receiver | `readout.mux.adc[1].ro_ch: 3` | Library 第二個 tone 與 `MG12.wiring.ro_ch[1]` 在範本均為 3，對應 R2 |
| Resonator 身分 | `readout.resonators.r1`、`.r2` | `R1`、`R2`；`Q1.resonator: R1`、`Q2.resonator: R2` |

本環境的 entry 範本保留 R1／R2 的 pulse wiring，並在 MG12 填 `gen_ch: 7`、`ro_ch: [2, 3]`。Kickstart 範本不隨這次切板更新。`ro_ch` 列表必須與 resonators 等長、同序。Startup 將 `mux` alias 指向 MG12；`MG12.module.readout` 指向工作點 library 的 mux 模組。此欄位只接受 library key，不接受內嵌設定。

- 一般 mux 表單有 slot 時，保留 [library 模組](entry-library.yaml)的 tones、ADC、generator、mixer 與 timing。修改 MG12 wiring 不會覆寫這個 slot。缺 slot 時，才按 MG12 的 wiring 與 resonator 順序補通道和 tones，tone gain 初值為 0.1。Mixer 由 `$mux.mixer_freq` 提供，缺值留空必填。
- Mux onetone 及其 local／global flux 掃描使用 ring-up 規則。有 slot 時，表單複製 library 模組，以 MG12 與 resonator 順序重建 tones，包含 ADC。它保留 slot 的 generator、mixer 與 ADC 積分長度，並依 κ 調整 timing。缺 slot 時，trigger 候選是 `$mux.time_of_fly + 5/(2π·min κ)`，`ro_length` 為 1.0 µs，`length` 為兩者之和。Group TOF 或任一 κ 缺值時，trigger 和 length 留空。這些初值仍須核對裝置。

`MG12.time_of_fly` 是 mux 飛行時間。R1／R2 的 `time_of_fly` 只供 pulse ADC 路徑使用。Kickstart 的 TOF 保留 null。表單手動修改不會更新 library。Module 的時間欄位使用 µs，receiver 的 YAML 延遲使用 ns。

Entry 範本的 coupler 只有靜態 DC source，沒有預填 `lo_flux_ch`。需要 coupler flux pulse 時，另在 `flux_lines.coupler` 宣告 generator，不從 `coupler.flux_dev` 推導。兩條 charge line 的 coupler 串擾係數仍會作用於模型中的 coupler，與是否宣告獨立 flux pulse channel 分開。

FTF YAML 和 entry 是兩份獨立文件，loader 不自動互改或互相比對。修改 source 名稱、unit、gen_ch 或 ro_ch 時，必須同步修改使用中的 entry 引用與 wiring。

物理模型從 FTF YAML 讀取 circuit energies。Demo point 的 qubit 頻率與 `kappa` 是表單的掃描起點。修改模型或 DC 工作點後，請核對這些欄位；loader 不會重新計算或寫入 entry。

## 採用 v2 與調參順序

1. 保存自己的 `ftf.yaml` 工作副本，再重新複製 [default.yaml](default.yaml)，或手動把 mux generator 改為 7、兩筆 mux receiver 的 `ro_ch` 依序改為 2、3。保留自己的物理參數與校準。V1 文件不能載入，沒有自動轉換或舊 key aliases。`flux_lines` 使用上文的三迴路結構，不沿用其他預覽格式。不要直接覆蓋還沒保存的本機調整。
2. 先核對物理模型、DC source 名稱、A/V 單位、limits 與 offset。用 live DC 值選靜態工作點，只有校準改變時才調 `flux_per_unit`。
3. 對照上表核對 YAML 與 entry 的 source 引用及 channel。既有 `ftf-demo` 須手動把 MG12 wiring 改為 `gen_ch: 7`、`ro_ch: [2, 3]`，並核對 mux library 模組與 tab 輸入。MG12 `mixer_freq: 7135` 不變。也可先備份專案 `result/ftf-demo`，再刪除它，重跑 startup 重建 entry；`Database/ftf-demo` 的量測檔保留不動。環境只建立 live device，entry 不保存 driver；套用新範本不會自動更新既有 entry。
4. 一般量測調整 program 的 frequency、phase、gain 與 waveform。只有重做 drive 或接收校準時，才修改 `charge_drive_ghz_per_gain`、`flux_drive_phi0_per_gain`、`input_per_gain`、ADC gain/noise 等刻度。
5. 分別檢查截斷與 solver 收斂。Schema 驗證只檢查格式、數值與接線限制，不會替你判斷物理適用性或精度。
6. 修改 YAML 或環境後重啟 GUI／重建環境。`load_ftf` 只讀一次，不會 hot reload，也不會覆寫本機 `ftf.yaml` 或既有 entry。
