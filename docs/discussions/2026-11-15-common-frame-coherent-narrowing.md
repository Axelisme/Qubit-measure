---
date: 2026-11-15
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-11-14-common-frame-step-pricing.md
  - docs/discussions/2026-11-14-sampled-multitone-interim.md
  - docs/discussions/2026-11-16-constant-multitone-guard-diagnostic.md
basis:
  - "repo base@22ca5b0a05e647aa2bcc59aeb3de6a11402c5233"
  - "candidate@595716dba882be0a9277020e3066f84fcd8b4a4a"
---

# `common_frame` 收窄 coherent 門檻

## 結論

使用者 2026-11-15 選擇把既有 coherent 上限從 `0.03` 收到 `0.0018`，保留 bath 上限 `0.01`，不加指標。裁決也包括接受多拒絕五個合成格、讓既有價格挑其他合格 family 而不強制 `dop853`，並把精度矩陣的舊 strict xfail 換成新門檻內側的案例。

11-17 審查發現「取樣包絡的行為不變」和單一門檻矛盾。Designer 依使用者授權代裁，兩 tone 取樣列也用收窄後的門檻；只修驗收文字與 README，沒有再改程式。這不是另一次使用者裁定。

## 考慮過的選項與比較

常數雙 tone 約化格點的驗收線是完整 density 誤差 `2e-3`。舊 guard 放行三個超標格：`A_x3.5_T1600` 為 `7.30e-3`，`F_K6_g0.05_s0.5` 為 `2.28e-3`，`F_K6_g0.05_s2.0` 為 `2.15e-3`。舊精度矩陣另有 `8.066669e-3` 的邊緣案例，以 strict xfail 記錄。當時依 11-14 的先例，已知不準且未有及時修法就先收窄，不為速度保留這些放行。後來的 [ADR-0096〈先求效率，正確性事後補〉](../adr/0096-simulation-validation.md#先求效率正確性事後補) 仍列這項 guard 例外，不把它當每次優化的全域精度前置驗收。當時 `22ca5b0a0` 的 ADR-0078 要求 guard 在整個參數空間不放行超標結果；這次有限格點不能證明已達成。不確定時從嚴，只對有紀錄的瓶頸優化速度。

既有兩個上限無法同時排除失敗格並留下 19 個合格格。只收 coherent 多拒五格，只收 bath 多拒 17 格。保留的 14 格中，最大的 coherent 是 `0.001469411`，歷史誤差最大 `8.234e-4`；最近超標格的 coherent 是 `0.002623604`。選在兩者之間偏下的 `0.0018`，相對前者多 22.5%，相對後者低 31.4%。替換案例的 coherent 是 `0.0017999982`。

多拒的五格為 `A_x3.5_T400`、`B_f0.25_g0.038_T1000`、`B_f0.25_g0.038_T250`、`B_f0.45_eps0.029_T400`、`C_g0.1_T512`。當時兩格原本預設走 `common_frame`、三格走 `multitone_rwa`。逐格計時的範圍為 `dop853` 約 0.471–2.978 秒、`common_frame` 約 0.011–0.505 秒，不是正式成對 benchmark；也沒有記錄指出這些合成格是瓶頸。本文的 repo 基準為 `22ca5b0a0`，提案版本為 `595716dba`；格點與計時出自未入庫調查，本文沒有記精確的測試 checkout 與每格重複次數。

收窄方案只改既有門檻與診斷文字，門檻可還原。另加被省略項指標只可用 26 格校準，分隔間隙約 28%，須另量獨立參考，只換回合成格的速度。直接補高階項成本未知，也沒有證據顯示同一修法能同時修好 A 型和 F 型。完全禁用常數雙 tone 會失去 O1 白名單 24／24 正確時的備援。超標格也不必一律走 `dop853`：當時列作 `F_K6_s0.5` 的案例，其 secular 指標 `1.39e-4` 低於 [`multitone_rwa` 的常數雙 tone secular 門檻](2026-11-16-constant-multitone-guard-diagnostic.md) 的門檻，仍可能走 `multitone_rwa`。本文沒有記該列最後的選路，也未保存完整格表供逐格重算。

## 查詢與取樣列

當時只能看到放行或拒絕，不能讀數值或交界，因此先補公開的 `common_frame_diagnostic`，用 `CommonFrameDiagnostic` 顯示兩個指標、五個分項、門檻和第一個拒收原因。沿用 [single-tone 的診斷取捨](2026-11-14-single-tone-rwa-kick.md)：沒算到的比較回 `RWAUncomputed`，不能當成零。查詢只建一次暫時係數、評估放行，不演化 density、不選 family、不保留準備結果。拒收的先後與欄位見 [Evolution README〈Common frame guard diagnostics〉](../../lib/zcu_tools/simulate/evolution/README.md#common-frame-guard-diagnostics)。新邊緣案例與參考解入口見 [Evolution README〈Kernel summary〉表後的 common_frame 邊緣驗收](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)。`595716dba` 當時已有固定 `families=("common_frame",)` 的 `Engine.evolve` 拒收測試，會拋 `NoValidKernel`，因此沒有另為舊邊緣案例寫測試。現行 checked 查詢與演化不一定同樣拒收，見 [ADR-0078〈前置條件、guard 與數值失敗〉](../adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)。

[當時取樣列的過渡方案與備援理由](2026-11-14-sampled-multitone-interim.md) 當時仍讓 `common_frame` 當候選，`cheap_sampled_nearby` 也仍走它。沒有沿用 `0.03` 的取樣特例：舊取樣 fixture 只驗到 `0.015`，比標準寬 7.5 倍，不能證明適用；本文沒有記是哪個 fixture。按 domain 分開門檻也等於再加一項比較。新門檻也只在常數格校準，不能宣稱門檻內的取樣列都達標。這次沒有改[由 dispatch 定價](2026-11-14-common-frame-step-pricing.md)的分工。

收窄之後的變慢當時未量。成對 benchmark 及超過 10% 的退化清單延到下一個效能工作；若證實是收窄造成，才再考慮新增指標。
