---
date: 2026-10-17
status: active
superseded_by: null
related:
  - docs/adr/0065-cfg-editing.md
  - lib/zcu_tools/gui/app/measure/remote/README.md#草稿讀寫
  - docs/adr/0073-measure-form-derivation.md
  - docs/discussions/2026-10-13-measure-form-redesign.md
  - zcu_lab/v2/gui-contracts.md
  - zcu_lab/v2/support/measure/README.md
basis:
  - "repo@4b5385843：Measure Form UX 與校準初值政策落地"
  - "repo@72fd2f458：sweep 欄位 range／center 與 expts／step 切換落地"
  - "repo@6848f3217：撰寫時的 main HEAD"
---

# Measure Form 的校準初值與 sweep 模式切換

## 結論

當時開 Form 就把校準初值算成數字。缺校準填公允值，已存但無效就留空，alias 或 library 故障照原錯誤報出。使用者以可預測和一致為先，同一公式在各處照用，不為避免後續報錯而偷偷修數字。Sweep 的座標和採樣模式放在共用 Form 輸入，不只在 Qt 裡切換。[Form adapter 的 Sweep 表示](../../lib/zcu_tools/gui/form_adapter/README.md#sweep-表示)記現行換算；[共用初值的 lab README](../../zcu_lab/v2/support/measure/README.md)記現行 T1 與 Rabi 的選源和公式。

使用者 2026-12-29 改定 Sweep 只用 select 切換，算得出的欄位都換算，算不出的留空。這取代下文的「換算全成或全不動」和右鍵換算命令。見 [ADR-0079〈共用 inline 政策〉](../adr/0079-form-field-transitions.md#共用-inline-政策)。

## 為什麼分開缺值、無效值和故障

此前有些初值由操作員手填，有些按實驗各自的慣例，沒有一致處理缺值、無效值和故障。使用者先比較 T1 缺值時留空或給公允值（舉例 100 µs），最後取 30 µs，讓初次操作不必先補值。若 T1 存在卻不合法，sweep stop 留空，不用公允值蓋掉來源問題。實驗宣告的 `Range` 端點容許 `None` 表示未填，不另造 sentinel。GUI 的 `LinRange` 和硬體 `SweepCfg` 照收有限數字，留空擋在提交前。使用者也選擇在開 Form 時填數字，不把引用校準的長 expression 留在輸入欄。

| 當時的例子 | 選擇及理由 |
| --- | --- |
| 弛豫等待 | 用 5 × T1；JPA SNR 用 1 × T1。 |
| [Lookback](../../zcu_lab/v2/measure-authoring.md#lookback-與-onetone-採樣) | 無飛行時間時用 `trig_offset` 0 µs、`ro_length` 1.5 µs。有有限且非負的飛行時間就減 0.1 µs 作 `trig_offset`；負結果也照填，交後續驗證，不 clamp。 |
| Probe | 取 1 µs，不讀 x180，因為 probe 通常比 x180 長很多。 |
| Amplitude Rabi | Gain 掃 −0.3～1.0。長度取 1.5 × x180 長度 × x180 gain，讓掃 gain 的 pulse 面積相近；無 x180 才取 1 µs。 |
| Length Rabi | Singleshot 原用 qub_probe，twotone 用 x180；改成一致優先 x180，掃描上限是其長度的 4 倍，缺長度用 1 µs。 |

`pi_len` 和 `pi_gain` 是局部名稱，讀的是 `$qubit.module.x180` 的 `waveform.length` 和 `gain`。當時的 Amplitude Rabi 要求長度有限且為正，gain 有限且在 (0, 1]；負 gain 不取絕對值。x180 存在但缺長度或 gain 時不套 1 µs，長度留空。NaN 或 Inf gain 使 gain 與長度都留空，JSON 無法表示。Arb x180 保留原形：改成 const 會改變物理意義，讀 asset 則超出初值責任。當時沒有可編輯的 arb 長度欄位。

若 x180 的 waveform 是 library 引用，原本複製 pulse 後不能覆寫其長度。當時擴充 Form adapter 的 `Slot(copy=True).set`，只複製路徑上要改的子 Spec，library 不變，也不用 Rabi 自己拼 cfg。使用者同意放寬當時 GUI 契約「數值只寫各自 `form.py`」：已定案且確實供多個 Form 用的初值集中在具名 domain helper，單一實驗的取值仍留在自己的表單。

## 為什麼把 sweep 模式存進 Form

原表單只接受 start／stop／點數。使用者要能直接用校準頻率當中心或指定步長，不再手算。只在 Qt 做切換會讓 MCP 看見不同欄位，也存不了 center 的 `$qubit.freq`。因此把 Range／Center 和 Expts／Step 存進共用輸入，GUI、MCP 和 tab 還原看到同一個模式，硬體 cfg 和資料檔格式不改。

- 步長除不盡時保留步長，取 `floor(|span| / |step|) + 1` 點並重算端點，不拒絕常見輸入。
- Span 保留方向，10→4 是 center 7、span −6。換算全成或全不動，參與換算的 expression 成為數字。當時數值欄的右鍵命令承擔換算，普通分支選擇仍取目標初值（Git `72fd2f458`）。
- 高階 recipe 和 `RecipeTab.set_sweep` 仍一次寫起點、終點和點數，重設為 Range + Expts。呼叫端不必知道當下模式，但會覆寫 GUI 的 center 模式和 expression；低階編輯須先讀欄位 description。當時遠端用通用 `tab.run_cfg_command`，不新增高階 MCP 工具或 sweep 專用 RPC，也不讓 `edit_cfg` 混入 command 增加批次語意。

這次包含 2026-10-16～17 的 advisor 代裁和使用者審閱。使用者接受上述取捨並要求略過 GUI 走查，直接落地封存。原問答未入庫。

## 後續改動

使用者 2026-11-02 改定可表達原式的欄位保留合法的 expression 初值，讓操作者能看見公式。見 [ADR-0079〈原始草稿、求值與失敗〉](../adr/0079-form-field-transitions.md#原始草稿求值與失敗)。同日實作（Git `87e7315d3`）也恢復用各實驗的 x180 gain 倍率推導 Amplitude Rabi 終點，並加固定上限，不再一律取 1.0。本文沒有記倍率的另行裁定。

## 留下的問題

若 recipe 需要只改數字而保留模式，另開設計。當時 `to_inline` 專用入口還未搬到通用 command RPC；arb 可否調長度屬於 arb 的能力與 UI 設計，未在本題處理。
