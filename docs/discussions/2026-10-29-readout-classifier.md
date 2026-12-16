---
date: 2026-10-29
status: active
superseded_by: null
related:
  - lib/zcu_tools/cfg_model/module.py
  - lib/zcu_tools/program/acquisition.py
  - zcu_lab/v2/singleshot/ge/gui.py
  - zcu_lab/v2/mux/singleshot_ge/gui.py
  - docs/adr/0074-flat-readout-module.md
  - docs/discussions/2026-10-29-heralding-post-selection.md
basis:
  - "repo@c30bf2bbd"
  - "事實調查為未入庫的工作檔（2026-10-29），結論與必要事實寫在正文"
---

# Singleshot 分類校準隨 readout 保存

## 結論

使用者 2026-10-29 選擇把分類校準放進 library 的 readout module，單 tone 和 mux 的各 tone 各自可不填。Readout 本身不使用 classifier；作者明確把規格交給 acquisition，不讓 `acquire` 讀 program 的登記表找校準。舊 point 的 `readout_cal` 不搬，重跑 Singleshot GE。現行保存與重校準規則見 [ADR-0074〈Classifier 隨 Readout 保存〉](../adr/0074-flat-readout-module.md#classifier-隨-readout-保存)，現行取數分工見 [ADR-0093〈Shot sums 與 heralding〉](../adr/0093-acquisition-reduction-and-masks.md#shot-sums-與-heralding)。

## 問題

當時約 15 個表單各用 `Expr("$qubit.ext.readout_cal.g_center")` 一類表達式，把 point 校準注入自己的 cfg，再以 `g_center`、`e_center`、`ge_radius` 交給 `SingleShotMixin.acquire`。單 qubit 和 mux 的 GE 寫回都寫 `readout_cal`。同一組純量套所有 ADC，無法表示 mux 每個 tone 的校準；雙 qubit 序列另用 `GECenters`。使用者提議把 center、radius、confusion matrix 等和對應 readout 綁在一起，讓實驗不必繞過自己的 cfg。

## 考慮過的選項與比較

**校準放哪。** 使用者選擇由 library 的 readout module 持有，讓校準與讀出設定一起隨 point 搬動。不選 point 參數加 library 表達式引用：設定與校準仍分開，且要先確認 library 的表達式能力。舊值不再讀寫，不寫一次性遷移；GE 重跑只要幾分鐘。使用者同意先做 classifier，後接 [heralding](2026-10-29-heralding-post-selection.md)。

**誰交給 acquisition。** 作者直接從 cfg 拿欄位雖然顯式，mux 的 tone 對應和讀出索引卻容易手寫錯。讓 `acquire` 自動掃描 module 最省呼叫端的事，但 module cfg 會默默改變結果，不符框架不靠隱含慣例的原則。使用者傾向第三案：當時由唯一知道 tone 和發射順序的 readout module 提供工具算出型別化規格，作者明確傳入。當時提案以 `prog.acquire(soc, herald=mux.herald_reads(prog))` 示意，不是今日 API；[Program〈Readout configuration〉](../../lib/zcu_tools/program/v2/modules/README.md#readout-configuration)記現行 `shot_sums` 與 tone 位置。

**當時的欄位與寫回。** `PulseReadout` 和每個 `MuxReadoutTone` 都加可選 `classifier`，初值 None，放表單 Advanced。Circle 填 g/e 中心和半徑，linear 填角度與門檻，兩者都可帶 confusion matrix。座標是積分 ADC 值除以讀出長度，不扣 offset。當時持久化白名單拒絕 Python `complex`。使用者在 tag dict、字串、兩個 float 中選擇沿用 point 的 YAML 複數格式 `{__complex__: [re, im]}`。

GE 單 qubit 和 mux 都保留兩段寫回，不改成只在 Post 寫。Primary 寫只有 g/e 中心的 classifier，Post 再寫完整 classifier；當時預期 Post 重寫全部欄位就足以不分套用順序。當時 fidelity 與 sigma 沒有讀取者，所以不存。這次未產生 linear 的寫回，但能手填使用。Mux 多 tone 合成一項 module writeback，草稿不能逐 tone 選取。

**設定變了是否失效。** 可在寫回設定時清掉 classifier，也可保存校準時的設定、取用時比對。Advisor 建議比對，使用者認為需求不確定，裁定兩種都先不做，待有需求再議。

## 當時的相容性

寫有 classifier 的 library 給舊版讀時，舊版會因 `extra="forbid"` 判為壞條目。這一版依靠使用者保持程式和資料版本一致。

## 後記：寫回順序

當時對順序的預期不是現行保證。[完整 module 提案的 Apply 順序](../../lib/zcu_tools/gui/app/measure/writeback/README.md#complete-module-proposals)說明何時先 Primary 再 Post，以及分開提交時哪份取代哪份。12-05 的 [module metadata 討論](2026-12-05-module-metadata.md)也另採用 GE assignment fidelity 的寫回，不再沿用當初不存 fidelity 的取捨。
