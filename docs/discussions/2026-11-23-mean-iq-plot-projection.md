---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#平均-iq-的投影慣例
  - ../../zcu_lab/v2/figure-style.md#r12y-軸畫物理-observable
basis:
  repo: c15a15706e064009c9f620be92ac6f2948fe6806
  external: []
---

# 平均 IQ 的投影按同類實驗保持一致

## 結論

使用者 2026-11-23 選擇讓同類圖沿用同一種 IQ 轉換，有獨特理由才例外。當時先改 mux Ramsey、Echo 和 [`mux/twotone_flux_global`](../../zcu_lab/v2/mux/twotone_flux_global/core.py)、[`mux/twotone_flux_local`](../../zcu_lab/v2/mux/twotone_flux_local/core.py) 的圖，不改取數、擬合或存檔（Git `437b52881`）。[ADR-0092〈平均 IQ 的投影慣例〉](../adr/0092-experiment-figure-presentation.md#平均-iq-的投影慣例)記現行一維、二維和例外規則。

## 為什麼不只改軸標

Mux Ramsey 擬合失敗時畫平均 IQ 的幅值，卻照用成功圖的實部投影軸標，Live 也畫幅值；mux Echo 的 Live 和失敗圖也從幅值改成主軸投影。IQ 沿等幅圓弧擺動時，可能有明顯條紋，幅值卻不變；相位或固定 I、Q 也可能對變化方向不敏感。只修標籤能讓文字和曲線相符，不能把被抹掉的條紋找回來。因此讓 Live 和失敗圖沿用成功擬合及[單 qubit Ramsey](../../zcu_lab/v2/twotone/time_domain/t2ramsey/core.py)使用的主軸投影，不用重做擬合。

二維 flux／頻率圖不強找一個所有 bias 都能用的方向。當時約定的是轉換方式，不是讓不同圖或更新共用同一組投影係數。兩個 mux 掃描比照[單 qubit two-tone flux scan](../../zcu_lab/v2/twotone/flux_dep/core.py)，各 bias 扣複數背景後取幅值；原來的選線已用 phase-aware 背景。

也不一律套主軸投影。若相位本身是待測量，改畫投影會換掉要看的物理量。同類實驗若仍固定畫某分量，要先查是不是有意做診斷再決定是否改。原問答未入庫。
