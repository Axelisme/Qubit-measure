---
date: 2026-12-01
status: active
superseded_by: null
related:
  - 2026-11-16-range-find-writeback-upsert.md
  - 2026-12-01-experiment-figure-titles.md
  - ../adr/0008-cfg-editor-session.md
  - ../adr/0075-agent-interface-layers.md
  - ../../zcu_lab/v2/onetone/range_find/guide.md
  - ../../zcu_lab/recipes/README.md
basis:
  repo: [c355ced8b, e23dd9fbe, 2880e7b72]
  external: none
---

# Range find 改用靜態分析

## 結論

使用者選擇取消 picker，讓 Analyze 直接用操作員設定的固定門檻找谷、畫圖和提出已命名谷的寫回。結果不合預期就調門檻重算，不必再取數。Recipe 在 Run 後直接 Analyze，有命名結果才詢問寫回，並在收尾時保存 Run。

## 找谷與命名分開

舊版把名單長度當成要找的谷數，找不足便降低深度門檻。在 `c355ced8b` 的 301 點合成示範中，白雜訊中只有 6012.3 MHz 一個真谷；名單給 `R1, R2`，卻把 7393.3 MHz 的雜訊配給 R2，接受提案就會新增或覆寫 R2。真谷也可能被寬度、間距或邊界擋住，降低深度門檻無法補救，舊分析也不顯示被擋的原因。

- 保留 picker，即使同意自動配對，操作員仍要按 Done，recipe 也仍要等 agent 用 `tab_interact` 送 `done`，還要維護 picker 專用的測試。只找谷、不寫回，則會把新裝置的 resonator 留給人手動建立，或迫使窄掃 `onetone/freq` 突破不新增元件的邊界。
- 只從低頻往高頻挑谷，低頻多一個假谷就可能讓後續配名全部錯位。使用者改選先按品質選出最多和名單一樣多的候選，再依頻率從低到高配名。空名單只找谷；只配到部分名稱仍回結果，提醒已配的名稱也可能錯位。零候選也算成功。即使名單湊足，仍要報落選，因為可能有假谷遞補。
- 使用者同意試用 SNR ÷ FWHM。單看 SNR 會讓寬波紋排在窄谷前；新排名用於間距衝突和挑選前 N 個。SNR 下限 5、6 在較長的白雜訊試驗仍有誤報，當時選 8，搭配寬度上限 25 MHz、間距下限 1 MHz，不以平滑彌補取樣解析度。

[谷的篩選與排名實作](../../lib/zcu_tools/analysis/dips.py)可查候選、背景和邊界如何計算。[現行門檻與名單初值](../../zcu_lab/v2/onetone/range_find/guide.md#analyze-settings)在操作指南。[ADR-0008 的 upsert 規則](../adr/0008-cfg-editor-session.md#parameter-upsert)不變：只有已命名谷提議 `<name>.freq`，原始 capture 不必已有該元件，由接受的列決定寫回。

## 圖、摘要與 recipe

首版靜態圖有六個系列，超過 [R5](../../zcu_lab/v2/figure-style.md#r5一個-axes-最多-4-條要辨認的序列) 的限制。使用者要求弱化沒選中的點，不在圖上標門檻或可能有谷的邊界。圖保留量測曲線及已命名谷的紅星，名稱和頻率放在星號下，相鄰標籤錯開高度。三色落選點、在圖下另列明細或分開標未命名與落選，都增加圖上要辨認的資訊。其餘谷只用小黑叉，也不叫 Candidates 或 Rejected，因為同一記號涵蓋通過和未通過門檻的谷。

使用者也問落選項會不會塞滿 agent 上下文。摘要才分已命名、未命名和落選，指出第一個未過的門檻及可能有谷的掃描端。落選每類最多三筆，未命名最多十筆並報省略數；GUI 存檔摘要、MCP 和 recipe 都用這個上限。

Recipe 首版攔截 `operation_failed` 並給完成報告。但掃描未完、畫圖或分析出錯都可能收到同一個 RPC reason，不能當成正常結果。使用者選擇讓例外交給框架，回 failed 及失敗原因，Save 仍在 `finally` 嘗試保存已取得的 Run。只有子層取消且沒有分析結果時，才回 `analysis_failure`、`summary` 為 null。[Recipe 原始碼](../../zcu_lab/recipes/onetone_range_find.py)有目前的取消與收尾接線。這次去掉的是 range find 的互動，不是 [ADR-0075 的互動分析入口](../adr/0075-agent-interface-layers.md#agent-介入點)。

## 依據與限制

- `c355ced8b` 白雜訊試驗使用 σ = 0.01、掃寬 2000 MHz，各點數跑 50 個 seeds 取平均。301／1001／3001 點的平均假谷數，門檻 5 是 0.78／3.88／13.42，門檻 6 是 0.06／0.54／2.50，門檻 8 是 0／0／0.02。實機有漂移與駐波，不以此當實機誤報率。
- `e23dd9fbe` 的一次模擬用 [six_fluxonium 環境](../../zcu_lab/simulation_envs/six_fluxonium/README.md) 預設 YAML、QICK 216 v2，gen0／ADC0、gain 0.05、pulse 2 µs、ADC 0.9 µs、trigger 1 µs、relax 1 µs；掃 6900–7600 MHz、300 點，64 reps × 1 round，root seed 123，名單 R1 至 R6。用上述三個門檻得到九個候選，對同批重排，沒有重跑間距篩選。SNR ÷ FWHM 讓 7401.000687 MHz 的窄谷（SNR 12.989、FWHM 2.383 MHz）取代 6967.892613 MHz 的寬波紋（14.561、24.538 MHz）。六組配名都在裸腔中心一個掃描步距 2.341 MHz 內。

原始試驗和草圖未入庫。取消 picker 後不能手加谷或拖名到非候選谷。調門檻可以重算，補邊界或加密步距則要重掃。頻率順序不能證明元件身分，拼錯名字也可能多建元件。

## 後記

落地審查發現，若把所有未過門檻的局部極小值都畫出來，雜訊造成的凹陷也會被標出。改為只畫摘要所列的落選谷；未命名但通過門檻的候選仍全部畫出。見[現行圖例、摘要與落選上限](../../zcu_lab/v2/onetone/range_find/guide.md#read-the-figures)。
