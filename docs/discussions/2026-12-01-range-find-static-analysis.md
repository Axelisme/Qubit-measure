---
date: 2026-12-01
status: active
superseded_by: null
related:
  - 2026-11-16-range-find-writeback-upsert.md
  - ../adr/0008-cfg-editor-session.md
  - ../adr/0075-agent-interface-layers.md
  - ../../zcu_lab/v2/onetone/range_find/guide.md
  - ../../zcu_lab/recipes/README.md
basis:
  repo: [c355ced8b, e23dd9fbe]
  external: none
---

# Range find 改用靜態分析

## 結論

使用者選 A：「A，1我想與你討論，打磨一下。 2b，按順序賦值吧，多的就不命名。」
後續確認整合方案：「1a，計劃確認。」

Analyze 改用操作員設定的三個門檻。按 Analyze 直接出圖、摘要與寫回列，結果不合預期就調參數重算，不必重掃。
名稱只配給通過門檻的候選，空名單則只找谷。Recipe 在 Run 後直接 Analyze，有已命名谷才詢問寫回，最後保存。
[Range find guide](../../zcu_lab/v2/onetone/range_find/guide.md) 記操作與判讀；[ADR-0008](../adr/0008-cfg-editor-session.md#parameter-upsert) 仍擁有寫回規則。

## 問題

原本名稱數同時決定要找幾個谷。自動門檻為了湊數會降低深度門檻，真谷不足時可能把雜訊配給一個名稱。
在 `c355ced8b` 的合成示範，301 點頻譜含單一真谷 6012.3 MHz 與白雜訊。
給名單 `R1, R2` 時，舊分析把 7393.3 MHz 的雜訊命名為 R2。若接受這列，寫回會建立或覆寫 R2。
如果真谷被寬度、間距或邊界擋住，降低深度門檻也找不回來。舊分析不顯示這些原因。
即使接受所有自動配對，操作員仍要在 picker 按 Done；recipe 也得等 agent 用 `tab_interact` 送 `done`。

## 考慮過的選項與比較

- A 移除 picker，保留名單與寫回。B 只找谷，不替新裝置建立 resonator。C 保留 picker，只改善操作。
- X 把名稱數當作命名上限。先對通過門檻的候選排序，取前 N 個，再依頻率由低到高配給 N 個名稱。
  Y 直接從最低頻開始給通過門檻的谷配名。使用者問「2X好了，比較智能？」，討論固定門檻、空名單與落選報告後答「好像不錯，採用建議。」
- 固定門檻把找谷和名稱數拆開。操作員選 Min SNR、Max FWHM 與 Min separation；分析報第一個沒過的門檻及可能有谷的掃描端。
  只有一部分名稱配到谷時仍回結果，並提醒前面的名稱也可能錯位。一個谷都沒通過也算成功，仍能讀圖和落選原因。
- 排名比較了只看 SNR 與看 SNR ÷ FWHM。後者在間距衝突與挑選前 N 個時偏向窄谷。使用者說「1b，其實這規則我不知道是誰決定的，但可以試試看效果。」
- 使用者問「1rejected有沒有可能會太多？塞爆agent上下文？」摘要因此分開列已命名、未命名與落選者。落選每種門檻最多三筆。
  未命名候選最多回十筆，另報省略數。這個上限同時套用於 GUI 存檔摘要、MCP 分析與 recipe，圖仍畫出全部未命名候選。

先例立場：

- 遵循[寫回 upsert 裁決](2026-11-16-range-find-writeback-upsert.md)。每個已命名谷仍提議 `<name>.freq`，不要求 capture 已有該元件。仍由接受的列決定要寫哪些值；`onetone/freq` 不新增元件。
- 遵循 [ADR-0075〈Agent 介入點〉](../adr/0075-agent-interface-layers.md#agent-介入點)。等待 Analyze 不是問答，有需要採用的列才請 agent 選。此處刪除的是 range find picker，不是其他實驗的互動能力。

## 被否決的選項與理由

- B 使新裝置的 resonator 回到手動建立，或迫使窄掃突破不新增元件的邊界。C 繼續保留 picker 與專屬測試，也沒有移除每次都要確認的步驟。
- Y 遇到低頻多出一個假谷，後面的名稱都會往前錯配。保留自動門檻也不行，因為它以補滿數量為目標，無法說明哪個門檻擋下了真谷。
  即使數量湊足，也可能是真谷落選、假谷遞補，所以落選清單不等候選不足才顯示。
- 以 5 或 6 作預設 SNR 下限，在長頻譜的白雜訊試驗仍有誤報。最後選 8，寬度上限 25 MHz、間距下限 1 MHz，不用平滑去補取樣解析度。
  模擬比較也顯示，只看 SNR 會讓寬波紋擠掉窄谷。

## 留下的問題

去掉 picker 就不能手加一個點或把名稱拖到非候選谷。可以調門檻重算；需要更細的步距或補邊界則重新掃描。
頻率順序只提供暫定配對，不能確認物理身分。拼錯名稱仍可能多建元件，採用前要核對列名與頻率。

## 依據

`c355ced8b` 的誤報試驗以 σ = 0.01 的白雜訊掃 2000 MHz。下表是每個點數跑 50 個 seeds 的平均誤報谷數。
這不是實機誤報率；實機頻譜還有漂移與駐波。

| 掃描點數 | factor 5 | factor 6 | factor 8 |
| ---: | ---: | ---: | ---: |
| 301 | 0.78 | 0.06 | 0 |
| 1001 | 3.88 | 0.54 | 0 |
| 3001 | 13.42 | 2.50 | 0.02 |

`e23dd9fbe` 的單次模擬使用 [six_fluxonium](../../zcu_lab/simulation_envs/six_fluxonium/README.md) 預設 YAML
與 QICK 216 v2 profile。設定 gen0／ADC0、gain 0.05、pulse 2 µs、ADC 0.9 µs、trigger 1 µs、relax 1 µs。
掃 6900–7600 MHz、300 點、64 reps × 1 round，root seed 123，名單 R1 至 R6。
以相同的 Min SNR 8、Max FWHM 25 MHz、Min separation 1 MHz 得到九個通過候選，再對同一批候選重排。
沒有重跑間距篩選。

| 名次 | SNR 排名，MHz | SNR ÷ FWHM 排名，MHz |
| ---: | ---: | ---: |
| 1 | 7000.668359 | 7000.668359 |
| 2 | 7300.332324 | 7300.332324 |
| 3 | 7098.995598 | 7401.000687 |
| 4 | 7499.327926 | 7199.663961 |
| 5 | 6967.892613 | 7499.327926 |
| 6 | 7199.663961 | 7098.995598 |

只看 SNR 時，6967.892613 MHz 的寬波紋進入前六，SNR 14.561，FWHM 24.538 MHz。
改用 SNR ÷ FWHM 後，7401.000687 MHz 的窄谷取代它，SNR 12.989，FWHM 2.383 MHz。
R1 至 R6 的配對都在各裸腔中心一個掃描步距 2.341 MHz 之內。
合成試驗與模擬比較的原始工作檔未入庫。
