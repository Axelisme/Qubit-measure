---
date: 2026-10-18
status: active
superseded_by: null
related:
  - lib/zcu_tools/simulate/adc/README.md
  - lib/zcu_tools/simulators/ftf/environment/README.md#readout-and-sampling
  - docs/adr/draft/simulation-environments.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@b0cb487f3：discrete-sum study 可取得的 baseline；prototype 未進入 repo 歷史"
---

# Flat readout 直接求 ADC 樣本和

## 結論

當時的 flat integrated readout 改用指數的等比級數直接求 ADC 離散樣本和，不再先建立整列場樣本再加總。不支援的 content 各自沿用原 field route，不連帶使整批回退。演化 population 和 ADC 逐樣本 trace 的契約不變。正式實作把 readout backend 從 v5 升到 v6，明確拒絕 v5 replay，當時的私有 replay 要求 backend identity 完全相同。後來改以 [debug capture 取代環境 replay](2026-11-18-remove-private-replay.md#結論)。

## 為什麼要省場樣本

S2 是 2001 點讀出頻率掃描。早期 warm acquire 重掃為 0.574 秒，readout 約占 CPU 的 86%。另一次加計時探針的診斷為 0.737 秒，responses 用 0.583 CPU 秒。不能拿加了探針的診斷 wall 當配對分母；本文沒有記這兩次的確切量測 commit。

舊 flat field 路徑已共用與頻率無關的 Schur bases 及投影後的相對格點，並非每個 carrier 都建完整 dense moment tensor。但它還要做 2001 次 Sylvester solves，以及建立、校準、堆疊、加總場樣本。只優化 evolution 不會解決這個瓶頸。

## 考慮過的選項與比較

### 對場模型求離散和，不做連續積分

良態 eigenbases 讓常數輸入的 moment solution 成為指數的線性組合。`Q` 是 population generator，`M` 是 homogeneous moment generator。[ADC README，搜尋 `ConditionalReadout computes`](../../lib/zcu_tools/simulate/adc/README.md)列 Sylvester 方程、譜係數、`expm1` 離散和與 sampled alias 極限。均勻 ADC 格點為 `tⱼ=a+jh`，`a` 是起點，`h` 是間距。當時否決連續積分，因為它改變格點與 sampled alias；原契約只取樣本和，不乘 sample period。求和仍分 active incident、causal on-step 和反號的 off-step，沒有拿掉 ringdown 或該段的 population transfer。

Delay、mismatch、microwave conjugation 和 receiver gain／phase／offset 的順序照舊，noise 仍由原 sampling 加入。直接求和不繪 traces，也不接管 normalization。當時 environment 把 raw density 顯式轉為 populations 並 normalize；ADC 的 population tolerance `1e-6` 和 segment budget `1e-3` 用在不同邊界。Sampled conditional moments 也不是隨機 jump trajectories。

### 只讓合條件的 content 進快路徑

研究要求兩組 eigenbasis 的 condition number 都 `<1e4`、reconstruction residual 都 `<1e-13`，spectral separation `≥1e-10`，並保留 Sylvester 原有的 cancellation／residual guards。不假定所有 `Q` 都能對角化；defective 或近 defective 的 generator 沿用 Schur／matrix-exponential field path。

正式版用 endpoints 擬合格點，按座標 ULP 判斷均勻性，避免大 absolute start 的浮點量化被固定 ns 容差誤判；單一樣本也能處理。有 `include_traces`、decimated、shaped、不均勻格點或 defective generator 的請求仍取 field route 的值。Exact-content sums cache 不與 trace field cache 混用。逐 content 回退讓同批其餘可求和的 content 保留收益。

### 原型和正式版各做配對

原型未入庫，只能取得 `b0cb487f3` 基線。兩 workers、native threads=1、CPU 0／1，獨立 process 依場景交錯。完整目標暖機後先清 Engine prepare caches，再量一次完整 acquire，沒有取重複量測的中位數。

| 場景 | 點數 | Acquire wall，基線 → 原型 | 其他程序負載占比，基線／原型 | 判讀 |
| --- | ---: | ---: | ---: | --- |
| L3 低頻 length | 201 | 0.2857 → 0.1966 秒 | 3.2%／3.7% | 乾淨，省 31.2% |
| L5 Ramsey | 201 | 0.2809 → 0.2070 秒 | 5.6%／4.5% | 乾淨，省 26.3% |
| F2 one-tone | 21 | 0.04648 → 0.03353 秒 | 4.7%／0.0% | 乾淨，省 27.9% |
| S2 readout | 2001 | 0.6707 → 0.4919 秒 | 24.3%／13.5% | 有干擾，只能說觀測省 26.7% |

S7 Ramsey 觀測省 42.3%，但兩側干擾占比為 21.0%、4.1%。按當時 margin 規則可列為候選，不能叫乾淨配對。S2 研究的兩次最終量測仍有干擾。S7 echo 與 F3 DC 也未得定論；其他沒計時的 direct-route 場景不能由 CPU share 推定 wall 至少省 20%。

正式實作 `7b45bfca9` 收整於 `96caf466e`。整合時另做乾淨配對：S2 為 0.5154 → 0.3823 秒（5.5%／8.5%），L3 為 0.2876 → 0.1900 秒（4.5%／0.0%），S6 為 0.5541 → 0.4813 秒（5.4%／3.7%）。括號是兩側的其他程序負載占比。這一輪才解除 S2 原型量測的干擾疑慮，不能和上表跨版本相除。本文沒有記 S6 的掃描輸入或各正式配對的確切量測 checkout。

34 個原尺寸場景的 acquired IQ 最大相對差為 `6.05e-14`，density、population 與 routing 都不變。直接求和也覆蓋 echo、T1 和 zigzag 的完整讀出幾何；不支援的 content 仍回退。

## 留下的問題

原型早期只手動看到約 18 GiB 的 MemAvailable，未逐 process 保存；後四次記錄為 19.0–19.6 GiB。沒有看到低於 6 GiB，早期證據仍不完整。當時也未驗 301-flux 掃描或正式環境六 workers 的重複吞吐量。

## 依據

數字取自離散和原型研究與正式整合報告。原始工作檔未入庫；delay、mismatch、ringdown、single sample、sampled alias、不均勻格點、defective `Q`、decimated traces 都在當時研究比較過，整理時未重跑。[FTF environment 的讀出入口](../../lib/zcu_tools/simulators/ftf/environment/README.md#readout-and-sampling)供查後續如何交付讀出輸入。[模擬環境草稿〈演化與 ADC 數值工具〉](../adr/draft/simulation-environments.md#演化與-adc-數值工具)只供查 environment、evolution 與 ADC 的分工背景，不是 v6 的布居檢查或量測依據。
