---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/analysis/fitting/README.md
  - ../../zcu_lab/v2/onetone/freq/guide.md
  - ../adr/0085-numerical-fitting-owners.md
basis:
  repo_commit: 74daff7b744ddc0720567acb18f0c33d81d21bee
  external_sources: none
---

# One-tone 用同一條 IQ 檢查兩個 pole

## 結論

`onetone/freq` 保留 **One pole** 為預設。操作員可改選 **Two poles**，對同一筆 Run 或 Load 的平均 IQ 擬合兩個共用線寬的響應。資料支持拆分時，分析公布由低到高的中心、有效混合權重與共同 FWHM。若只能支持總擬合，分析保留總曲線，以 **FWHM fit estimate** 標示線寬點估計，不給個別值。總擬合失敗則報錯。兩種成功狀態都不提出寫回。

## 問題

兩個相近的 pole 在 magnitude 上可能只形成一個谷或峰。One pole 的線寬可能吸收未建模的分裂，不能單靠谷或峰的數目選模型。同一條 IQ 也可能支持總曲線，卻不足以區分兩個中心或各自的權重。

## 考慮的選項

保留既有 `auto` 可以沿用同一段資料的 magnitude 選 Hanger 或 Transmission，無須新增比較兩次擬合殘差的流程。響應模型和 pole 數分開選。兩個模型沿用同一個複數混合契約，再取校正相位和原始 magnitude。個別預期曲線使用共同參數，把一個 pole 的權重設為 100%，不另外擬合。

[預設 Hanger 投影擬合](2026-11-30-onetone-hanger-projection.md) 已把數值結果和寫回分開。這次沿用分工：擬合工具判定資料是否支持拆分，實驗畫圖、組摘要，adapter 決定是否提案，遵循 ADR-0085。不同的是 Two poles 不需為寫回辨識絕對 delay；其等價取樣分支可選最小絕對值代表，且須一起旋轉複數係數。One pole 的分支與提案規則不改。

## 未採用的選項

不讓 `auto` 選 pole 數。也不把低頻 pole 當成既有校準的中心，或把共同線寬、等價 delay 代表寫進舊欄位。掃描只提供依頻率排列的有效響應，不提供 qubit 態別或替換既有參數的依據。

## 留下的問題

首版不在圖上列 `J/df`，因為保存的平均 IQ 沒有對應的噪聲協方差。離線合成資料驗證了拆分與未拆分的對照，沒有校準實機的拆分門檻。數值輸入、判準與限制見 [fitter 契約](../../lib/zcu_tools/analysis/fitting/README.md#two-pole-iq-fitting)，圖面與摘要見 [One-tone guide](../../zcu_lab/v2/onetone/freq/guide.md#fit-a-two-pole-mixture)。

## 依據

2026-12-04，使用者：「那都可以auto，pole用戶指定，預設one pole。那就先不用J/df，等之後支援協方差數據再計算。」對樣本上等價的 delay 分支，使用者說：「其實不管那個delay是多少就好，我知道有無限種約化後的可能解，隨便取一種就好，比如絕對值最小的」。Hanger 與 Transmission 的三區圖面先分別確認，再定稿。原始規格、問答及圖面參考未入庫。
