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

2026-12-04，使用者裁定 `onetone/freq` 預設維持 **One pole**，由操作員選擇是否用 **Two poles**。兩種模式都分析同一筆 Run 或 Load 的平均 IQ，擬合時都略去掃描首尾點；Two poles 不論有沒有拆出兩個響應，都不提出寫回。

## 為什麼不從谷的數目選模型

One-tone 窄掃量的是讀出共振附近的複數 IQ。兩個相近的響應可能在 magnitude 上只留下同一個谷或峰；用單 pole 擬合時，沒建模的分裂可能被算成較大的線寬。即使用兩個 pole，同一筆資料仍可能只確定總曲線，不能確定個別中心與權重。

使用者讓 `auto` 繼續根據同一段資料的 magnitude 選 Hanger 或 Transmission，而不比較兩次複數擬合的殘差。它不替操作員選 pole 數。兩個模型都用同一套複數混合，再取校正相位與原始 magnitude；個別預期曲線用總擬合的共同參數，只把其中一個 pole 的權重設為 100%，沒有另做個別擬合。

## 拆得開才發布個別估計

資料支持拆分時，分析才按頻率從低到高列中心與有效混合權重，並報共同半高全寬（FWHM）。只支持總擬合時，保留總曲線，將線寬點估計標成 **FWHM fit estimate**，不填個別結果。對有效輸入，無法得到可用的總擬合才算擬合失敗；不能拆分本身不報錯。不能拿低頻 pole 當既有校準的中心，也不能把共同線寬或等價 delay 寫回舊欄位；掃描只給按頻率排序的響應，沒辨識出 qubit 態別，也不提供替換既有參數的依據。

[預設 hanger 投影擬合](2026-11-30-onetone-hanger-projection.md)先把數值判定與寫回分開；這次沿用 [ADR-0085](../adr/0085-numerical-fitting-owners.md#實驗保留的責任)〈實驗保留的責任〉的數值分工。擬合工具判斷能否拆分，實驗畫圖並組摘要；[One-tone 的 GUI adapter](../../zcu_lab/v2/onetone/freq/gui.py)負責提案，收到 Two poles 結果就不提案。Two poles 不必為了寫回辨識絕對電延遲。有無限多個 delay 分支在取樣點上等價時，可用絕對值最小的代表，複數係數也須隨之旋轉；One pole 的分支與寫回提案規則沒改。

## 依據

使用者 2026-12-04 裁定 pole 數、`auto` 的用途與等價 delay 的處理，也同意首版不算 `J/df`（以噪聲白化的殘差平方和 `J` 除以殘差自由度 `df`）。它用來判斷總擬合是否符合量測噪聲，等存檔支援平均 IQ 的噪聲協方差再計算。Hanger 和 Transmission 的三區圖面分別確認後才定稿。合成資料核對過可拆和不可拆的情形，沒有校準實機的拆分門檻。規格、問答與圖面參考未入庫。

[數值擬合的輸入與拆分判準](../../lib/zcu_tools/analysis/fitting/README.md#two-pole-iq-fitting)交代 fitter 負責的判斷；[One-tone 操作指南](../../zcu_lab/v2/onetone/freq/guide.md#fit-a-two-pole-mixture)說明怎麼讀圖和摘要。
