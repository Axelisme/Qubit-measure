---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#報告只寫本次做了什麼
  - ../adr/0074-flat-readout-module.md#classifier-隨-readout-保存
  - 2026-11-23-singular-readout-analysis.md
  - 2026-11-23-classified-raman-stirap-analysis.md
basis:
  repo_commit: d7911319985a4bfe17aec50b7ecb60953caa88b0
  external_sources: none
---

# 讀出矩陣奇異就當作沒有矩陣

## 結論

2026-11-23，使用者裁定：所有用保存的 confusion matrix 校正的 Analyze，一維和二維都一樣。矩陣奇異或解不出有限校正值時，照該實驗沒有矩陣的路徑，用未校正的分類比例出圖、擬合、報摘要及提原本會有的 Writeback；沒有提案的入口不新增。Recipe 契約若受影響，可以連動改。

## 為什麼不用專門的失敗結果

[夜間代裁只讓六個一維入口出分類圖](2026-11-23-singular-readout-analysis.md)，其他入口仍可能在出圖前失敗。可是同一份計數若從未保存校正矩陣，部分入口原本就能照常 fit 和提出寫回。使用者否決只畫圖，也否決只改六個入口，因為這兩種做法仍讓相同的校正缺席得出不同結果。

由 reader 判斷保存的矩陣是否奇異，與缺矩陣用同一回值，見[保存矩陣的讀取契約](../../zcu_lab/v2/support/singleshot/util.py)。有限矩陣若把原有效點解成非有限值，由[數值 owner 判定](../../lib/zcu_tools/analysis/README.md#子模組)，整次不校正。各記一筆 warning。原本缺測、只缺 SEM 都不觸發回退，也不改有限校正或放寬無效 cfg。某實驗若沒有可用的無矩陣路徑，要先定義圖和摘要，不能回空成功。[Raman／STIRAP 的後續裁定](2026-11-23-classified-raman-stirap-analysis.md)補了這條路徑。

## 依據

問答未入庫。[ADR-0092 的報告原則](../adr/0092-experiment-figure-presentation.md#報告只寫本次做了什麼)規定如何報未做的處理與異常；[ADR-0074 的校準來源](../adr/0074-flat-readout-module.md#classifier-隨-readout-保存)未變。合法可算的資料照算、異常記警告，也是[後來整理進 ADR-0086 的模擬器原則](../adr/0086-simulator-charter.md#支援格與模擬器邊界)。
