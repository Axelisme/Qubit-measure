---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0092-experiment-figure-presentation.md#平均-iq-的投影慣例
  - 2026-11-23-inverted-error-bars-and-figure-facts.md
  - 2026-11-23-coherence-run-only-shot-sem.md
  - ../../zcu_lab/v2/mist/power_dep/single_trace/guide.md
basis:
  repo_commit: 7f51de892318b9d75685acff8dee438c51a810e6
  external_sources: none
---

# MIST single trace 保留平均 IQ 的位移大小

## 結論

2026-11-23，designer 依同日授權代裁，使用者當時尚未追認。MIST single trace 保留掃描點的平均複數 IQ 到同一個複數參考的距離。Live 與未填 Ground IQ reference 的 Analyze 改用同一預設參考，只連接量測點，不分類、不擬合，也不畫 shot SEM。同日使用者[改採以同批 shot 六矩傳遞距離的誤差棒](2026-11-23-mist-trace-propagated-sem.md)，也因此改了取數與保存，沒有改距離或參考。

## 為什麼保留距離

Live 原用掃描首段的複數均值，Analyze 在參考留白時卻用第一點，同一份資料可能畫出不同的曲線。採 Live 的做法，不強迫第一點為零。參考是掃描開始 5% 的點的複數均值，點數向下取整，至少一點。下掃也照量測順序取，不按 gain 排序。首段取不到參考時，不到後段找替代值。若都改用第一點，那一點的波動會全部進入參考，且第一個位移恆為零；若只在 guide 說明兩個預設，兩張圖仍不一致。

距離對方向不作假設。相對參考的 `+1` 和 `+i` 都顯示 1 a.u.，沿 I 軸投影卻會把後者畫成零。這是偏離[平均 IQ 主軸投影慣例](../adr/0092-experiment-figure-presentation.md#平均-iq-的投影慣例)的理由。有號 PCA 或 G→E 投影可以各沿一個方向估對比，也可用同批矩畫該線性量的 SEM，但會弱化正交位移。G→E 投影還需要 Run 前就確定方向，不能把現有可選的 Excited IQ 上限當成方向。

要讓預設參考代表弱探測，可以從弱探測區開始掃；也可在 Analyze 明填 Ground IQ reference。Excited IQ 仍只限制 y 軸上限，光子數係數只替換 x 軸。重新 Analyze 舊檔會採新預設，已存圖不變。普通平均 IQ 取數、Result、Native、Labber 和 workflow 不改。

## 當時為什麼不畫棒

觀測量是先平均 shots、再減去參考並取模，不是逐發距離的平均。不能把逐發樣本的標準差除以 shot 數平方根，當成該距離的 SEM。這和 [coherence 當時的 Run-only shot SEM](2026-11-23-coherence-run-only-shot-sem.md)不同；這裡即使資料在同一次 Run 內，也不能直接套線性平均的公式。

原有徑向近似把投影誤差畫到取模後的距離上。若真要用一階傳遞，還得處理參考的誤差、首段與各點的相關，而且距離近零時徑向線性化不穩定。即使能處理這些條件，也不是當時允許的逐發平均 SEM。先改畫逐發距離均值會把每發的雜訊帶進點值，也換了觀測量。另做距離的信賴區間也要重定估計量，並指定誤差模型和參考的採樣方式。[當時的一維反演規則](2026-11-23-inverted-error-bars-and-figure-facts.md)允許從共變異推校正布居與計數相位的誤差，沒有把此距離變成反演量。

這張圖只顯示各 gain 的平均 IQ 位移，不能識別布居或漏到哪個能階。不畫棒時，不能用圖判斷微小位移是否超出雜訊。在當時的 [R0 驗收](../../zcu_lab/v2/figure-style.md#r0不讀程式碼也能判讀)中，逐點 shot SEM 是不適用，不是適用但缺資料；讀者仍須能從圖和說明辨認觀測量、參考、限制和下一步。

## 依據

使用者同日允許在有[足以偏離主軸投影的理由](2026-11-23-mean-iq-plot-projection.md)時另選觀測量，也要求能從變異矩陣推得的[反演量誤差](2026-11-23-inverted-error-bars-and-figure-facts.md)要畫。兩項是 designer 代裁所參考的先例，不是使用者對這次代裁的覆核。當時的選項調查與同源驗收未入庫；[實驗指南](../../zcu_lab/v2/mist/power_dep/single_trace/guide.md)說明操作、現行誤差棒和缺矩時怎麼顯示，以及 Native 與 Labber 各自可保存的內容。
