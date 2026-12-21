---
date: 2026-12-02
status: active
superseded_by: null
related:
  - 2026-12-02-native-sweep-identity-and-selective-read.md
  - ../../zcu_lab/v2/experiment-authoring.md#1-在-core-直接寫出-pulse-序列與分析政策
  - ../../zcu_lab/v2/singleshot/README.md#t1-tone-sweep-analyze
basis:
  repo_commit: 48fc5725f41a9e8de6c90385d085f3e1c9c7a913
  external_sources: none
---

# Single-shot T1 的 gain 與 RF 分別決定分析座標

## 結論

2026-12-02，使用者決定讓 Gain 和 RF 各自分析，GUI 和 Notebook 一起修。Gain 有適用的 AC-Stark 係數才換成平均光子數，否則用原始 gain。RF 直接用記錄的 MHz。兩者仍共用躍遷率擬合。首輪決定不改 Run、已保存的資料或 Native tag。同日追加的新 Gain Run 邊界見後記。

## 為什麼在 core 分開座標政策

`c8cbec764` 擴充掃描種類時，把 `ac_coeff * gains**2` 改成 `ac_coeff * xs**2`，未限制 `xs` 是 gain。係數的單位是每 gain² 的光子數，不能乘以 MHz 的平方。當時的 MHz 軸標讓錯誤換算更難察覺。

保留 RF 換算值、只把軸標改成算式，仍不能從橫軸讀出頻率；只讓 RF adapter 不傳係數，又擋不住 Notebook 直接呼叫 core。採用[實驗作者指南的分工](../../zcu_lab/v2/experiment-authoring.md#1-在-core-直接寫出-pulse-序列與分析政策)，由 adapter 取來源、由各實驗 core 決定座標。[原先的掃描身分切分](2026-12-02-native-sweep-identity-and-selective-read.md)保留。RF 頻掃固定 gain，不等於固定腔內光子數；若要以光子數比較，還須另定模型與校準，這次沒做。

## 後記：新 Gain Run 與舊檔

正負 gain 平方後可能落在同一座標。使用者同日追加：新 Gain 掃描必須非負，在按 Run 後、取數前[檢查 cfg 的兩個端點](../../zcu_lab/v2/singleshot/t1_tone_sweep/gain.py)，拒絕負值。掃到負值才拒絕，前幾點可能已取數；在 cfg 拒絕，則會使含 signed gain 的已存 cfg 無法還原。為四種輸入模式增加專用表單投影也不合 [ADR-0073 的表單檢查邊界](../adr/0073-measure-form-derivation.md#表單只做現成機制做得到的簡單檢查)，因此保留一般 `SweepCfg`。

分析舊資料時，碰到重合座標就報錯；挑一列、平均或挪座標都會改變資料原意。這次不改原本相容舊資料的 cfg 還原與讀出校正。[現行 Native tag 與 cfg](../../zcu_lab/v2/README.md#套件邊界)另有對照；不用舊共用 tag 猜掃描軸，是[切分掃描身分的決定](2026-12-02-native-sweep-identity-and-selective-read.md)。查[現行座標、取數前檢查與 Notebook 如何略過換算](../../zcu_lab/v2/singleshot/README.md#t1-tone-sweep-analyze)。

## 依據

使用者的兩次裁定都在 2026-12-02，原始問答未入庫。[AC-Stark 校準](../../zcu_lab/v2/singleshot/ac_stark/guide.md#next-step)說明係數單位與公式。[Gain 的讀圖說明](../../zcu_lab/v2/singleshot/t1_tone_sweep/guide.gain.md#read-the-figures)列本實驗的係數來源及何時以原始 gain 作圖。
