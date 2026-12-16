---
date: 2026-11-24
status: superseded
superseded_by: 2026-12-05-cz-gate-module.md
related:
  - 2026-11-23-form-ref-not-copy.md
  - 2026-11-22-two-qubit-native-axis-cutover.md
basis:
  repo:
    previous_writer_reader: 2b8f628c31a181dfd9fe187859408c9f4d236c7e
    review_candidate: 32ced495aab2ae3e80ec0287ca54045cbe153872
    verified_candidate: 151b4c30dfd5ab571d1e00d1e5a0aedd285103de
---

# 掃頻 drive cfg 的值域擴張升 minor

## 結論

Designer 2026-11-24 依授權代裁，五個掃頻入口各升 cfg minor：Chevron 5.1、Conditional phase 7.1、heralded phase 4.1、Conditional spectroscopy 7.1、heralded spectroscopy 3.1。使用者同日追認這五個 minor 和代答的讀回方向。所有新 cfg 都用新 minor，無論兩路載波是否相等；保存兩路完整來源值，不改 cfg 欄位、結果軸、tag 或 reader。

[ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)收錄值域變大與欄位改名的不同處理。保存兩個來源載波的做法已被[單一 CZ gate](2026-12-05-cz-gate-module.md)取代。

## 為什麼不是 major

改用引用後兩路 library drive 可以帶不同的 carrier，實際播放仍共用一個掃頻點。舊 `QubitDriveCfg` 只收等頻，卻不能為讀回而把來源改成等頻、掃頻點或人造 0／0。同 major 的 reader 用自己的 cfg type 和 validator，不只按 minor 判可讀性。採 minor 是標出 writer 值域擴張：新版仍讀合法舊 inline，舊版仍可讀等頻新檔，異頻新檔則留下 Result 和 metadata、明報 cfg 不可用。這不是[結果軸不相容的切換](2026-11-22-two-qubit-native-axis-cutover.md)。

- 不改版號的跨版讀取效果相同，但同一標記會表示兩套合法值。升 major 會阻斷兩代還原彼此的 cfg，連等頻也不例外。
- 按值挑版號、另標最低 reader 會讓一個 writer 有兩種版本語意，舊 reader 也不解釋新標記。另造相容投影或 decoder 多一份讀寫責任；來源快照才是正本。
- Cfg 外的 documents、metadata、變數、groups 和根屬性不參與 cfg 驗證；改容器身分或 major 連資料也會擋。拆來源與播放型別要改五個入口及欄位；外部升版檢查不能使舊 validator 接受異頻。

## 讀不回 cfg 時怎麼辦

使用者先說格式不相容可讓 agent 解析，也可依賴原實驗程式；liaison 代答採用新版重分析、以原始 `data.h5` 加程式或 Git 追溯原值和數組，不承諾重建舊環境、不附 decoder。使用者的睡前授權不是直接選定版號；同日覆核才確認代答方向與五個 minor。

跨版實測用 `2b8f628c3`、`151b4c30d` 的五個真實 writer，共十五份合成檔，各五份舊 inline、新等頻及新異頻。新版讀完舊 inline 及新異頻；舊版讀完新等頻，五份異頻均保留 Result 和 metadata 並回 `cfg=None`／`cfg_issue`。同份異頻 Chevron 在舊 Measure adapter 拒絕 Analyze、不補 cfg，新版可用原 cfg 產圖。這不是擬合、模擬或實機驗證。原始討論未入庫。
