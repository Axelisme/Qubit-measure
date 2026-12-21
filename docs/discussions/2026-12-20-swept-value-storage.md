---
date: 2026-12-20
status: active
superseded_by: null
related:
  - docs/adr/0083-program-macros-and-timelines.md
  - lib/zcu_tools/program/v2/README.md
  - lib/zcu_tools/program/v2/sweep-storage.md
  - lib/zcu_tools/program/v2/_timeline_runtime.py
  - lib/zcu_tools/program/v2/macro/structure.py
  - docs/discussions/2026-10-31-timeline-variable-model.md
basis:
  - "repo@6d22c3abf：修改前的配置方式與用量"
  - "repo@0ef4b17f8：修改後的用量"
  - "使用者 2026-12-20 的問答；原始工作紀錄與比對腳本未入庫，必要的數字與結論寫在正文"
---

# 掃描值存放方式的比較

## 結論

編譯器統一決定每個掃描值要不要佔 register 和 DMEM。沒有指令讀的值不配置，取整後等距的值每點加固定差，相同的資料共用一份。同一個 loop 的查表時間一律在編譯期逐點算完，要讀時結果也照這些規則存放。

「兩張原表都已在 register 時，改在板上比較」沒有採用。它能省一張 DMEM 表，但編譯器要多追蹤每個結果的來源。

現行規則見 [ADR-0083〈Runtime end 與範圍證明〉](../adr/0083-program-macros-and-timelines.md#runtime-end-與範圍證明)和 [Program V2〈掃描值的 register 與 DMEM〉](../../lib/zcu_tools/program/v2/sweep-storage.md)。

## 問題

Mux 長度 Rabi 同時掃 5 顆以上的 qubit 時編譯失敗，因為 tProc 只有 16 個 data register。

掃描點改變時，板子要更新每個掃描值。線性掃描的 register 加一個固定差；查表掃描則從 DMEM 讀下一點的值。當時編譯器每用到一次查表時間，就配一個 register 和一張 DMEM 表，有三種浪費：

- 沒有指令讀的中間結果也配。Mux 每顆 qubit 配 3 個 register，最後只需要其中最晚的結尾。
- 內容相同也各配一份。T1 讀出鏈的 8 段等待放了 8 張相同的表。
- 等距的值也放表。Mux 的脈衝長度換成硬體字後等距，仍然各放一張。

2026-10-31 的裁定是 DMEM 很珍貴，只在作者明示時使用。查表掃描在 2026-11-02 才加入，所以這條規則沒有考慮它。使用者這次比較兩種資源後認為 register 更缺：當時測試用的板子設定有 16 個 data register，DMEM 有 2048 words。

## 哪些表可以共用

判斷標準是「任何時刻讀到的值都一樣」。

| 兩份資料 | 選擇 | 理由 |
| --- | --- | --- |
| 同 loop、內容相同 | 共用表和 register | 同時更新，值也相同 |
| 同 loop 的時間，只差常數 | 共用，常數寫進指令 | 例如結尾和「結尾加 10 ns」只需一個 register |
| 不同 loop、內容相同 | 只共用表 | 更新時機不同，register 必須分開 |
| 兩種取整，某些點差 1 cycle | 分開 | 共用會改變那些點的時刻 |
| 只差時脈比例 | 分開 | 各自取整後不再成比例 |

範圍有兩個選項。只處理 timeline 的時間改動較小，但 T1 讀出鏈的重複表和 Mux 的長度表都會留下。使用者選擇套用到 `program/v2` 的所有掃描值，包括頻率、gain、脈衝長度和原生 delay。當時沒有實驗直接繼承 `MyProgramV2`，有提議讓它維持原本的配置；使用者要求所有 Program 一致，所以共用的邏輯放在兩種 Program 的共同底層。

## 同一個 loop 的結果在哪裡算

假設 `a`、`b` 兩條 timeline 用同一個 loop 的兩張表，有指令分別讀 `a`、`b` 的結尾，也有指令讀較晚的結尾：

```text
a       = [100, 201, 300]
b       = [150, 180, 320]
較晚者  = [150, 201, 320]
```

| 選項 | 做法 | 代價 |
| --- | --- | --- |
| 一律在編譯期算（採用） | 存第三張表 `[150, 201, 320]` | 多用「掃描點數」個 DMEM words |
| 原表都在 register 時在板上比較 | 用 ALU 比較兩個 register，結果寫進第三個 | 多幾個指令；編譯器要追蹤每個結果的來源 |

兩者的 register 用量預期相同，因為較晚者都要佔一個。板上比較只省 DMEM，而且有兩個困難：

- 推進 reference 後，每個結尾都要扣掉推進量。編譯器得記住較晚者是由哪兩張表算出，才能一起處理剩餘時間。
- 省不省得到取決於讀取順序。如果先讀較晚者，後來才讀 `a` 或 `b`，當下還不知道原表會進 register，DMEM 仍會增加。

檢查過的現有實驗合併後都只剩一張時間表，不會碰到這個差別。使用者因此選擇一律在編譯期算，並要求留下這份比較。如果日後有程式因為這類表用完 DMEM，再回來評估板上比較。

另一個沒有採用的做法是到使用時才從 DMEM 讀。它能再省 register，但每次使用都多花指令，而現有實驗合併後已經夠用。

## 結果

以下是單次編譯的用量，修改前取自 `6d22c3abf`，修改後取自 `0ef4b17f8`。每點的脈衝、trigger、硬體字和 shot 結尾都相同。沒有上板驗證。

| 程式 | Register | DMEM words |
| --- | --- | --- |
| Mux 長度 Rabi 4 顆，各 qubit 範圍交叉，11 點 | 16 → 4 | 176 → 11 |
| Mux 長度 Rabi 5 到 8 顆，同上 | 編譯失敗 → 4 | 編譯失敗 → 11 |
| T1 讀出鏈，不等距，31 點 | 11 → 4 | 248 → 31 |
| Single-shot T1，固定頻率，掃探測脈衝長度，31 點 | 10 → 7 | 155 → 62 |
