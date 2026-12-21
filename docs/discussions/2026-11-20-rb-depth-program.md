---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-20-timeline-forward-jumps.md
  - 2026-11-20-rb-clifford-barrier.md
basis:
  repo:
    previous_program: c333da7d8
  external: []
---

# 板上 RB 程式改寫

## 結論

2026-11-20，使用者放棄 PMEM 超量時按 depth 對半重編的做法。Plain 與 heralded two-qubit RB 都在取數前為每個 seed、arm 編一支板上 depth program，超過 PMEM 就報錯。Recovery 從集中排列改成插在對應的 Clifford 前綴後，避免命中檢查點時跳兩次。[往後跳轉紀錄](2026-11-20-timeline-forward-jumps.md)記錄被取代的分塊方案；[ADR-0083 的可讀性取捨](../adr/0083-program-macros-and-timelines.md#量測能力不抵可讀性成本時不加分支)收錄裁定。

## 被否決的選項與理由

舊版較淺的 shot 先播前綴，再跳到集中排列的 recovery，最後跳到共同讀取。PMEM 超量時，主機對分塊重編、逐塊取數，再寫回原 depth 軸的 slice。使用者認為這一版不易讀。

以 4096 words PMEM、無 reset 的合成脈衝離線編譯，21 點稀疏網格不分塊的最大 depth 估計約 460，分塊約 490。其他稀疏網格約多 15–60 depth。使用者認為這點收益不抵重編迴圈與 slice 寫入的可讀性成本，裁定移除分塊。

## 考慮過的選項與比較

### Recovery 放在哪裡

使用者提議把 recovery 就地插入。淺點的 depth 索引命中時播 recovery，再跳到共同 readout；沒命中就跳過 recovery、接著播前綴；最深點播完 recovery 後直接讀取，不另做跳轉。各路徑進讀取前用 `delay_by_timeline` 同步到各自結尾。[ADR-0083 的 label 合流](../adr/0083-program-macros-and-timelines.md#往後跳轉與-label-合併)解釋為何需要這一步；[Clifford 邊界討論](2026-11-20-rb-clifford-barrier.md)記錄每段 Clifford 怎麼對齊兩顆 qubit。設計沒有採執行期查表算 recovery，因為還要處理讀取位址與相位，而靜態前綴已能決定實際要播的 gate，程式只保留這些 gate。

使用者另外同意三項改動：

- 每個 seed 只抽一次最深序列，兩臂與各 depth 共用其前綴。舊法重抽各 depth 仍得到同一前綴；新法保留 `random.Random` 的 index，每臂只算一次累積乘積。
- Plain RB、heralded RB 和 CZ 形狀優化都要求各 qubit 有獨立校準的 X180，可直接出一支脈衝，不必用兩支 X90 等效；新 cfg 不做這種回退。維持原 X90／Z90／CZ 的 BFS index，先選 CZ 最少的分解，再選實體 X 脈衝最少的。X90、X180 都從設定相位扣掉 virtual-Z frame。CZ 優化共用序列產生方法，只播一個固定 depth，不加跳轉。
- 在 cfg 驗證時把 depth、seed 去重排序，不只改 Run 的迴圈。保存的 cfg 因此和資料軸一致。

Plain RB、heralded RB、CZ 形狀優化的 cfg schema major 分別升至 6、3、2，不提供預設 X180 或遷移。舊 Results 和 metadata 仍可讀時照常 Load，`CfgUnavailableWarning` 指出 cfg 無法還原，`RunRecord.cfg` 為 None。這次沿用舊檔相容判準，不為不相容的 cfg 補預設值；需 cfg 的分析或寫回因此不可用。通則見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

## 編譯比較與範圍

以 `c333da7d8` 上一版為基準，同一組合成脈衝、seed 7、無 reset。201 點 depth 0–200 的 reference／interleaved 用量從 3750／4145 降為 3728／4114 words；21 點 depth 0–400 從 2803／3612 降到 2777／3586 words。兩組編譯都只在記憶體內調高上限，以便讀出超量時的字數。以 4096 words 為基準，只有 201 點的 interleaved 臂前後都超量。原始草稿與量測工作檔未入庫。

當時尚未量測實板 tProc latency。合成設定不能替代用實際 gate 與 reset 設定編譯；若稀疏取點仍不夠，再比較加大掃描範圍和維護額外路徑的成本。[普通 RB guide 的兩臂序列](../../zcu_lab/v2/two_qubit/rb/guide.md#sequence-and-key-settings)說明如何構成兩臂，不提供板子容量的估算。

## 後記

同日的[取數歸約裁定](2026-11-20-rb-round-reduction-and-fit-quality.md)保留板上 depth program，改由 acquire 歸約完成的 rounds。兩個 two-qubit RB Result 不再保存 round 軸，Load 不接受帶 round 軸的舊檔。
