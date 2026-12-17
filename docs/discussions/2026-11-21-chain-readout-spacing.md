---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0083-program-macros-and-timelines.md
  - ../adr/0073-measure-form-derivation.md
  - 2026-11-21-readout-timing-defaults.md
basis:
  repo_commit: 32c7db0b57a71d503d2eca6ef29430416e9654cb
  external_sources: none
---

# 讀出鏈的 pulse 長度與間隔

## 結論

2026-11-21，使用者要求讀出模組的 timeline 不等 ADC 關窗，並由實驗 cfg 替掃描的 pulse 留下餘量。程式核對發現 readout module 原就不 join ADC，於是只移除九個 chain 實驗額外加的等待（`chain/amp_rabi`、`chain/len_rabi`、`chain/t1`、`chain/t2echo`、`chain/t2ramsey`、`twotone/chain` 及 `twotone/ro_optimize` 下的 `chain_freq`、`chain_length`、`chain_power`）。相鄰步驟等前一個讀出 pulse 結束並等完 `post_delay`，不另等 ADC。驅動、前置等待與 shot 邊界不變，編譯器仍檢查同一 ADC 的 trigger 不重疊。當時另定的 0.11 µs pulse 長度公式和飛行時間欄位[同日由固定長度差取代](2026-11-21-chain-length-fixed-margin.md)，上述九個實驗的間隔規則不變。

## 為什麼要改長度及間隔

舊 `chain_length` 在每點用 ADC window 加 0.11 µs 當 pulse 長度。依 [FTF fixture 的 `ftf-demo/initial` 別名](../../tools/data/experiment_wall_time/fixture/result/ftf-demo/points/initial/aliases.yaml)，[R1 pulse module](../../tools/data/experiment_wall_time/fixture/result/ftf-demo/library.yaml) 在 1.111 µs 觸發 ADC，[R1 飛行時間](../../tools/data/experiment_wall_time/fixture/result/ftf-demo/parameters.yaml)為 0.387 µs。用舊式時，掃描前 3 點（0.2、0.4、0.6 µs）的 pulse 傳到 ADC 後都在開窗前結束，較長的 pulse 也只蓋住部分窗口。FTF 拒絕第一點；實機即使跑完也會把覆蓋不足混進分數。

新的公式用 trigger offset 加當點 window 再加 0.11 µs，最後扣掉飛行時間。這是在零 pre-delay 時，讓抵達 ADC 的 pulse 尾端落在關窗後 0.11 µs。若 pre-delay 非零，尾端還會再晚一個 pre-delay，因為讀出從同一時間原點分別以 pre-delay 和 trigger offset 排發射與開窗。不扣飛行時間會多送一段一樣長的驅動。要覆蓋整個窗口，trigger offset 至少要等於 pre-delay 加飛行時間；這是 guide 的物理說明，不是 Run 的拒絕條件。

Readout 原已把 `post_delay` 加在發射結束之後，ADC window 則記在另一條 timeline。九個實驗是在讀出後又叫預設的 `delay_auto()`，才額外等到 ADC 尾端。只修 `chain_length` 會留下另外八個；改 `delay_auto()` 的預設又會影響有意等待 ADC 的非 chain 實驗。這次保留 [ADR-0083 的 timeline 責任](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)，僅移除這九個實驗加回去的等待。

## 當時怎麼取飛行時間

Open／Reset 從 resonator 擷取飛行時間，Refresh 保留。隱藏欄位原不在 Refresh 保留的輸入內，審查發現只按 Refresh 就會換掉值，也看不出缺少必填校準。2026-11-21，designer 改用 [ADR-0073 的固定來源](../adr/0073-measure-form-derivation.md#捕捉來源與使用時驗證)及[表單的唯讀能力](../adr/0079-form-field-transitions.md#宣告唯讀與子樹)，讓操作者看見 Run 會用的時間，無效或缺值時先修校準再 Reset。不開放手填，以免 Run 用另填的數而不是擷取的校準。[早期初值討論](2026-10-17-measure-form-initial-values-and-sweep-mode.md)的缺值、無效值和來源故障分開處理的規則，也用於此飛行時間。必要欄位使 cfg 由 4.0 升到 5.0，舊 cfg 不還原，舊結果的 moments 仍可載入分析。

## FTF 驗收的兩個限制

R1 fixture 的 `post_delay` 是 0 µs。在新間隔下，前一個 ADC window 最後約 0.277 µs 會跨到下一個 pulse 的發射區塊。同 ADC 的 triggers 不重疊，但 FTF 當時要求所有 ADC samples 早於下一個 block。

單次驗收保留 `ftf-demo/initial` 的 R1 校準與模型，只在可拋棄的輸入副本把等待改成 2 µs。該 point 的 MG12 mux module 也是 2 µs，這不是 R1 原值。FTF 仍拒絕 0.2 µs 的第一點。當時的路由先找和 window 同時活動的 generator，未把飛行時間算進交集。此 pulse 提早約 77 ns 結束發射，但抵達 ADC 的尾端仍比關窗晚 0.11 µs。這兩個限制都留待後續處理；入庫 fixture 與路由沒有改。

## 依據

原始牆鐘調查未入庫，長度門檻可以用 fixture 的校準值和舊公式重算。當時的 chain_length guide（`zcu_lab/v2/twotone/ro_optimize/chain_length/guide.md`，basis commit 的檔案，現已刪除）說明時序。當時 `lib/zcu_tools/experiment/README.md` 的〈Explicit simulation environments〉節記 FTF 的 block 檢查；[simulators README](../../lib/zcu_tools/simulators/README.md)提供現行模擬器入口。
