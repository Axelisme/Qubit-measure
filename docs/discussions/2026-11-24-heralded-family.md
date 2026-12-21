---
date: 2026-11-24
status: active
superseded_by: null
related:
  - docs/adr/0093-acquisition-reduction-and-masks.md
  - docs/adr/0072-module-boundaries.md
  - docs/discussions/2026-11-20-heralded-experiment-pruning.md
  - docs/discussions/2026-11-23-heralded-conditional-spectroscopy.md
  - docs/discussions/2026-11-23-heralded-pooled-display.md
  - zcu_lab/v2/README.md
basis:
  - "使用者 2026-11-24 裁決；架構核對與分析設計的原始工作檔未入庫。"
  - "repo@288738e803b85b6ab53232eaed449c4e279aa8ab：八個入口與共用模組的落地狀態。"
---

# 多類 herald 分析改用獨立家族

## 結論

2026-11-24，使用者裁定 `reset/herald` 和 `reset/mux_herald` 繼續只留一類，需要保留多類的分析就開獨立實驗。New Tab 新增與 `two_qubit` 並列的 `heralded` 家族，registry key 跟目錄一致。RB、conditional phase、conditional spectroscopy 搬入，分兩批再增 CZ amplitude、CZ optimize、Chevron、Local Z、Idle ZZ。2026-12-21，使用者裁定[移除其中的 CZ amplitude、CZ optimize、Chevron 和 Idle ZZ](../storage-format-history/2026-12-21-two-qubit-experiment-removal.md)。[ADR-0093](../adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)持有篩一類與留多類的分工；[two-qubit 實驗清單](../../zcu_lab/v2/two_qubit/README.md#保留多類-herald-的實驗)列各入口。

2026-12-20，使用者裁定實驗選單先按量什麼分類，剩下的 RB、conditional phase、conditional spectroscopy 和 Local Z 併回 `two_qubit`，名稱加 `_heralded`。本篇的獨立家族、選單位置和目錄由 [ADR-0093](../adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)取代；單類用 reset、多類另開實驗的分工不變。

## 為什麼家族與目錄一起拆

[11-20 的門檻](2026-11-20-heralded-experiment-pruning.md)只為共用參數保留獨立入口，但[條件頻譜](2026-11-23-heralded-conditional-spectroscopy.md)要分四類觀察，不估共用參數。RB 及 conditional phase 雖然已保存 ge、eg，原本也只有 gg、ee 進共同估計。

有人把「都存」理解成在普通 reset 加全留模式。使用者澄清，herald reset 只留一類，要保留多類就開獨立實驗。普通入口只篩初態，不新增可見 herald 選項，不讓實驗看到 herald 讀取，也不改 Result；獨立入口則需要比較其他類別。[逐 shot 遮罩的取數分工](2026-11-20-herald-reset-shot-masks.md)沒有改。

保留各 `_heralded` 後綴不會形成家族；在 `two_qubit` 下開子選單則仍把兩類入口放在同一家族。只移選單也會讓 registry key 與程式目錄不一致。使用者選擇兩者一起搬，理由是表單結構與實際結構對應較好維護，也同意 key 不隱藏分組目錄。本次沒改其他家族的 key。遵循 [Native tag 與 adapter 的分工](../adr/0069-experiment-core-and-frontends.md#experiment-tag-與-adapter)：搬移只改開啟位置，舊結果若 schema 相同就從新入口載入，不另增 reader 或改原 tag。各 Form 仍依 [ADR-0073](../adr/0073-measure-form-derivation.md)自行選來源與初值。

## 各入口怎樣用多類資料

使用者同意分批新增五個入口，沒有為整個家族指定同一分析算法。下列取捨由各實驗決定，數值工具依 [ADR-0085 的責任分工](../adr/0085-numerical-fitting-owners.md#實驗保留的責任)不替 leaf 決定類別對齊、缺類資格、圖或寫回。

- **RB 與 conditional phase。** 保留[逐點計數權重與分組診斷](2026-11-23-heralded-pooled-display.md)，把主圖從兩類擴成四類，不另擬合合併點。兩個共同擬合若缺類，就保留觀測和原因，不以 gg-only 或部分擬合冒作四類主估計；因為缺一類時主估計的組成就變了。這項缺類處理由 designer 代裁，使用者未覆核。使用者 2026-12-20 裁定兩者都不再畫分組診斷，主圖仍合併四類。
- **CZ amplitude。** 另外比較旁觀回返，旁觀類不進首週擬合。只在 CZ 前補碼再於讀出後反標籤，會將 herald gg 改成看 terminal ee，和普通實驗的終端定義不同。兩葉各做一份擬合會重複權重、完整前綴與拒絕條件；搬進 lib 又會將這個 Lab 校準條件變成沒有其他 caller 的通用介面。Designer 代裁放在 `support/cz_return.py`，使用者未覆核。該檔已移除，擬合現在在 [`two_qubit/cz_amplitude/core.py`](../../zcu_lab/v2/two_qubit/cz_amplitude/core.py)。
- **CZ optimize。** 四類計固定深度的回返分數，不從單一深度估衰減。Designer 代裁不將缺類當零、不只平均可用類，也不按可用 seed 改類別權重，否則候選分數不能公平比較。每個候選不跑多深度 RB，以免改 CMA 損失、增加取數並與獨立 RB 驗收重疊。使用者未覆核。
- **Chevron。** 目標與三條旁觀回返分開畫，只擬合 herald ee 的目標。Designer 代裁不仿 CZ amplitude 在 drive 前後都加雙 Xπ，以免增加脈衝與等待；也不省末端 contrast，否則目標會改看 terminal ee。使用者未覆核。
- **Local Z、Idle ZZ。** 主估計增加 target herald e、spectator herald g 的資料。Spectator herald e 留作對照；之前已發現它會拉動 Idle ZZ 的 ζ。對 Idle ZZ，designer 代裁不引用舊私有 multi-trace helper，這會跨家族，搬其行為還會要求各 trace 共用衰減時間。也不在兩葉各寫 weighted fit，以免重複初值、界限和 covariance；舊 unweighted 入口無法用同一估計器和普通版對照。二段擬合會改目標函式，另寫 profile-frequency solver 則要重新驗搜尋及 covariance。使用者未覆核。使用者 2026-12-20 裁定 Local Z 改用全部四組，另一顆在 e 的組每個 CZ 扣掉 180°，見[指南](../../zcu_lab/v2/two_qubit/local_z_heralded/guide.md#how-the-four-states-become-one-line)。

沒有新增 heralded joint readout 或 constructive phase。前者會改分析量，後者的模型比較沒找到多類能提供的新相位選擇，也沒有實機判據支持新增。

## 共用機制放在哪裡

兩家族各自 import 中立支援，沒有互相 import。例如 RB 共用 Clifford 臂生成與 depth 排程，各自決定採集次序。即使把普通實驗的 helper 改成公開名稱，也仍會跨 leaf，故不為此增例外或複製 mux 驗證與 RB 排程。這項放置由 designer 代裁，使用者未覆核；選單、目錄與 [ADR-0072 的依賴檢查](../adr/0072-module-boundaries.md#可執行投影)均不改。

## 依據與尚未量到的事

落地狀態見 `288738e803b85b6ab53232eaed449c4e279aa8ab`；原始架構與分析比較工作檔未入庫。相同合成 counts 可以核對普通入口與 heralded 切片的數值，不能證明實機準備或採集等效。當時沒有量到正常工作量的缺類率，也沒有量 RB 的 seed CI 因重抽樣不穩而缺席的頻率。

固定量表只換三列 `adapter`，不改 `scene_id` 和 overrides；舊報表保留原名。兩個既有 recipe 改名，沒加 spectroscopy recipe；[recipes guide](../../zcu_lab/recipes/two-qubit-guide.md)列操作名。
